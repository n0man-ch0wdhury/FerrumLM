//! End-to-end tests: a real server on a free port, and a plain TCP client.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

use ferrum_infer::Sampler;
use ferrum_model::{FerrumForCausalLM, ModelConfig};
use ferrum_tensor::device::Device;
use ferrum_tokenizer::hf::{byte_to_char, StopToken};
use ferrum_tokenizer::ByteLevelBpeTokenizer;
use serde_json::{json, Value};

use super::*;

/// One token per byte (id = byte + 2), and ChatML's markers as 0 and 1.
fn tokenizer() -> ByteLevelBpeTokenizer {
    let vocab: serde_json::Map<String, Value> =
        byte_to_char().iter().enumerate().map(|(b, c)| (c.to_string(), (b + 2).into())).collect();
    let json = json!({
        "added_tokens": [
            {"id": 0, "content": "<|im_start|>", "special": true},
            {"id": 1, "content": "<|im_end|>", "special": true},
        ],
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "use_regex": true},
        "decoder": {"type": "ByteLevel"},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    });
    ByteLevelBpeTokenizer::from_hf_json(&json.to_string(), &[StopToken::Text("<|im_end|>".into())]).unwrap()
}

const CONTEXT: usize = 256;

fn engine() -> InferenceEngine {
    let cfg = ModelConfig { vocab_size: 258, max_seq_len: CONTEXT, ..ModelConfig::tiny_test() };
    let model = FerrumForCausalLM::new(cfg, 5).unwrap();
    InferenceEngine::on_device(model, tokenizer(), Sampler::greedy(), Device::Cpu)
}

fn config() -> ServeConfig {
    ServeConfig {
        model_name: "tiny".into(),
        api_key: None,
        max_queue: 4,
        chat_template: "auto".into(),
        defaults: SamplingDefaults { temperature: 0.0, top_k: 0, top_p: 1.0 },
    }
}

/// Runs `test` against a server whose engines come from `build`.
fn with_server(
    config: ServeConfig,
    build: impl FnMut() -> anyhow::Result<InferenceEngine> + Send,
    test: impl FnOnce(SocketAddr),
) {
    let server = Server::bind("127.0.0.1:0", config).unwrap();
    let (addr, stopper) = (server.addr(), server.stopper());
    std::thread::scope(|s| {
        let running = s.spawn(move || server.run(build, |_| {}).unwrap());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| test(addr)));
        stopper.stop();
        running.join().unwrap();
        if let Err(e) = result {
            std::panic::resume_unwind(e);
        }
    });
}

fn send(addr: SocketAddr, method: &str, path: &str, headers: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    let len = body.len();
    write!(
        s,
        "{method} {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\nContent-Length: {len}\r\n{headers}\r\n{body}"
    )
    .unwrap();
    s
}

/// Status and body (with chunks joined).
fn receive(s: TcpStream) -> (u16, String) {
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    let status = line.split(' ').nth(1).unwrap().parse().unwrap();
    let (mut chunked, mut len) = (false, 0);
    loop {
        line.clear();
        r.read_line(&mut line).unwrap();
        let l = line.trim().to_ascii_lowercase();
        if l.is_empty() {
            break;
        }
        chunked |= l == "transfer-encoding: chunked";
        if let Some(n) = l.strip_prefix("content-length: ") {
            len = n.parse().unwrap();
        }
    }
    let mut body = Vec::new();
    if !chunked {
        r.take(len).read_to_end(&mut body).unwrap();
        return (status, String::from_utf8(body).unwrap());
    }
    loop {
        line.clear();
        r.read_line(&mut line).unwrap();
        let n = usize::from_str_radix(line.trim(), 16).unwrap();
        let mut chunk = vec![0; n + 2];
        r.read_exact(&mut chunk).unwrap();
        if n == 0 {
            return (status, String::from_utf8(body).unwrap());
        }
        body.extend_from_slice(&chunk[..n]);
    }
}

const JSON: &str = "Content-Type: application/json\r\n";

fn post(addr: SocketAddr, path: &str, body: Value) -> (u16, Value) {
    let (status, body) = receive(send(addr, "POST", path, JSON, &body.to_string()));
    (status, serde_json::from_str(&body).unwrap())
}

/// The JSON of each event, without the final `[DONE]`.
fn post_stream(addr: SocketAddr, path: &str, body: Value) -> Vec<Value> {
    let (status, text) = receive(send(addr, "POST", path, JSON, &body.to_string()));
    assert_eq!(status, 200, "{text}");
    let mut events: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert_eq!(events.pop(), Some("data: [DONE]"));
    events.iter().map(|e| serde_json::from_str(e.strip_prefix("data: ").unwrap()).unwrap()).collect()
}

#[test]
fn completions_match_the_engine_whole_and_streamed() {
    let mut want = String::new();
    let stats = engine().generate_stream("Hello", 20, |t| want.push_str(t));
    with_server(
        config(),
        || Ok(engine()),
        |addr| {
            let body = json!({"prompt": "Hello", "max_tokens": 20});
            let (status, r) = post(addr, "/v1/completions", body);
            assert_eq!(status, 200, "{r}");
            assert_eq!(r["object"], "text_completion");
            assert_eq!(r["model"], "tiny");
            assert_eq!(r["choices"][0]["text"], want);
            assert_eq!(r["choices"][0]["finish_reason"], if stats.stopped_on_eos { "stop" } else { "length" });
            assert_eq!(r["usage"]["prompt_tokens"], 5);
            assert_eq!(r["usage"]["completion_tokens"], stats.generated_tokens);

            let body =
                json!({"prompt": "Hello", "max_tokens": 20, "stream": true, "stream_options": {"include_usage": true}});
            let events = post_stream(addr, "/v1/completions", body);
            let (usage, events) = events.split_last().unwrap();
            assert_eq!(usage["choices"], json!([]));
            assert_eq!(usage["usage"]["prompt_tokens_details"]["cached_tokens"], 4);
            let text: String = events.iter().map(|e| e["choices"][0]["text"].as_str().unwrap()).collect();
            assert_eq!(text, want);
        },
    );
}

#[test]
fn chat_reuses_the_conversation_so_far() {
    with_server(
        config(),
        || Ok(engine()),
        |addr| {
            let path = "/v1/chat/completions";
            let user = json!({"role": "user", "content": "Hi"});
            let (status, r) = post(addr, path, json!({"messages": [user], "max_tokens": 8}));
            assert_eq!(status, 200, "{r}");
            assert_eq!(r["object"], "chat.completion");
            let answer = &r["choices"][0]["message"];
            assert_eq!(answer["role"], "assistant");

            let body = json!({"messages": [user], "max_tokens": 8, "stream": true});
            let events = post_stream(addr, path, body);
            assert_eq!(events[0]["choices"][0]["delta"]["role"], "assistant");
            let deltas = events.iter().filter_map(|e| e["choices"][0]["delta"]["content"].as_str());
            assert_eq!(deltas.collect::<String>(), answer["content"].as_str().unwrap());
            assert!(events.last().unwrap()["choices"][0]["finish_reason"].is_string());

            // The next turn begins with the whole first prompt.
            let (_, next) = post(addr, path, json!({"messages": [user, answer, user], "max_tokens": 1}));
            let cached = next["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
            assert!(cached >= r["usage"]["prompt_tokens"].as_u64().unwrap(), "{cached} cached");
        },
    );
}

#[test]
fn stop_sequences_end_the_output_before_them() {
    let mut full = String::new();
    engine().generate_stream("Hello", 30, |t| full.push_str(t));
    let third = full.chars().nth(3).unwrap().to_string();
    let want = &full[..full.find(&third).unwrap()];
    with_server(
        config(),
        || Ok(engine()),
        |addr| {
            let body = json!({"prompt": "Hello", "max_tokens": 30, "stop": [third]});
            let (_, r) = post(addr, "/v1/completions", body);
            assert_eq!(r["choices"][0]["text"], want);
            assert_eq!(r["choices"][0]["finish_reason"], "stop");
        },
    );
}

#[test]
fn bad_requests_get_openai_errors_and_the_server_goes_on() {
    with_server(
        ServeConfig { api_key: Some("secret".into()), ..config() },
        || Ok(engine()),
        |addr| {
            let auth = format!("{JSON}Authorization: Bearer secret\r\n");
            let chat = "/v1/chat/completions";
            let ok = json!({"prompt": "a", "max_tokens": 1}).to_string();
            let long = json!({"prompt": "a".repeat(CONTEXT)}).to_string();
            let token = json!({"prompt": [258]}).to_string();
            let empty = json!({"prompt": ""}).to_string();
            for (method, path, headers, body, want) in [
                ("GET", "/health", "", "", 200),
                ("GET", "/v1/models", "", "", 401),
                ("GET", "/v1/models", "Authorization: Bearer secreT\r\n", "", 401),
                ("GET", "/v1/models", "Authorization: Bearer secret\r\n", "", 200),
                ("GET", "/v1/models/tiny", "Authorization: Bearer secret\r\n", "", 200),
                ("GET", "/v1/models/other", "Authorization: Bearer secret\r\n", "", 404),
                ("POST", "/v1/completions", JSON, &ok, 401),
                ("POST", "/v1/completions", "Content-Type: text/plain\r\nAuthorization: Bearer secret\r\n", &ok, 415),
                ("GET", chat, &auth, "", 405),
                ("POST", chat, &auth, "{", 400),
                ("POST", "/v1/completions", &auth, &long, 400),
                ("POST", "/v1/completions", &auth, &token, 400),
                ("POST", "/v1/completions", &auth, &empty, 400),
                ("POST", "/v1/completions", &auth, &ok, 200),
            ] {
                let (status, text) = receive(send(addr, method, path, headers, body));
                assert_eq!(status, want, "{method} {path}: {text}");
                let v: Value = serde_json::from_str(&text).unwrap();
                assert_eq!(v["error"]["message"].is_string(), want >= 400, "{v}");
                if body == long {
                    assert_eq!(v["error"]["code"], "context_length_exceeded");
                }
            }
        },
    );
}

#[test]
fn a_full_queue_is_refused_at_once() {
    with_server(
        ServeConfig { max_queue: 0, ..config() },
        || Ok(engine()),
        |addr| {
            // Holds the only place: its body never arrives in full.
            let mut slow = TcpStream::connect(addr).unwrap();
            write!(slow, "POST /v1/completions HTTP/1.1\r\nHost: x\r\n{JSON}Content-Length: 5000\r\n\r\n{{").unwrap();
            let body = json!({"prompt": "a", "max_tokens": 1});
            let mut status = 200;
            for _ in 0..200 {
                status = post(addr, "/v1/completions", body.clone()).0;
                if status == 503 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(status, 503);
            assert_eq!(receive(send(addr, "GET", "/health", "", "")).0, 200);
            // Its place is free again once it is gone.
            drop(slow);
            for _ in 0..200 {
                status = post(addr, "/v1/completions", body.clone()).0;
                if status == 200 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(status, 200);
        },
    );
}

#[test]
fn the_engine_is_rebuilt_after_a_failure() {
    let builds = AtomicUsize::new(0);
    let build = || match builds.fetch_add(1, SeqCst) {
        // Fails once while rebuilding, too.
        1 => anyhow::bail!("no memory"),
        _ => Ok(engine()),
    };
    let mut worker = Worker::new(build, "auto", config().defaults).unwrap();
    let ask = |w: &mut Worker, input| {
        let request = GenRequest {
            input,
            max_tokens: Some(3),
            temperature: None,
            top_k: None,
            top_p: None,
            seed: None,
            stop: vec![],
            stream: false,
            include_usage: false,
        };
        let (tx, rx) = channel();
        w.run(&request, &tx);
        drop(tx);
        rx.iter().last().unwrap()
    };
    let text = || api::Input::Text("ab".into());
    assert!(matches!(ask(&mut worker, text()), Event::Finished(..)));
    worker.panic_next = true;
    assert!(matches!(ask(&mut worker, text()), Event::Failed(e) if e.status == 500));
    assert!(matches!(ask(&mut worker, text()), Event::Failed(e) if e.status == 500));
    assert!(matches!(ask(&mut worker, text()), Event::Finished(..)));
    assert_eq!(builds.load(SeqCst), 3);
}

/// Losing the GPU's memory in the middle of a generation changes nothing in its output.
#[test]
fn a_generation_survives_a_suspend() {
    let builds = AtomicUsize::new(0);
    let build = || {
        builds.fetch_add(1, SeqCst);
        Ok(engine())
    };
    let mut worker = Worker::new(build, "auto", config().defaults).unwrap();
    let request = api::parse_completion(br#"{"prompt": "Hello", "max_tokens": 12}"#).unwrap();
    let mut output = |lose_after| {
        worker.lose_after = lose_after;
        let (tx, rx) = channel();
        worker.run(&request, &tx).unwrap();
        drop(tx);
        rx.iter().filter_map(|e| if let Event::Text(t) = e { Some(t) } else { None }).collect::<String>()
    };
    let want = output(None);
    // The first check comes before the prompt, the others before each sampled token.
    for lose_after in [0, 1, 6] {
        assert_eq!(output(Some(lose_after)), want, "lost at check {lose_after}");
    }
    assert_eq!(builds.load(SeqCst), 4);
}
