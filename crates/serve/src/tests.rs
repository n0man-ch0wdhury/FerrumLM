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
use crate::api::FinishReason;
use crate::step_size::StepSize;
use std::sync::mpsc::Receiver;
use std::time::Duration;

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
        parallel: None,
        kv_tokens: None,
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
        let running = s.spawn(move || server.run(build, |_, _| {}).unwrap());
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

fn request(prompt: &str, max_tokens: usize) -> GenRequest {
    api::parse_completion(json!({"prompt": prompt, "max_tokens": max_tokens}).to_string().as_bytes()).unwrap()
}

fn worker<'a, E: Into<Engines>>(build: impl FnMut() -> anyhow::Result<E> + 'a, parallel: usize) -> Worker<'a> {
    let mut w = Worker::new(build, "auto", config().defaults, Some(parallel), None).unwrap();
    w.step_size = StepSize::new(Duration::ZERO); // always the smallest, whatever the machine
    w
}

/// Queues `request` and returns where its events arrive.
fn submit(w: &mut Worker, request: GenRequest) -> Receiver<Event> {
    let (events, received) = channel();
    w.submit(Job { request, events });
    received
}

/// The text of the events so far, and the last event if it is not text.
fn read(events: &Receiver<Event>) -> (String, Option<Event>) {
    let (mut text, mut last) = (String::new(), None);
    for e in events.try_iter() {
        match e {
            Event::Text(t) => text.push_str(&t),
            other => last = Some(other),
        }
    }
    (text, last)
}

fn finish(w: &mut Worker) {
    while !w.is_idle() {
        w.step();
    }
}

#[test]
fn the_engine_is_rebuilt_after_a_failure() {
    let builds = AtomicUsize::new(0);
    let build = || match builds.fetch_add(1, SeqCst) {
        // Fails once while rebuilding, too.
        1 => anyhow::bail!("no memory"),
        _ => Ok(engine()),
    };
    let mut w = worker(build, 2);
    let mut ask = |panic| {
        // Two that run, and one that waits.
        let events = [(); 3].map(|_| submit(&mut w, request("ab", 3)));
        w.step();
        w.panic_next = panic;
        finish(&mut w);
        events.map(|e| match read(&e).1.unwrap() {
            Event::Finished(..) => true,
            Event::Failed(e) if e.status == 500 => false,
            other => panic!("{other:?}"),
        })
    };
    assert_eq!(ask(false), [true; 3]);
    // The one that waits meets the failing rebuild.
    assert_eq!(ask(true), [false; 3]);
    assert_eq!(ask(false), [true; 3]);
    // Now the rebuild works, so it runs.
    assert_eq!(ask(true), [false, false, true]);
    assert_eq!(builds.load(SeqCst), 4);
}

/// Losing the GPU's memory in the middle of generations changes nothing in their output.
#[test]
fn generations_survive_a_suspend() {
    let builds = AtomicUsize::new(0);
    let build = || {
        builds.fetch_add(1, SeqCst);
        Ok(engine())
    };
    let mut w = worker(build, 2);
    let mut output = |lose_after| {
        w.lose_after = lose_after;
        let events = [("Hello", 12), ("A second one", 9)].map(|(p, n)| submit(&mut w, request(p, n)));
        finish(&mut w);
        events.map(|e| {
            let (text, last) = read(&e);
            assert!(matches!(last, Some(Event::Finished(..))), "{last:?}");
            text
        })
    };
    let want = output(None);
    // The first check comes before the prompts, the others before each sampled token.
    for lose_after in [0, 1, 6] {
        assert_eq!(output(Some(lose_after)), want, "lost at check {lose_after}");
    }
    assert_eq!(builds.load(SeqCst), 4);
}

#[test]
fn requests_join_and_leave_while_others_run() {
    let mut w = worker(|| Ok(engine()), 2);
    let long = submit(&mut w, request("Hello", 60));
    for _ in 0..5 {
        w.step();
    }
    assert!(!read(&long).0.is_empty());
    let [short, third] = [4, 5].map(|n| submit(&mut w, request("Hi", n)));
    for _ in 0..7 {
        w.step();
    }
    assert!(matches!(read(&short).1, Some(Event::Finished(FinishReason::Length, u)) if u.completion == 4));
    // The third took its place, and the first still runs.
    assert!(matches!(read(&third).1, Some(Event::Started)));
    assert!(!matches!(read(&long).1, Some(Event::Finished(..))));
    finish(&mut w);
    assert!(matches!(read(&long).1, Some(Event::Finished(_, u)) if u.completion == 60));
}

#[test]
fn a_long_prompt_does_not_hold_up_the_others() {
    let mut w = worker(|| Ok(engine()), 2);
    let running = submit(&mut w, request("Hello", 40));
    w.step();
    w.step();
    let before = w.engine().unwrap().history().len();
    let long = submit(&mut w, request(&"x".repeat(200), 2));
    // 200 tokens take four steps of 64, in each of which the other gets a token.
    for step in 0..4 {
        assert!(read(&long).1.is_none(), "started at step {step}");
        w.step();
    }
    let engine = w.engine().unwrap();
    engine.select(0);
    assert_eq!(engine.pos(), before + 4);
    w.step();
    assert!(matches!(read(&long).1, Some(Event::Started)));
    finish(&mut w);
    drop(running);
}

#[test]
fn a_disconnected_client_frees_its_place() {
    let mut w = worker(|| Ok(engine()), 1);
    drop(submit(&mut w, request("Hello", 200)));
    let next = submit(&mut w, request("Hi", 1));
    for _ in 0..6 {
        w.step();
    }
    assert!(w.is_idle());
    assert!(matches!(read(&next).1, Some(Event::Finished(..))));
}

#[test]
fn conversations_keep_their_caches() {
    let mut w = worker(|| Ok(engine()), 2);
    let mut cached = |prompt: &str| {
        let events = submit(&mut w, request(prompt, 1));
        finish(&mut w);
        let Some(Event::Finished(_, usage)) = read(&events).1 else { panic!("{prompt}: not finished") };
        usage.cached
    };
    // Two conversations with the same beginning, taking turns.
    assert_eq!(cached("chat: what is a cat?"), 0);
    assert_eq!(cached("chat: tell me a story"), 6);
    assert_eq!(cached("chat: what is a cat? And a dog?"), 20);
    assert_eq!(cached("chat: tell me a story about cats"), 21);
    // A third replaces the one that was idle for longer, of which it keeps the beginning.
    assert_eq!(cached("chat: hello there, you"), 6);
    assert_eq!(cached("chat: tell me a story about cats, please"), 32);
}

#[test]
fn concurrent_clients_get_the_answers_they_would_get_alone() {
    let bodies: Vec<Value> = (0..12)
        .map(|i| {
            let prompt = "One two three four. ".repeat(1 + i % 5) + &i.to_string();
            json!({"prompt": prompt, "max_tokens": 5 + 7 * (i % 4), "temperature": (i % 3) as f32 * 0.5, "seed": i})
        })
        .collect();
    let config = |parallel| ServeConfig { parallel: Some(parallel), max_queue: 20, ..config() };
    let text = |(status, r): (u16, Value)| {
        assert_eq!(status, 200, "{r}");
        r["choices"][0]["text"].as_str().unwrap().to_string()
    };
    let mut want = Vec::new();
    with_server(
        config(1),
        || Ok(engine()),
        |addr| {
            want = bodies.iter().map(|b| text(post(addr, "/v1/completions", b.clone()))).collect();
        },
    );
    with_server(
        config(3),
        || Ok(engine()),
        |addr| {
            let got: Vec<String> = std::thread::scope(|s| {
                let clients: Vec<_> =
                    bodies.iter().map(|b| s.spawn(move || text(post(addr, "/v1/completions", b.clone())))).collect();
                clients.into_iter().map(|c| c.join().unwrap()).collect()
            });
            assert_eq!(got, want);
        },
    );
}

/// Requests that together need more KV-cache than there is all finish, with the output they
/// have when there is enough.
#[test]
fn requests_share_a_small_kv_cache() {
    if !ferrum_tensor::device::gpu_for_test("the shared KV-cache check") {
        return;
    }
    let build = || {
        let cfg = ModelConfig { vocab_size: 258, max_seq_len: 1024, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg, 5).unwrap();
        Ok(InferenceEngine::on_device(model, tokenizer(), Sampler::greedy(), Device::Gpu))
    };
    // Runs (prompt, tokens to generate) and returns the outputs and the number of preemptions.
    let run = |kv_tokens, requests: &[(String, usize)]| {
        let mut w = Worker::new(build, "auto", config().defaults, Some(3), kv_tokens).unwrap();
        // An idle conversation, whose cache goes first.
        let idle = submit(&mut w, request(&"z".repeat(300), 1));
        finish(&mut w);
        drop(idle);
        let events: Vec<_> = requests.iter().map(|(prompt, n)| submit(&mut w, request(prompt, *n))).collect();
        let mut steps = 0;
        while !w.is_idle() {
            w.step();
            steps += 1;
            assert!(steps < 10_000, "the requests do not finish");
        }
        let texts: Vec<_> = events
            .iter()
            .map(|e| {
                let (text, last) = read(e);
                let Some(Event::Finished(_, usage)) = last else { panic!("{last:?}") };
                assert!(usage.cached < usage.prompt);
                (text, usage.completion)
            })
            .collect();
        (texts, w.preempted)
    };
    let check = |requests: &[(String, usize)]| {
        let (want, none) = run(None, requests);
        assert_eq!(none, 0);
        let (got, preempted) = run(Some(1024), requests);
        assert_eq!(got, want);
        preempted
    };
    let requests = |beginning: &str, sizes: &[(usize, usize)]| -> Vec<_> {
        let prompt = |(i, &(len, n)): (usize, &(usize, usize))| {
            (beginning.to_string() + &"abcdefg"[i..i + 2].repeat(len / 2), n)
        };
        sizes.iter().enumerate().map(prompt).collect()
    };
    let sizes = [(240, 300), (200, 400), (500, 100), (900, 60), (20, 30)];
    assert!(check(&requests("", &sizes)) > 0, "the cache was never full");
    // With a beginning whose pages they share. A request that waits for room must not keep one
    // that an older request still writes to.
    let beginning = "The same. ".repeat(10);
    check(&requests(&beginning, &sizes));
    // Short prompts that only run out of room while they generate.
    let preempted = check(&requests(&beginning, &[(20, 700), (22, 690), (24, 680)]));
    assert!(preempted > 0, "the cache was never full");
    // Any mix: prompts that begin with parts of the same text, of any length.
    let text: String = (0..900u32).map(|i| char::from(b'a' + (i * i % 23) as u8)).collect();
    let mut seed = 7u32;
    let mut random = |n: usize| {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize % n
    };
    let mut preempted = 0;
    for _ in 0..6 {
        let mix: Vec<_> = (0..10)
            .map(|i| {
                let len = 1 + random(700);
                (format!("{}{i}", &text[..len]), 1 + random(1000 - len))
            })
            .collect();
        preempted += check(&mix);
    }
    assert!(preempted > 0, "the cache was never full");
}

/// Requests with the same beginning run it once: those that arrive together, one that arrives
/// while another is generating, and one after the others have finished.
#[test]
fn requests_share_the_beginning_of_their_prompts() {
    let build = |device| {
        let cfg = ModelConfig { vocab_size: 258, max_seq_len: 1024, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg, 5).unwrap();
        Ok(InferenceEngine::on_device(model, tokenizer(), Sampler::greedy(), device))
    };
    let system = "You are a helpful assistant. ".repeat(20); // 580 tokens
    let mut devices = vec![Device::Cpu];
    if ferrum_tensor::device::gpu_for_test("the shared prompt check") {
        devices.push(Device::Gpu);
    }
    for device in devices {
        let finished = |e: &Receiver<Event>| {
            let (text, last) = read(e);
            let Some(Event::Finished(_, usage)) = last else { panic!("{last:?}") };
            (text, usage.cached)
        };
        let prompts: Vec<String> =
            ["cat", "dog", "bird", "ox", "a fox"].iter().map(|q| format!("{system}{q}")).collect();
        let want: Vec<String> = prompts
            .iter()
            .map(|p| {
                let mut w = worker(|| build(device), 1);
                let e = submit(&mut w, request(p, 20));
                finish(&mut w);
                finished(&e).0
            })
            .collect();
        let mut w = worker(|| build(device), 4);
        let together: Vec<_> = prompts[..3].iter().map(|p| submit(&mut w, request(p, 20))).collect();
        for _ in 0..4 {
            w.step();
        }
        let later = submit(&mut w, request(&prompts[3], 20));
        finish(&mut w);
        let last = submit(&mut w, request(&prompts[4], 20));
        finish(&mut w);
        let (got, cached): (Vec<_>, Vec<_>) = together.iter().chain([&later, &last]).map(finished).unzip();
        assert_eq!(got, want, "{device:?}");
        assert_eq!(cached, [0, 580, 580, 580, 580], "{device:?}");
    }
}

/// With a draft model, whether it guesses everything or nearly nothing, a server gives the output
/// it gives without one: to requests on their own, to those that others join, and across a suspend.
#[test]
fn a_draft_model_does_not_change_the_output() {
    use ferrum_infer::speculative::Speculator;
    let on = |device, seed| {
        let cfg = ModelConfig { vocab_size: 258, max_seq_len: 1024, ..ModelConfig::tiny_test() };
        let model = FerrumForCausalLM::new(cfg, seed).unwrap();
        InferenceEngine::on_device(model, tokenizer(), Sampler::greedy(), device)
    };
    let long = "A prompt that the draft cannot catch up with at once. ".repeat(13); // 702 tokens
    let with_stop = |stop: &str| GenRequest { stop: vec![stop.into()], ..request("Hello", 60) };
    // Alone, with others that come and go, and the first conversation again.
    let run = |w: &mut Worker, stop: &str| {
        let mut events = Vec::new();
        for alone in [request("Hello", 60), with_stop(stop), request("Hello", 1), request(&long, 1000)] {
            events.push(submit(w, alone));
            finish(w);
        }
        events.push(submit(w, request(&long, 80)));
        (0..9).for_each(|_| w.step());
        events.push(submit(w, request("Joins", 10)));
        finish(w);
        events.push(submit(w, request("Hello", 70)));
        w.lose_after = Some(5);
        finish(w);
        let end = |e: &Receiver<Event>| match read(e) {
            (text, Some(Event::Finished(reason, usage))) => (text, reason, usage.completion),
            (_, other) => panic!("{other:?}"),
        };
        events.iter().map(end).collect::<Vec<_>>()
    };
    let gpu = ferrum_tensor::device::gpu_for_test("serving with a draft model");
    for device in [Device::Cpu].into_iter().chain(gpu.then_some(Device::Gpu)) {
        let mut plain = worker(|| Ok(on(device, 5)), 2);
        let hello = submit(&mut plain, request("Hello", 60));
        finish(&mut plain);
        let stop: String = read(&hello).0.chars().skip(11).take(2).collect();
        let want = run(&mut plain, &stop);
        assert!(want[1].0.len() < want[0].0.len(), "the stop sequence does nothing");
        for (seed, k) in [(5, Some(3)), (6, Some(3)), (5, None), (6, None)] {
            let build = || {
                let target = on(device, 5);
                let draft = Some(Speculator::new(on(device, seed), &target, k)?);
                Ok(Engines { target, draft })
            };
            let mut w = worker(build, 2);
            assert_eq!(run(&mut w, &stop), want, "{device:?}, draft {seed}, k = {k:?}");
            assert!(w.drafted.0 > 0, "the draft was not used");
        }
    }
}

/// The draft helps one request or two. It stays out of the way of more, and of those whose client
/// wants the same output again.
#[test]
fn the_draft_model_is_for_one_or_two_requests() {
    use ferrum_infer::speculative::Speculator;
    let build = || {
        let target = engine();
        let draft = Some(Speculator::new(engine(), &target, Some(3))?);
        Ok(Engines { target, draft })
    };
    let mut w = worker(build, 3);
    let mut rounds = |requests: Vec<GenRequest>| {
        w.drafted = (0, 0);
        let events: Vec<_> = requests.into_iter().map(|r| submit(&mut w, r)).collect();
        finish(&mut w);
        for e in &events {
            assert!(matches!(e.try_recv(), Ok(Event::Started)));
            assert!(matches!(read(e).1, Some(Event::Finished(..))));
        }
        w.drafted
    };
    let sampled = |seed| GenRequest { seed, temperature: Some(1.0), top_k: Some(1), ..request("Hello", 21) };
    // The first token comes from the prompt, and the others four at a time.
    assert_eq!(rounds(vec![request("Hello", 21)]), (15, 5));
    // Now the prompt is cached up to its last token, so that the first round starts there.
    assert_eq!(rounds(vec![sampled(None)]), (15, 6));
    assert_eq!(rounds(vec![sampled(Some(1))]), (0, 0));
    assert_eq!(rounds(vec![GenRequest { seed: Some(1), ..request("Hello", 21) }]), (15, 6));
    // Two at a time, and the last token alone.
    let (proposals, steps) = rounds(vec![request("Hello", 21), request("Hello", 21)]);
    assert!(proposals >= 18 && (10..=14).contains(&steps), "{proposals} proposals in {steps} rounds");
    let seeded = GenRequest { seed: Some(1), ..sampled(Some(1)) };
    assert_eq!(rounds(vec![request("Hello", 2), seeded]), (0, 0));
    let (_, steps) = rounds(vec![request("Hello", 21), request("Hello", 21), request("Hello", 21)]);
    assert!(steps <= 1, "{steps} rounds with three requests");
}
