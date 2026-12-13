//! The subset of OpenAI's API that the server speaks: request parsing and validation, and
//! the JSON of responses.
//!
//! A parameter the server cannot honour (several choices, tools, penalties, log
//! probabilities) is refused rather than ignored, because ignoring it would return something
//! other than what was asked for. Unknown fields are ignored, as OpenAI's clients add new ones.

use ferrum_infer::chat::{Message, Role};
use serde::Deserialize;
use serde_json::{json, Value};

/// Most stop sequences a request may give.
const MAX_STOPS: usize = 16;

/// An error response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApiError {
    /// HTTP status.
    pub status: u16,
    /// What went wrong, for a person.
    pub message: String,
    /// Machine-readable reason, if there is an established one.
    pub code: Option<&'static str>,
}

impl ApiError {
    /// An error with `status` and no code.
    pub fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into(), code: None }
    }

    /// 400: the request cannot be served as it is.
    pub fn bad_request(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }

    /// The error in OpenAI's format.
    pub fn body(&self) -> Value {
        let kind = match self.status {
            401 => "authentication_error",
            400..=499 => "invalid_request_error",
            _ => "server_error",
        };
        json!({"error": {"message": self.message, "type": kind, "param": null, "code": self.code}})
    }
}

/// What to continue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Input {
    /// A conversation, to be formatted with the model's chat template.
    Chat(Vec<Message>),
    /// Raw text.
    Text(String),
    /// Token ids, used as they are.
    Tokens(Vec<u32>),
}

/// A validated generation request. `None` leaves a setting to the server's default.
#[derive(Debug, Clone, PartialEq)]
pub struct GenRequest {
    /// What to continue.
    pub input: Input,
    /// Most tokens to generate (the context length bounds it in any case).
    pub max_tokens: Option<usize>,
    /// Sampling temperature; 0 is greedy.
    pub temperature: Option<f32>,
    /// Top-k cutoff; 0 disables it. An extension to OpenAI's API.
    pub top_k: Option<usize>,
    /// Nucleus cutoff.
    pub top_p: Option<f32>,
    /// Sampling seed; random if not given.
    pub seed: Option<u64>,
    /// Texts that end the generation. They are not part of the output.
    pub stop: Vec<String>,
    /// Send the output as server-sent events while it is generated.
    pub stream: bool,
    /// End a stream with a chunk that holds the token counts.
    pub include_usage: bool,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize, Default)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

/// Fields common to both endpoints.
#[derive(Deserialize)]
struct Common {
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    temperature: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<OneOrMany>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    // Accepted only at the value that asks for nothing.
    n: Option<u64>,
    best_of: Option<u64>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logprobs: Option<Value>,
    logit_bias: Option<Value>,
    echo: Option<bool>,
    suffix: Option<String>,
    tools: Option<Vec<Value>>,
    functions: Option<Vec<Value>>,
    response_format: Option<Value>,
}

#[derive(Deserialize)]
struct ChatBody {
    messages: Vec<ChatMessage>,
    #[serde(flatten)]
    common: Common,
}

#[derive(Deserialize)]
struct ChatMessage {
    role: String,
    content: Option<Content>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize)]
struct ContentPart {
    #[serde(rename = "type")]
    kind: String,
    text: Option<String>,
}

#[derive(Deserialize)]
struct CompletionBody {
    prompt: Prompt,
    #[serde(flatten)]
    common: Common,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Text(String),
    Tokens(Vec<u32>),
    Texts(Vec<String>),
}

fn parse<T: for<'a> Deserialize<'a>>(body: &[u8]) -> Result<T, ApiError> {
    serde_json::from_slice(body).map_err(|e| ApiError::bad_request(format!("invalid request body: {e}")))
}

/// Parses the body of `POST /v1/chat/completions`.
pub fn parse_chat(body: &[u8]) -> Result<GenRequest, ApiError> {
    let body: ChatBody = parse(body)?;
    if body.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let messages = body.messages.into_iter().map(message).collect::<Result<_, _>>()?;
    request(Input::Chat(messages), body.common)
}

/// Parses the body of `POST /v1/completions`.
pub fn parse_completion(body: &[u8]) -> Result<GenRequest, ApiError> {
    let body: CompletionBody = parse(body)?;
    let input = match body.prompt {
        Prompt::Text(t) => Input::Text(t),
        Prompt::Texts(mut t) if t.len() == 1 => Input::Text(t.remove(0)),
        Prompt::Texts(_) => return Err(ApiError::bad_request("only one prompt per request is supported")),
        Prompt::Tokens(ids) => Input::Tokens(ids),
    };
    request(input, body.common)
}

fn message(m: ChatMessage) -> Result<Message, ApiError> {
    let role = match m.role.as_str() {
        "developer" => Role::System, // OpenAI's newer name for it
        name => Role::from_name(name)
            .ok_or_else(|| ApiError::bad_request(format!("message role {name:?} is not supported")))?,
    };
    let content = match m.content {
        Some(Content::Text(t)) => t,
        Some(Content::Parts(parts)) => {
            let mut text = String::new();
            for p in parts {
                match p.text {
                    Some(t) if p.kind == "text" => text.push_str(&t),
                    _ => return Err(ApiError::bad_request(format!("content of type {:?} is not supported", p.kind))),
                }
            }
            text
        }
        None => return Err(ApiError::bad_request("a message has no content")),
    };
    Ok(Message::new(role, content))
}

fn request(input: Input, c: Common) -> Result<GenRequest, ApiError> {
    let zero = |p: Option<f32>| p.is_none_or(|v| v == 0.0);
    let one = |n: Option<u64>| n.is_none_or(|n| n == 1);
    let unused = |v: &Option<Value>| match v {
        None | Some(Value::Null | Value::Bool(false)) => true,
        Some(Value::Object(o)) => o.is_empty(),
        Some(_) => false,
    };
    let plain_text = c.response_format.as_ref().is_none_or(|f| f.is_null() || f["type"] == "text");
    let supported = [
        ("n", one(c.n)),
        ("best_of", one(c.best_of)),
        ("presence_penalty", zero(c.presence_penalty)),
        ("frequency_penalty", zero(c.frequency_penalty)),
        ("logprobs", unused(&c.logprobs)),
        ("logit_bias", unused(&c.logit_bias)),
        ("echo", !c.echo.unwrap_or(false)),
        ("suffix", c.suffix.as_ref().is_none_or(String::is_empty)),
        ("tools", c.tools.as_ref().is_none_or(Vec::is_empty)),
        ("functions", c.functions.as_ref().is_none_or(Vec::is_empty)),
        ("response_format", plain_text),
    ];
    if let Some((name, _)) = supported.iter().find(|(_, ok)| !ok) {
        return Err(ApiError::bad_request(format!("this value of {name} is not supported")));
    }

    let max_tokens = c.max_completion_tokens.or(c.max_tokens);
    if max_tokens == Some(0) {
        return Err(ApiError::bad_request("max_tokens must be at least 1"));
    }
    if c.temperature.is_some_and(|t| !(0.0..=2.0).contains(&t)) {
        return Err(ApiError::bad_request("temperature must be between 0 and 2"));
    }
    if c.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0)) {
        return Err(ApiError::bad_request("top_p must be above 0 and at most 1"));
    }
    let stop = match c.stop {
        None => Vec::new(),
        Some(OneOrMany::One(s)) => vec![s],
        Some(OneOrMany::Many(s)) => s,
    };
    if stop.len() > MAX_STOPS || stop.iter().any(String::is_empty) {
        return Err(ApiError::bad_request(format!("stop takes up to {MAX_STOPS} non-empty strings")));
    }
    Ok(GenRequest {
        input,
        max_tokens,
        temperature: c.temperature,
        top_k: c.top_k,
        top_p: c.top_p,
        seed: c.seed.map(|s| s as u64),
        stop,
        stream: c.stream.unwrap_or(false),
        include_usage: c.stream_options.unwrap_or_default().include_usage,
    })
}

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// The model ended its answer, or produced a stop sequence.
    Stop,
    /// `max_tokens`, or the context length, was reached.
    Length,
}

impl FinishReason {
    fn name(self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
        }
    }
}

/// Token counts of a generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// Tokens of the prompt, with the chat template's.
    pub prompt: usize,
    /// How many of them were already in the KV-cache.
    pub cached: usize,
    /// Tokens generated.
    pub completion: usize,
}

impl Usage {
    fn json(self) -> Value {
        json!({
            "prompt_tokens": self.prompt,
            "completion_tokens": self.completion,
            "total_tokens": self.prompt + self.completion,
            "prompt_tokens_details": {"cached_tokens": self.cached},
        })
    }
}

/// Builds the response objects of one request.
pub struct Responder {
    /// Whether this is a chat completion rather than a text completion.
    pub chat: bool,
    /// Response id.
    pub id: String,
    /// Creation time (Unix seconds).
    pub created: u64,
    /// Model name.
    pub model: String,
}

impl Responder {
    fn object(&self, kind: &str, choices: Value) -> Value {
        json!({"id": self.id, "object": kind, "created": self.created, "model": self.model, "choices": choices})
    }

    /// The complete response.
    pub fn full(&self, text: &str, finish: FinishReason, usage: Usage) -> Value {
        let mut v = if self.chat {
            let message = json!({"role": "assistant", "content": text});
            let choice = json!({"index": 0, "message": message, "logprobs": null, "finish_reason": finish.name()});
            self.object("chat.completion", json!([choice]))
        } else {
            let choice = json!({"index": 0, "text": text, "logprobs": null, "finish_reason": finish.name()});
            self.object("text_completion", json!([choice]))
        };
        v["usage"] = usage.json();
        v
    }

    fn chunk(&self, delta: Value, text: &str, finish: Option<FinishReason>) -> Value {
        let finish = finish.map(FinishReason::name);
        if self.chat {
            let choice = json!({"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish});
            self.object("chat.completion.chunk", json!([choice]))
        } else {
            let choice = json!({"index": 0, "text": text, "logprobs": null, "finish_reason": finish});
            self.object("text_completion", json!([choice]))
        }
    }

    /// The first chunk of a stream, if the endpoint has one: it names the author.
    pub fn opening(&self) -> Option<Value> {
        self.chat.then(|| self.chunk(json!({"role": "assistant", "content": ""}), "", None))
    }

    /// A chunk with more text.
    pub fn delta(&self, text: &str) -> Value {
        self.chunk(json!({"content": text}), text, None)
    }

    /// The chunk that says why the generation ended.
    pub fn closing(&self, finish: FinishReason) -> Value {
        self.chunk(json!({}), "", Some(finish))
    }

    /// The chunk with the token counts, which has no choices.
    pub fn usage(&self, usage: Usage) -> Value {
        let mut v = self.object(if self.chat { "chat.completion.chunk" } else { "text_completion" }, json!([]));
        v["usage"] = usage.json();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(extra: Value) -> Result<GenRequest, ApiError> {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        parse_chat(body.to_string().as_bytes())
    }

    #[test]
    fn parses_what_clients_send() {
        let r = chat(json!({
            "max_tokens": 5, "temperature": 0, "top_p": 0.5, "seed": -1, "stop": "END", "stream": true,
            "stream_options": {"include_usage": true}, "n": 1, "user": "u", "some_new_field": {"a": 1},
            "presence_penalty": 0, "logprobs": false, "tools": [], "response_format": {"type": "text"},
        }))
        .unwrap();
        assert_eq!((r.max_tokens, r.temperature, r.top_p), (Some(5), Some(0.0), Some(0.5)));
        assert_eq!((r.seed, r.stop, r.stream, r.include_usage), (Some(u64::MAX), vec!["END".to_string()], true, true));

        // Newer names, content parts, nulls.
        let body = json!({"messages": [
            {"role": "developer", "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
        ], "max_completion_tokens": 7, "temperature": null, "stop": null});
        let r = parse_chat(body.to_string().as_bytes()).unwrap();
        let want = vec![Message::new(Role::System, "Be brief."), Message::new(Role::User, "ab")];
        assert_eq!((r.input, r.max_tokens, r.temperature), (Input::Chat(want), Some(7), None));

        let completion = |prompt: Value| parse_completion(json!({"prompt": prompt}).to_string().as_bytes());
        assert_eq!(completion(json!("x")).unwrap().input, Input::Text("x".into()));
        assert_eq!(completion(json!(["x"])).unwrap().input, Input::Text("x".into()));
        assert_eq!(completion(json!([1, 2])).unwrap().input, Input::Tokens(vec![1, 2]));
        assert!(completion(json!(["x", "y"])).is_err());
    }

    #[test]
    fn refuses_what_it_would_otherwise_ignore_or_mishandle() {
        for (name, value) in [
            ("n", json!(2)),
            ("presence_penalty", json!(0.5)),
            ("logprobs", json!(true)),
            ("logit_bias", json!({"5": 1})),
            ("tools", json!([{"type": "function"}])),
            ("response_format", json!({"type": "json_object"})),
            ("max_tokens", json!(0)),
            ("max_tokens", json!(-1)),
            ("temperature", json!(3)),
            ("top_p", json!(0)),
            ("stop", json!("")),
            ("messages", json!([])),
            ("messages", json!([{"role": "tool", "content": "x"}])),
            ("messages", json!([{"role": "user"}])),
            ("messages", json!([{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}])),
        ] {
            let e = chat(json!({name: value})).expect_err(name);
            assert_eq!(e.status, 400);
            assert_eq!(e.body()["error"]["type"], "invalid_request_error");
        }
        assert_eq!(parse_chat(b"{").unwrap_err().status, 400);
    }
}
