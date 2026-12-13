//! The connection side of the server: routing, authentication and writing responses.

use std::io::{Read, Write};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response};

use crate::api::{self, ApiError, Responder};
use crate::worker::Event;
use crate::{Job, Shared};

/// Largest request body. A 128K-token conversation is well under 1 MB of text.
const MAX_BODY: usize = 8 << 20;

/// Accepts requests until the server is stopped, each on a thread of its own.
pub fn accept(http: &tiny_http::Server, shared: &Arc<Shared>, jobs: Sender<Job>) {
    for request in http.incoming_requests() {
        // Counted here rather than on the thread, so that requests still sending their body
        // are bounded too.
        let slot = (*request.method() == Method::Post).then(|| Slot::new(shared));
        let (shared, jobs) = (shared.clone(), jobs.clone());
        std::thread::spawn(move || {
            // An error here means that the client is gone.
            let _ = handle(request, &shared, jobs, slot);
        });
    }
}

/// A place among the requests being served, given back when dropped.
struct Slot {
    shared: Arc<Shared>,
    /// Whether the place is within the limit.
    granted: bool,
}

impl Slot {
    fn new(shared: &Arc<Shared>) -> Self {
        let before = shared.active.fetch_add(1, Relaxed);
        Self { shared: shared.clone(), granted: before < shared.limit.load(Relaxed) }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.shared.active.fetch_sub(1, Relaxed);
    }
}

fn handle(mut request: Request, shared: &Shared, jobs: Sender<Job>, slot: Option<Slot>) -> std::io::Result<()> {
    let path = request.url().split('?').next().unwrap_or_default().trim_end_matches('/').to_string();
    let is_get = matches!(request.method(), Method::Get | Method::Head);
    if is_get && path == "/health" {
        return respond(request, 200, &json!({"status": "ok"}));
    }
    if let Err(e) = authorize(&request, shared.config.api_key.as_deref()) {
        return respond(request, e.status, &e.body());
    }
    let name = &shared.config.model_name;
    let model = || json!({"id": name, "object": "model", "created": 0, "owned_by": "ferrumlm"});
    let chat = match path.as_str() {
        "/v1/models" if is_get => return respond(request, 200, &json!({"object": "list", "data": [model()]})),
        p if is_get && p.strip_prefix("/v1/models/") == Some(name) => return respond(request, 200, &model()),
        "/v1/chat/completions" if *request.method() == Method::Post => true,
        "/v1/completions" if *request.method() == Method::Post => false,
        _ => {
            let e = match path.as_str() {
                "/health" | "/v1/models" | "/v1/chat/completions" | "/v1/completions" => {
                    ApiError::new(405, format!("{} is not allowed on {path}", request.method()))
                }
                _ => ApiError::new(404, format!("no such endpoint: {} {path}", request.method())),
            };
            return respond(request, e.status, &e.body());
        }
    };
    let parsed = if slot.as_ref().is_some_and(|s| s.granted) {
        read_body(&mut request).and_then(|b| if chat { api::parse_chat(&b) } else { api::parse_completion(&b) })
    } else {
        Err(ApiError::new(503, "the server is busy and its queue is full; try again later"))
    };
    let parsed = match parsed {
        Ok(p) => p,
        Err(e) => return respond(request, e.status, &e.body()),
    };

    let serial = shared.responses.fetch_add(1, Relaxed);
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let id = format!("{}-{:x}-{serial:x}", if chat { "chatcmpl" } else { "cmpl" }, now.as_nanos());
    let responder = Responder { chat, id, created: now.as_secs(), model: name.clone() };
    let (stream, include_usage) = (parsed.stream, parsed.include_usage);
    let (events, received) = channel();
    if jobs.send(Job { request: parsed, events }).is_err() {
        let e = ApiError::new(503, "the server is shutting down");
        return respond(request, e.status, &e.body());
    }
    drop(jobs);
    if stream {
        respond_stream(request, &responder, &received, include_usage)
    } else {
        respond_full(request, &responder, &received)
    }
}

/// Checks the bearer token.
fn authorize(request: &Request, key: Option<&str>) -> Result<(), ApiError> {
    let Some(key) = key else { return Ok(()) };
    let given = header(request, "Authorization").and_then(|v| v.strip_prefix("Bearer ")).unwrap_or_default();
    // Compare every byte, so that the time taken does not tell how many are right.
    let differing = given.bytes().zip(key.bytes()).fold(0, |acc, (a, b)| acc | (a ^ b));
    if given.len() == key.len() && differing == 0 {
        return Ok(());
    }
    Err(ApiError { code: Some("invalid_api_key"), ..ApiError::new(401, "missing or wrong API key") })
}

fn header<'a>(request: &'a Request, name: &'static str) -> Option<&'a str> {
    request.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str())
}

fn read_body(request: &mut Request) -> Result<Vec<u8>, ApiError> {
    // A web page can make a browser send a request here without asking, but not with this
    // content type, so requiring it keeps other sites from using the model.
    let content_type = header(request, "Content-Type").unwrap_or_default();
    if !content_type.split(';').next().unwrap_or_default().trim().eq_ignore_ascii_case("application/json") {
        return Err(ApiError::new(415, "the request needs the header Content-Type: application/json"));
    }
    let mut body = Vec::new();
    let read = request.as_reader().take(MAX_BODY as u64 + 1).read_to_end(&mut body);
    read.map_err(|e| ApiError::bad_request(format!("reading the request body: {e}")))?;
    if body.len() > MAX_BODY {
        return Err(ApiError::new(413, format!("the request body exceeds {MAX_BODY} bytes")));
    }
    Ok(body)
}

fn respond(request: Request, status: u16, body: &Value) -> std::io::Result<()> {
    let json = Header::from_bytes("Content-Type", "application/json").expect("a valid header");
    request.respond(Response::from_string(body.to_string()).with_status_code(status).with_header(json))
}

/// The error for a worker that ended without a last event.
fn worker_gone() -> ApiError {
    ApiError::new(500, "the generation ended unexpectedly")
}

fn respond_full(request: Request, responder: &Responder, events: &Receiver<Event>) -> std::io::Result<()> {
    let mut text = String::new();
    loop {
        match events.recv() {
            Ok(Event::Started) => {}
            Ok(Event::Text(t)) => text.push_str(&t),
            Ok(Event::Finished(finish, usage)) => {
                return respond(request, 200, &responder.full(&text, finish, usage));
            }
            Ok(Event::Failed(e)) => return respond(request, e.status, &e.body()),
            Err(_) => return respond(request, 500, &worker_gone().body()),
        }
    }
}

/// Writes server-sent events as they arrive. tiny_http's own chunked responses collect 8 KB
/// before sending, so this writes the response itself and flushes every event.
fn respond_stream(
    request: Request,
    responder: &Responder,
    events: &Receiver<Event>,
    include_usage: bool,
) -> std::io::Result<()> {
    // Until the generation has started, an error can still be an ordinary response.
    match events.recv() {
        Ok(Event::Started) => {}
        Ok(Event::Failed(e)) => return respond(request, e.status, &e.body()),
        _ => return respond(request, 500, &worker_gone().body()),
    }
    // HTTP/1.0 has no chunks; there, the end of the connection ends the response.
    let chunked = *request.http_version() >= tiny_http::HTTPVersion(1, 1);
    let mut out = request.into_writer();
    let framing = if chunked { "Transfer-Encoding: chunked" } else { "Connection: close" };
    write!(out, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{framing}\r\n\r\n")?;
    let mut send = |data: &str| -> std::io::Result<()> {
        let event = format!("data: {data}\n\n");
        if chunked {
            write!(out, "{:x}\r\n{event}\r\n", event.len())?;
        } else {
            out.write_all(event.as_bytes())?;
        }
        out.flush()
    };
    if let Some(v) = responder.opening() {
        send(&v.to_string())?;
    }
    loop {
        match events.recv() {
            Ok(Event::Started) => {}
            Ok(Event::Text(t)) => send(&responder.delta(&t).to_string())?,
            Ok(Event::Finished(finish, usage)) => {
                send(&responder.closing(finish).to_string())?;
                if include_usage {
                    send(&responder.usage(usage).to_string())?;
                }
                send("[DONE]")?;
                break;
            }
            Ok(Event::Failed(e)) => {
                send(&e.body().to_string())?;
                break;
            }
            Err(_) => {
                send(&worker_gone().body().to_string())?;
                break;
            }
        }
    }
    if chunked {
        out.write_all(b"0\r\n\r\n")?;
    }
    out.flush()
}
