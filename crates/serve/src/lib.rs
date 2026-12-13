//! An HTTP server with OpenAI-compatible endpoints over one [`InferenceEngine`].
//!
//! | Endpoint | |
//! | --- | --- |
//! | `POST /v1/chat/completions` | Answer a conversation (needs a chat template) |
//! | `POST /v1/completions` | Continue a text |
//! | `GET /v1/models`, `GET /v1/models/{id}` | The one model served |
//! | `GET /health` | `{"status": "ok"}`; needs no key |
//!
//! The engine holds one sequence, so requests run one after another, on the thread that calls
//! [`Server::run`]. Each connection has its own thread, which parses the request, queues it
//! and writes the response; events reach it over a channel. A request beyond the queue's
//! limit gets a 503 at once. If a streaming client disconnects, its generation stops.

pub mod api;
mod http;
mod suspend;
mod worker;

use std::net::SocketAddr;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::time::Instant;

use anyhow::Context;
use ferrum_infer::InferenceEngine;

use api::GenRequest;
use worker::{Event, Worker};

/// Sampling settings for requests that do not give their own.
#[derive(Debug, Clone, Copy)]
pub struct SamplingDefaults {
    /// Temperature (0 = greedy).
    pub temperature: f32,
    /// Top-k cutoff (0 = disabled).
    pub top_k: usize,
    /// Nucleus cutoff (1.0 = disabled).
    pub top_p: f32,
}

/// Server settings.
#[derive(Debug, Clone)]
pub struct ServeConfig {
    /// Name the model is listed and answers under.
    pub model_name: String,
    /// If set, requests need `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Requests that may wait while one runs.
    pub max_queue: usize,
    /// Chat template: `auto`, `none` or a template's name.
    pub chat_template: String,
    /// Sampling settings for requests that do not give their own.
    pub defaults: SamplingDefaults,
}

/// A request on its way to the engine.
struct Job {
    request: GenRequest,
    events: Sender<Event>,
}

/// What the connection threads share.
struct Shared {
    config: ServeConfig,
    /// Requests queued, running, or still being read or written.
    active: AtomicUsize,
    /// Responses so far, for their ids.
    responses: AtomicUsize,
}

/// A bound server.
pub struct Server {
    http: Arc<tiny_http::Server>,
    shared: Arc<Shared>,
}

/// Stops a running [`Server`] from another thread.
pub struct Stopper(Arc<tiny_http::Server>);

impl Stopper {
    /// Accepts no more requests. [`Server::run`] returns after those already accepted.
    pub fn stop(&self) {
        self.0.unblock();
    }
}

impl Server {
    /// Binds `addr` (`host:port`; port 0 picks a free one).
    pub fn bind(addr: &str, config: ServeConfig) -> anyhow::Result<Self> {
        let http = tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("{e}"));
        let http = Arc::new(http.with_context(|| format!("listening on {addr}"))?);
        let shared = Shared { config, active: AtomicUsize::new(0), responses: AtomicUsize::new(0) };
        Ok(Self { http, shared: Arc::new(shared) })
    }

    /// The address it listens on.
    pub fn addr(&self) -> SocketAddr {
        self.http.server_addr().to_ip().expect("bound to an IP address")
    }

    /// A handle that stops it.
    pub fn stopper(&self) -> Stopper {
        Stopper(self.http.clone())
    }

    /// Builds the engine with `build`, calls `ready` with it, and serves until stopped.
    ///
    /// `build` is called again when the engine has to be replaced: after a system suspend
    /// (which can wipe GPU memory) or an unrecoverable failure.
    pub fn run(
        self,
        build: impl FnMut() -> anyhow::Result<InferenceEngine>,
        ready: impl FnOnce(&InferenceEngine),
    ) -> anyhow::Result<()> {
        let config = &self.shared.config;
        let mut worker = Worker::new(build, &config.chat_template, config.defaults)?;
        if worker.template().is_none() {
            eprintln!("ferrum: no chat template, so only /v1/completions is available");
        }
        ready(worker.engine()?);

        let (jobs, queue) = channel::<Job>();
        let (http, shared) = (self.http, self.shared);
        std::thread::spawn(move || http::accept(&http, &shared, jobs));
        // Ends when the accepting thread and every connection thread have dropped `jobs`.
        for job in queue {
            let start = Instant::now();
            if let Some(u) = worker.run(&job.request, &job.events) {
                eprintln!(
                    "{} prompt tokens ({} cached), {} generated in {:.1}s",
                    u.prompt,
                    u.cached,
                    u.completion,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
