//! The generation side of the server: owns the engine and runs one request at a time.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::Sender;

use ferrum_infer::chat::ChatTemplate;
use ferrum_infer::{InferenceEngine, Sampler, Utf8Stream};
use ferrum_tensor::device::Device;

use crate::api::{ApiError, FinishReason, GenRequest, Input, Usage};
use crate::suspend::SuspendClock;
use crate::SamplingDefaults;

/// What a generation reports, in order: `Started`, any number of `Text`, then `Finished`.
/// `Failed` can take the place of any of them and is the last.
#[derive(Debug)]
pub enum Event {
    /// The request is valid and its prompt has been processed.
    Started,
    /// More output.
    Text(String),
    /// The output is complete.
    Finished(FinishReason, Usage),
    /// The generation failed.
    Failed(ApiError),
}

/// The receiver of the events is gone: the client disconnected.
struct Disconnected;

/// An engine, and how to build it again.
///
/// The engine is rebuilt when its GPU memory may have been lost (the system was suspended)
/// and after a panic, which can leave it in any state.
pub struct Worker<'a> {
    build: Box<dyn FnMut() -> anyhow::Result<InferenceEngine> + 'a>,
    engine: Option<(InferenceEngine, SuspendClock)>,
    template: Option<ChatTemplate>,
    defaults: SamplingDefaults,
    /// Makes the next generation panic.
    #[cfg(test)]
    pub panic_next: bool,
    /// Pretends that the engine is lost at the check after this many.
    #[cfg(test)]
    pub lose_after: Option<usize>,
}

impl<'a> Worker<'a> {
    /// Builds the engine. `template` is a name for [`ChatTemplate::select`].
    pub fn new(
        build: impl FnMut() -> anyhow::Result<InferenceEngine> + 'a,
        template: &str,
        defaults: SamplingDefaults,
    ) -> anyhow::Result<Self> {
        let mut w = Self {
            build: Box::new(build),
            engine: None,
            template: None,
            defaults,
            #[cfg(test)]
            panic_next: false,
            #[cfg(test)]
            lose_after: None,
        };
        let tok = w.engine()?.tokenizer();
        w.template = ChatTemplate::select(template, tok).map_err(anyhow::Error::msg)?;
        Ok(w)
    }

    /// The chat template in use.
    pub fn template(&self) -> Option<ChatTemplate> {
        self.template
    }

    /// The engine, built first if there is none.
    pub fn engine(&mut self) -> anyhow::Result<&mut InferenceEngine> {
        if self.engine.is_none() {
            // Watch from before the upload, so that a suspend during it counts.
            let clock = SuspendClock::new();
            self.engine = Some(((self.build)()?, clock));
        }
        Ok(&mut self.engine.as_mut().expect("just built").0)
    }

    /// Drops an engine whose weights and KV-cache may be gone. Returns whether it did.
    fn drop_if_lost(&mut self) -> bool {
        let lost = self.engine.as_ref().is_some_and(|(e, clock)| e.device() == Device::Gpu && clock.suspended());
        #[cfg(test)]
        let lost = match &mut self.lose_after {
            Some(0) => self.lose_after.take().is_some(),
            Some(n) => {
                *n -= 1;
                lost
            }
            None => lost,
        };
        if lost {
            eprintln!("ferrum: the system was suspended, which can wipe GPU memory; loading the model again");
            self.engine = None;
        }
        lost
    }

    /// Runs `req`, reporting to `events`. Stops early if the client disconnects. Returns the
    /// token counts if the generation completed.
    pub fn run(&mut self, req: &GenRequest, events: &Sender<Event>) -> Option<Usage> {
        // The engine panics on failures it cannot recover from. The engine is dropped then,
        // so no broken state is used again.
        match catch_unwind(AssertUnwindSafe(|| self.generate(req, events))) {
            Ok(Ok(Ok(usage))) => Some(usage),
            Ok(Ok(Err(Disconnected))) => None,
            Ok(Err(e)) => {
                let _ = events.send(Event::Failed(e));
                None
            }
            Err(_) => {
                self.engine = None;
                let _ = events.send(Event::Failed(ApiError::new(500, "generation failed; see the server's log")));
                None
            }
        }
    }

    /// The prompt's tokens, checked against the model's vocabulary and context.
    fn prompt(&mut self, input: &Input) -> Result<Vec<u32>, ApiError> {
        let template = self.template;
        let engine = self.engine().map_err(load_error)?;
        let tok = engine.tokenizer();
        let ids = match input {
            Input::Chat(messages) => template
                .ok_or_else(|| ApiError::bad_request("this model has no chat template; use /v1/completions"))?
                .encode(messages, tok),
            Input::Text(t) => tok.encode(t, true, false),
            Input::Tokens(ids) => ids.clone(),
        };
        let vocab = engine.config().vocab_size;
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= vocab) {
            return Err(ApiError::bad_request(format!("token id {bad} is outside the vocabulary of {vocab}")));
        }
        if ids.is_empty() {
            return Err(ApiError::bad_request("the prompt is empty"));
        }
        let context = engine.max_seq_len();
        if ids.len() >= context {
            let message = format!(
                "the prompt has {} tokens, which leaves no room for output in the context of {context}",
                ids.len()
            );
            return Err(ApiError { code: Some("context_length_exceeded"), ..ApiError::bad_request(message) });
        }
        Ok(ids)
    }

    fn generate(&mut self, req: &GenRequest, events: &Sender<Event>) -> Result<Result<Usage, Disconnected>, ApiError> {
        #[cfg(test)]
        assert!(!std::mem::take(&mut self.panic_next), "injected test failure");
        self.drop_if_lost();
        let mut tokens = self.prompt(&req.input)?;
        let d = self.defaults;
        let mut sampler = Sampler::new(
            req.temperature.unwrap_or(d.temperature),
            req.top_k.unwrap_or(d.top_k),
            req.top_p.unwrap_or(d.top_p),
            req.seed.unwrap_or_else(rand::random),
        );
        let engine = self.engine().map_err(load_error)?;
        let room = engine.max_seq_len() - tokens.len();
        let budget = req.max_tokens.map_or(room, |m| m.min(room));
        let mut usage = Usage { prompt: tokens.len(), cached: engine.prefill_reusing(&tokens), completion: 0 };
        if events.send(Event::Started).is_err() {
            return Ok(Err(Disconnected));
        }

        let mut utf8 = Utf8Stream::with_capacity(64);
        let mut stops = StopMatcher::new(&req.stop);
        let mut text = String::new();
        let finish = loop {
            if self.drop_if_lost() {
                // The last logits may be garbage too, so compute them again.
                self.engine().map_err(load_error)?.prefill_into(&tokens);
            }
            let engine = self.engine().map_err(load_error)?;
            let next = sampler.sample(engine.logits());
            if engine.tokenizer().stop_ids().contains(&next) {
                break FinishReason::Stop;
            }
            usage.completion += 1;
            tokens.push(next);
            text.clear();
            utf8.push(engine.tokenizer().token_bytes(next), &mut |s| text.push_str(s));
            let (out, stopped) = stops.push(&text);
            if !out.is_empty() && events.send(Event::Text(out)).is_err() {
                return Ok(Err(Disconnected));
            }
            if stopped {
                break FinishReason::Stop;
            }
            if usage.completion == budget {
                break FinishReason::Length;
            }
            let pos = engine.pos();
            engine.decode_step_into(next, pos);
        };
        // What was held back: an unfinished character, and the start of a stop sequence.
        text.clear();
        utf8.finish(&mut |s| text.push_str(s));
        let (mut out, stopped) = stops.push(&text);
        if !stopped {
            out.push_str(&stops.finish());
        }
        if !out.is_empty() && events.send(Event::Text(out)).is_err() {
            return Ok(Err(Disconnected));
        }
        match events.send(Event::Finished(finish, usage)) {
            Ok(()) => Ok(Ok(usage)),
            Err(_) => Ok(Err(Disconnected)),
        }
    }
}

fn load_error(e: anyhow::Error) -> ApiError {
    eprintln!("ferrum: loading the model failed: {e:#}");
    ApiError::new(500, "the model could not be loaded; see the server's log")
}

/// Finds stop sequences in streamed text, which can split them anywhere, without ever
/// emitting part of one.
struct StopMatcher<'a> {
    stops: &'a [String],
    /// Text not emitted yet because a stop sequence may have started in it.
    held: String,
    done: bool,
}

impl<'a> StopMatcher<'a> {
    fn new(stops: &'a [String]) -> Self {
        Self { stops, held: String::new(), done: false }
    }

    /// Adds `text`. Returns the text that can be emitted, and whether a stop sequence ended it.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.done {
            return (String::new(), true);
        }
        self.held.push_str(text);
        if let Some(at) = self.stops.iter().filter_map(|s| self.held.find(s.as_str())).min() {
            self.held.truncate(at);
            self.done = true;
            return (std::mem::take(&mut self.held), true);
        }
        // Keep the longest suffix that begins some stop sequence.
        let keep = self.held.char_indices().map(|(i, _)| i);
        let keep = keep.into_iter().find(|&i| self.stops.iter().any(|s| s.starts_with(&self.held[i..])));
        let rest = self.held.split_off(keep.unwrap_or(self.held.len()));
        (std::mem::replace(&mut self.held, rest), false)
    }

    /// The text still held back, once no more will come.
    fn finish(&mut self) -> String {
        std::mem::take(&mut self.held)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_sequences_are_found_across_pieces_and_never_leak() {
        let run = |stops: &[&str], pieces: &[&str]| {
            let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
            let mut m = StopMatcher::new(&stops);
            let mut out = Vec::new();
            for p in pieces {
                let (text, stopped) = m.push(p);
                out.push(text);
                if stopped {
                    return (out, true);
                }
            }
            out.push(m.finish());
            (out, false)
        };
        let s = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(run(&[], &["a", "b"]), (s(&["a", "b", ""]), false));
        assert_eq!(run(&["END"], &["xE", "N", "Dy"]), (s(&["x", "", ""]), true));
        // A false start is released as soon as it cannot match any more.
        assert_eq!(run(&["END"], &["xE", "N", "d"]), (s(&["x", "", "ENd", ""]), false));
        assert_eq!(run(&["END"], &["xEN"]), (s(&["x", "EN"]), false));
        // The earliest match wins, and overlapping starts are kept ("aab" in "aaab").
        assert_eq!(run(&["b", "ab"], &["xab"]), (s(&["x"]), true));
        assert_eq!(run(&["aab"], &["a", "a", "a", "b"]), (s(&["", "", "a", ""]), true));
        // Cuts fall between characters.
        assert_eq!(run(&["é!"], &["né", "e"]), (s(&["n", "ée", ""]), false));
    }
}
