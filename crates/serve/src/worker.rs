//! The generation side of the server: owns the engine and runs several requests at once.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::Sender;
use std::time::Instant;

use ferrum_infer::chat::ChatTemplate;
use ferrum_infer::speculative::{Follow, Speculator};
use ferrum_infer::{InferenceEngine, Sampler, Utf8Stream, KV_PAGE};
use ferrum_tensor::device::Device;

use crate::api::{ApiError, FinishReason, Input, Usage};
use crate::step_size::{StepSize, MAX_PAUSE};
use crate::suspend::SuspendClock;
use crate::{Job, SamplingDefaults};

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

/// Requests run at once on a GPU, if it has the memory and `--parallel` does not say
/// otherwise. The weight kernels read each weight once per 4 rows, so more requests mostly
/// divide the same throughput (`docs/13`).
const DEFAULT_PARALLEL: usize = 4;

/// Most prompt tokens of a step while nothing is generating, when nobody waits for the next one.
const PROMPT_TOKENS_PER_IDLE_STEP: usize = 512;

/// A request that holds one of the engine's sequences.
///
/// The engine has cached some prefix of `tokens`. What is left of them decides what happens
/// next: several are a prompt to process, one is a token to decode, and with none left the
/// logits of the last are there to sample from. An engine that had to be rebuilt has cached
/// nothing, so a generation goes on by processing all its tokens again.
struct Task {
    events: Sender<Event>,
    /// The prompt and the output so far.
    tokens: Vec<u32>,
    usage: Usage,
    /// Most tokens to generate.
    budget: usize,
    /// Whether a draft model may be used. Not if the client asked for a seed, since the output then
    /// depends on measured times and on when other requests run.
    speculate: bool,
    sampler: Sampler,
    utf8: Utf8Stream,
    stops: StopMatcher,
    /// Whether `Started` was sent.
    started: bool,
    since: Instant,
}

/// What a server runs: a model, and possibly a draft model that speeds it up.
pub struct Engines {
    /// The model that is served.
    pub target: InferenceEngine,
    /// Its draft model.
    pub draft: Option<Speculator>,
}

impl From<InferenceEngine> for Engines {
    fn from(target: InferenceEngine) -> Self {
        Self { target, draft: None }
    }
}

/// An engine, how to build it again, and the requests it works on.
///
/// The engine is rebuilt when its GPU memory may have been lost (the system was suspended)
/// and after a panic, which can leave it in any state.
pub struct Worker<'a> {
    build: Box<dyn FnMut() -> anyhow::Result<Engines> + 'a>,
    engine: Option<(InferenceEngine, SuspendClock)>,
    draft: Option<Speculator>,
    /// The generation that the draft follows on each sequence, as its number among those admitted.
    drafting: Vec<usize>,
    template: Option<ChatTemplate>,
    defaults: SamplingDefaults,
    waiting: VecDeque<Job>,
    /// The task on each of the engine's sequences.
    tasks: Vec<Option<Task>>,
    /// When each sequence was last given to a task, as a count of tasks (0: never).
    last_used: Vec<usize>,
    admitted: usize,
    /// Most tokens of a step while requests are generating, theirs and those of prompts.
    pub(crate) step_size: StepSize,
    /// Tokens in the KV-cache that the sequences share.
    kv_tokens: usize,
    /// How often a running request had to give up its cache.
    #[cfg(test)]
    pub preempted: usize,
    /// Tokens that the draft proposed, and steps in which it could have.
    #[cfg(test)]
    pub drafted: (usize, usize),
    /// Makes the next step panic.
    #[cfg(test)]
    pub panic_next: bool,
    /// Pretends that the engine is lost at the check after this many.
    #[cfg(test)]
    pub lose_after: Option<usize>,
}

impl<'a> Worker<'a> {
    /// Builds the engine. `template` is a name for [`ChatTemplate::select`]. `parallel` is the
    /// number of requests to run at once; `None` takes [`DEFAULT_PARALLEL`] on a GPU and 1 on
    /// the CPU, where running several gains nothing. `kv_tokens` is the size of the KV-cache
    /// they share; `None` takes a whole context for each, or as many as fit in the GPU's memory.
    pub fn new<E: Into<Engines>>(
        mut build: impl FnMut() -> anyhow::Result<E> + 'a,
        template: &str,
        defaults: SamplingDefaults,
        parallel: Option<usize>,
        kv_tokens: Option<usize>,
    ) -> anyhow::Result<Self> {
        let clock = SuspendClock::new();
        let mut build = move || Ok(build()?.into());
        let Engines { target: mut engine, draft } = build()?;
        let n = parallel.unwrap_or(if engine.device() == Device::Gpu { DEFAULT_PARALLEL } else { 1 });
        let context = engine.max_seq_len();
        let mut tokens = kv_tokens.unwrap_or(n * context);
        // The draft first, so that the target's cache gets what is left.
        let mut draft = draft.map(|d| d.with_sequences(n)).transpose()?;
        let engine = loop {
            match engine.with_kv_pool(n, tokens) {
                Ok(e) => break e,
                Err(e) if kv_tokens.is_none() && tokens > context => {
                    eprintln!("ferrum: no room for a KV-cache of {tokens} tokens ({e}); trying {}", tokens - context);
                    tokens -= context;
                    drop(draft.take());
                    let again = build()?;
                    engine = again.target;
                    draft = again.draft.map(|d| d.with_sequences(n)).transpose()?;
                }
                Err(e) => return Err(e.context(format!("making a KV-cache of {tokens} tokens for {n} requests"))),
            }
        };
        Ok(Self {
            build: Box::new(build),
            template: ChatTemplate::select(template, engine.tokenizer()).map_err(anyhow::Error::msg)?,
            engine: Some((engine, clock)),
            draft,
            drafting: vec![0; n],
            defaults,
            waiting: VecDeque::new(),
            tasks: (0..n).map(|_| None).collect(),
            last_used: vec![0; n],
            admitted: 0,
            step_size: StepSize::new(MAX_PAUSE),
            kv_tokens: tokens,
            #[cfg(test)]
            preempted: 0,
            #[cfg(test)]
            drafted: (0, 0),
            #[cfg(test)]
            panic_next: false,
            #[cfg(test)]
            lose_after: None,
        })
    }

    /// The chat template in use.
    pub fn template(&self) -> Option<ChatTemplate> {
        self.template
    }

    /// Number of requests that can run at once.
    pub fn parallel(&self) -> usize {
        self.tasks.len()
    }

    /// The engine, built first if there is none.
    pub fn engine(&mut self) -> anyhow::Result<&mut InferenceEngine> {
        if self.engine.is_none() {
            // Watch from before the upload, so that a suspend during it counts.
            let clock = SuspendClock::new();
            let n = self.tasks.len();
            self.draft = None;
            let Engines { target, draft } = (self.build)()?;
            self.draft = draft.map(|d| d.with_sequences(n)).transpose()?;
            self.drafting.fill(0);
            self.engine = Some((target.with_kv_pool(n, self.kv_tokens)?, clock));
        }
        Ok(&mut self.engine.as_mut().expect("just built").0)
    }

    /// [`Self::engine`], and the draft model's if there is one.
    pub fn engines(&mut self) -> anyhow::Result<(&InferenceEngine, Option<&InferenceEngine>)> {
        self.engine()?;
        let engine = &self.engine.as_ref().expect("just built").0;
        Ok((engine, self.draft.as_ref().map(Speculator::draft)))
    }

    /// Drops an engine whose weights and KV-cache may be gone.
    fn drop_if_lost(&mut self) {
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
            self.draft = None;
            self.tasks.iter_mut().flatten().for_each(Task::lost_cache);
        }
    }

    /// Takes a request, to run once a sequence is free.
    pub fn submit(&mut self, job: Job) {
        self.waiting.push_back(job);
    }

    /// Whether there is nothing to do.
    pub fn is_idle(&self) -> bool {
        self.waiting.is_empty() && self.tasks.iter().all(Option::is_none)
    }

    /// Moves every request on: starts those that fit, generates one token for each that is
    /// past its prompt, and processes some of the prompts of the others.
    pub fn step(&mut self) {
        // The engine panics on failures it cannot recover from. It is dropped then, so no
        // broken state is used again. Requests that still wait are not affected.
        let failure = match catch_unwind(AssertUnwindSafe(|| self.advance())) {
            Ok(Ok(())) => return,
            Ok(Err(e)) => load_error(e),
            Err(_) => ApiError::new(500, "generation failed; see the server's log"),
        };
        self.engine = None;
        self.draft = None;
        for task in self.tasks.iter_mut().filter_map(Option::take) {
            let _ = task.events.send(Event::Failed(failure.clone()));
        }
    }

    fn advance(&mut self) -> anyhow::Result<()> {
        #[cfg(test)]
        assert!(!std::mem::take(&mut self.panic_next), "injected test failure");
        // Before anything uses the last step's logits, which may be garbage as well.
        self.drop_if_lost();
        self.admit();
        if self.tasks.iter().all(Option::is_none) {
            return Ok(());
        }
        self.engine()?;
        let engine = &mut self.engine.as_mut().expect("just built").0;

        for (s, slot) in self.tasks.iter_mut().enumerate() {
            let Some(task) = slot else { continue };
            engine.select(s);
            if engine.pos() == task.tokens.len() && !task.sample(engine) {
                *slot = None;
            }
        }

        // Those with room for their tokens go on, the oldest first. After one that must wait,
        // the younger ones wait as well, so that they do not take what it waits for.
        let mut order: Vec<usize> = (0..self.tasks.len()).filter(|&s| self.tasks[s].is_some()).collect();
        order.sort_by_key(|&s| self.last_used[s]);
        let ready = |i: usize| {
            // First, as it can need less room then, and the sequence it takes from may go.
            let shared = self.share(order[i]);
            let len = self.tasks[order[i]].as_ref().expect("has a task").tokens.len();
            let ready = self.make_room(order[i], len, &order[i + 1..]);
            if shared && !ready {
                self.keep_whole_pages(order[i]);
            }
            ready
        };
        let ready = (0..order.len()).map(ready).take_while(|&r| r).count();
        order.truncate(ready);

        // With one or two requests, a draft model can help. More already share the cost of
        // reading the weights, and checking proposals for each would take that away again.
        if self.draft.is_some() && self.tasks.iter().flatten().count() == order.len() {
            let done = match order[..] {
                [s] => self.speculate(s),
                [a, b] => self.speculate_for_two([a, b]),
                _ => false,
            };
            if done {
                return Ok(());
            }
        }
        let engine = &mut self.engine.as_mut().expect("just built").0;

        // The sequences with one token left take it in one pass.
        let mut batch = Vec::new();
        for &s in &order {
            let task = self.tasks[s].as_ref().expect("has a task");
            engine.select(s);
            if engine.pos() + 1 == task.tokens.len() {
                batch.push((s, task.tokens[engine.pos()]));
            }
        }
        // Prompts, the oldest first, so that each is finished as soon as possible. The first one
        // shares the pass of the batch.
        let mut room = if batch.is_empty() {
            PROMPT_TOKENS_PER_IDLE_STEP
        } else {
            self.step_size.tokens().saturating_sub(batch.len()).max(1)
        };
        for s in order {
            if room == 0 {
                break;
            }
            if batch.iter().any(|b| b.0 == s) {
                continue;
            }
            // An older prompt may just have got ahead of this one. Two requests with the same
            // beginning that arrive together run it once this way.
            let shared = self.share(s);
            let task = self.tasks[s].as_ref().expect("has a task");
            let engine = &mut self.engine.as_mut().expect("just built").0;
            engine.select(s);
            // The pages it had are enough to go on from there.
            assert!(!shared || engine.reserve(task.tokens.len()), "no room after sharing");
            let left = &task.tokens[engine.pos()..];
            let n = left.len().min(room);
            if n > 0 {
                let steps = std::mem::take(&mut batch);
                let start = Instant::now();
                engine.decode_batch_with(&steps, Some((s, &left[..n])));
                if !steps.is_empty() && steps.len() + n == self.step_size.tokens() {
                    self.step_size.record(start.elapsed());
                }
                room -= n;
            }
        }
        if !batch.is_empty() {
            self.engine.as_mut().expect("just built").0.decode_batch(&batch);
        }
        Ok(())
    }

    /// Generates one or more tokens for the task on `s`, the only one, with the draft model.
    /// Returns `false`, and does nothing, if the task is not past its prompt or does not want this.
    fn speculate(&mut self, s: usize) -> bool {
        let task = self.tasks[s].as_ref().expect("has a task");
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        engine.select(s);
        let known = task.tokens.len();
        if !task.speculate || engine.pos() + 1 != known {
            return false;
        }
        let most = self.draft.as_ref().expect("there is a draft").most();
        let end = known + task.budget - task.usage.completion;
        // Nobody else runs, so this can only cost idle conversations their caches.
        assert!(self.make_room(s, (known + most).min(end - 1), &[]), "the cache holds a whole context");

        let task = self.tasks[s].as_mut().expect("has a task");
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        let draft = self.draft.as_mut().expect("there is a draft");
        if std::mem::replace(&mut self.drafting[s], self.last_used[s]) != self.last_used[s] {
            draft.start(s, &task.tokens);
        }
        draft.go_on(s);
        #[cfg(test)]
        let before = draft.stats().drafted;
        draft.round(engine, &mut task.sampler, &mut task.tokens, end);
        #[cfg(test)]
        {
            self.drafted = (self.drafted.0 + draft.stats().drafted - before, self.drafted.1 + 1);
        }
        let new = task.tokens.split_off(known);
        // The system may have been suspended during the round, and the tokens be garbage.
        self.drop_if_lost();
        let Some((engine, _)) = &self.engine else { return true };
        let task = self.tasks[s].as_mut().expect("has a task");
        // A prompt that was cached up to its last token comes here directly.
        if !task.report_start() || !new.into_iter().all(|t| task.accept(t, engine)) {
            self.tasks[s] = None;
        }
        true
    }

    /// [`Self::speculate`] for two tasks, the only ones. Both must be past their prompts.
    fn speculate_for_two(&mut self, pair: [usize; 2]) -> bool {
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        let (mut known, mut end) = ([0; 2], [0; 2]);
        for (i, &s) in pair.iter().enumerate() {
            let task = self.tasks[s].as_ref().expect("has a task");
            engine.select(s);
            known[i] = task.tokens.len();
            end[i] = known[i] + task.budget - task.usage.completion;
            if !task.speculate || engine.pos() + 1 != known[i] {
                return false;
            }
        }
        // Neither must give up its cache for a guess.
        if !(0..2).all(|i| self.make_room(pair[i], (known[i] + 1).min(end[i] - 1), &[])) {
            return false;
        }

        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        let draft = self.draft.as_mut().expect("there is a draft");
        for s in pair {
            if std::mem::replace(&mut self.drafting[s], self.last_used[s]) != self.last_used[s] {
                draft.start(s, &self.tasks[s].as_ref().expect("has a task").tokens);
            }
        }
        // In their places, so that they hear of it if this panics.
        let mut tasks =
            self.tasks.get_disjoint_mut(pair).expect("two sequences").map(|t| t.as_mut().expect("has a task"));
        let mut follow = tasks.iter_mut().zip(pair).zip(end).map(|((task, sequence), end)| {
            let Task { sampler, tokens, .. } = &mut **task;
            Follow { sequence, sampler, tokens, end }
        });
        let both = [(); 2].map(|()| follow.next().expect("two tasks"));
        let _drafted = draft.round_two(engine, both);
        #[cfg(test)]
        {
            self.drafted = (self.drafted.0 + _drafted, self.drafted.1 + 1);
        }
        let new = [0, 1].map(|i| tasks[i].tokens.split_off(known[i]));
        // The system may have been suspended during the round, and the tokens be garbage.
        self.drop_if_lost();
        let Some((engine, _)) = &self.engine else { return true };
        for (s, new) in pair.into_iter().zip(new) {
            let task = self.tasks[s].as_mut().expect("has a task");
            if !task.report_start() || !new.into_iter().all(|t| task.accept(t, engine)) {
                self.tasks[s] = None;
            }
        }
        true
    }

    /// If another sequence has cached more of the beginning of the tokens of the task on `s` than
    /// `s` has, takes it from there. Returns whether it did.
    fn share(&mut self, s: usize) -> bool {
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        let task = self.tasks[s].as_mut().expect("has a task");
        engine.select(s);
        let cached = engine.pos();
        // The last token always runs: its logits are needed.
        let most = task.tokens.len() - 1;
        if cached >= most {
            return false;
        }
        let mut best = (cached, s);
        for other in (0..engine.sequences()).filter(|&o| o != s) {
            engine.select(other);
            let shared = shared_prefix(engine.history(), &task.tokens).min(most);
            if shared > best.0 {
                best = (shared, other);
            }
        }
        engine.select(s);
        let (shared, from) = best;
        if from == s {
            return false;
        }
        engine.share_prefix(from, shared);
        if !task.started {
            task.usage.cached += shared - cached;
        }
        true
    }

    /// Drops the tokens in the last page of sequence `s` if they do not fill it. A task that
    /// shared a prefix and then has to wait must not keep such a page in common with an older
    /// one: that one would need another page for a copy, after it made sure of its room.
    fn keep_whole_pages(&mut self, s: usize) {
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        let task = self.tasks[s].as_mut().expect("has a task");
        engine.select(s);
        let dropped = engine.pos() % KV_PAGE;
        engine.rewind(engine.pos() - dropped);
        if !task.started {
            task.usage.cached = task.usage.cached.saturating_sub(dropped);
        }
    }

    /// Takes the KV-cache pages for `len` tokens of the task on sequence `s`. If there are too few,
    /// first the conversations of free sequences lose theirs, the one not used for the longest
    /// time first, and then the `younger` tasks, the youngest first. Such a task processes its
    /// tokens again once there is room. Returns `false`, and takes nothing from anyone, if
    /// that is still not enough.
    ///
    /// The cache holds at least one whole context, so there is always room for the oldest
    /// task, and every task gets to be the oldest.
    fn make_room(&mut self, s: usize, len: usize, younger: &[usize]) -> bool {
        let engine = &mut self.engine.as_mut().expect("there is an engine").0;
        engine.select(s);
        if engine.reserve(len) {
            return true;
        }
        let mut idle: Vec<usize> = (0..self.tasks.len()).filter(|&s| self.tasks[s].is_none()).collect();
        idle.sort_by_key(|&s| self.last_used[s]);
        let victims = idle.into_iter().chain(younger.iter().rev().copied()).filter(|&v| engine.kv_held(v) > 0);
        let victims: Vec<usize> = victims.collect();
        if !engine.could_reserve(len, &victims) {
            return false;
        }
        for v in victims {
            #[cfg(test)]
            {
                self.preempted += usize::from(self.tasks[v].is_some());
            }
            if let Some(task) = &mut self.tasks[v] {
                task.lost_cache();
            }
            engine.select(v);
            engine.rewind(0);
            engine.select(s);
            if engine.reserve(len) {
                return true;
            }
        }
        unreachable!("the victims' pages are enough")
    }

    /// Starts waiting requests on free sequences, in order.
    fn admit(&mut self) {
        while !self.waiting.is_empty() && self.tasks.iter().any(Option::is_none) {
            let job = self.waiting.pop_front().expect("not empty");
            if let Err(e) = self.start(&job) {
                let _ = job.events.send(Event::Failed(e));
            }
        }
    }

    /// Gives `job` a free sequence, keeping what it has cached of the job's prompt.
    fn start(&mut self, job: &Job) -> Result<(), ApiError> {
        let (req, d) = (&job.request, self.defaults);
        let tokens = self.prompt(&req.input)?;
        let sequence = self.choose_sequence(&tokens)?;
        let engine = self.engine().map_err(load_error)?;
        engine.select(sequence);
        // The last token always runs: its logits are needed.
        let cached = shared_prefix(engine.history(), &tokens).min(tokens.len() - 1);
        engine.rewind(cached);
        let room = engine.max_seq_len() - tokens.len();
        self.admitted += 1;
        self.last_used[sequence] = self.admitted;
        let temperature = req.temperature.unwrap_or(d.temperature);
        self.tasks[sequence] = Some(Task {
            speculate: req.seed.is_none() || temperature <= 0.0,
            events: job.events.clone(),
            usage: Usage { prompt: tokens.len(), cached, completion: 0 },
            tokens,
            budget: req.max_tokens.map_or(room, |m| m.min(room)),
            sampler: Sampler::new(
                temperature,
                req.top_k.unwrap_or(d.top_k),
                req.top_p.unwrap_or(d.top_p),
                req.seed.unwrap_or_else(rand::random),
            ),
            utf8: Utf8Stream::with_capacity(64),
            stops: StopMatcher::new(&req.stop),
            started: false,
            since: Instant::now(),
        });
        Ok(())
    }

    /// The free sequence whose cache shares the most with `tokens`, if that is at least half of
    /// what it holds: the conversation that this one continues. Otherwise the one not used for
    /// the longest time, so that a few tokens in common (every chat starts with the same ones)
    /// do not cost another conversation its cache. What they have in common is shared later
    /// ([`Self::share`]).
    fn choose_sequence(&mut self, tokens: &[u32]) -> Result<usize, ApiError> {
        self.engine().map_err(load_error)?;
        let engine = &mut self.engine.as_mut().expect("just built").0;
        let free: Vec<usize> = (0..self.tasks.len()).filter(|&s| self.tasks[s].is_none()).collect();
        let mut best = None;
        for &s in &free {
            engine.select(s);
            let (shared, held) = (shared_prefix(engine.history(), tokens), engine.pos());
            if shared > 0 && 2 * shared >= held && best.is_none_or(|(most, _)| shared > most) {
                best = Some((shared, s));
            }
        }
        let oldest = free.into_iter().min_by_key(|&s| self.last_used[s]).expect("a sequence is free");
        Ok(best.map_or(oldest, |(_, s)| s))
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
}

impl Task {
    /// Notes that its sequence has nothing cached any more.
    fn lost_cache(&mut self) {
        if !self.started {
            self.usage.cached = 0;
        }
    }

    /// Reports that the prompt has been processed, the first time. Returns whether the client is
    /// still there.
    fn report_start(&mut self) -> bool {
        // Sending fails when the client has disconnected; nobody needs the rest then.
        std::mem::replace(&mut self.started, true) || self.events.send(Event::Started).is_ok()
    }

    /// Samples a token from the selected sequence's logits and reports the text. Returns
    /// whether the generation goes on.
    fn sample(&mut self, engine: &InferenceEngine) -> bool {
        if !self.report_start() {
            return false;
        }
        let next = self.sampler.sample(engine.logits());
        self.accept(next, engine)
    }

    /// Adds a generated token and reports its text. Returns whether the generation goes on.
    fn accept(&mut self, next: u32, engine: &InferenceEngine) -> bool {
        if engine.tokenizer().stop_ids().contains(&next) {
            self.finish(FinishReason::Stop);
            return false;
        }
        self.usage.completion += 1;
        self.tokens.push(next);
        let mut text = String::new();
        self.utf8.push(engine.tokenizer().token_bytes(next), &mut |s| text.push_str(s));
        let (out, stopped) = self.stops.push(&text);
        if !out.is_empty() && self.events.send(Event::Text(out)).is_err() {
            return false;
        }
        if stopped {
            self.finish(FinishReason::Stop);
        } else if self.usage.completion == self.budget {
            self.finish(FinishReason::Length);
        } else {
            return true;
        }
        false
    }

    /// Reports what was held back (an unfinished character, and the start of a stop sequence)
    /// and the end.
    fn finish(&mut self, reason: FinishReason) {
        let mut text = String::new();
        self.utf8.finish(&mut |s| text.push_str(s));
        let (mut out, stopped) = self.stops.push(&text);
        if !stopped {
            out.push_str(&self.stops.finish());
        }
        if !out.is_empty() && self.events.send(Event::Text(out)).is_err() {
            return;
        }
        let u = self.usage;
        if self.events.send(Event::Finished(reason, u)).is_ok() {
            let secs = self.since.elapsed().as_secs_f64();
            eprintln!("{} prompt tokens ({} cached), {} generated in {secs:.1}s", u.prompt, u.cached, u.completion);
        }
    }
}

/// Number of tokens that `a` and `b` begin with in common.
fn shared_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

fn load_error(e: anyhow::Error) -> ApiError {
    eprintln!("ferrum: loading the model failed: {e:#}");
    ApiError::new(500, "the model could not be loaded; see the server's log")
}

/// Finds stop sequences in streamed text, which can split them anywhere, without ever
/// emitting part of one.
struct StopMatcher {
    stops: Vec<String>,
    /// Text not emitted yet because a stop sequence may have started in it.
    held: String,
    done: bool,
}

impl StopMatcher {
    fn new(stops: &[String]) -> Self {
        Self { stops: stops.to_vec(), held: String::new(), done: false }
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
