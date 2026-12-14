//! Speculative decoding: a small draft model proposes several tokens, and the target model
//! checks them all in one forward pass.
//!
//! A pass over `k + 1` tokens costs the target much less than `k + 1` passes over one, since
//! it reads its weights once. How many proposals it accepts decides the gain. The output is
//! the target's own: `verify` accepts and replaces proposals so that every token has exactly
//! the distribution that sampling from the target alone would give it (Leviathan et al.,
//! 2023). With greedy sampling that means the same text, up to rounding: a pass over
//! several tokens can break a near-tie between two logits differently from a single one.

use std::time::Instant;

use anyhow::ensure;

use crate::draft_length::{DraftLength, MAX_ADAPTIVE};
use crate::{truncate_prompt, GenerationStats, InferenceEngine, Sampler, Utf8Stream};

/// `(token, probability)` pairs with distinct tokens; every other token has probability 0.
type Distribution = Vec<(u32, f32)>;

/// Most tokens for which the draft's proposals are compared with the text at once: what the GPU
/// takes in one tile.
const LOOK_BACK: usize = 64;

/// Most tokens the draft catches up with between two passes of the target, so that a long prompt
/// does not hold up the output. The target decodes alone meanwhile.
const CATCH_UP: usize = 256;

/// The draft catches up with more than [`LOOK_BACK`] tokens only after the generation has got one
/// token for this many of them. A short answer to a long prompt would end before the draft has
/// made up for processing the prompt.
const CATCH_UP_PER_TOKEN: usize = 8;

/// Largest number of draft tokens per round.
pub const MAX_DRAFT_TOKENS: usize = 16;

/// What speculation achieved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Forward passes of the target model after the prompt.
    pub rounds: usize,
    /// Those that checked no proposals, as plain decoding was faster.
    pub plain_rounds: usize,
    /// Tokens proposed by the draft model.
    pub drafted: usize,
    /// Proposals the target model accepted.
    pub accepted: usize,
}

impl SpeculativeStats {
    /// Share of the proposals that were accepted.
    pub fn acceptance(&self) -> f64 {
        self.accepted as f64 / self.drafted.max(1) as f64
    }
}

/// A draft model that proposes tokens for a target, which stays with the caller.
///
/// A generation is a list of tokens of which the target has cached all but the last.
/// [`Self::round`] adds to it. Rounds and plain decode steps can be mixed freely, as the draft
/// catches up with what it has not seen.
pub struct Speculator {
    draft: InferenceEngine,
    /// Proposals per round, or `None` to choose while generating.
    k: Option<usize>,
    length: DraftLength,
    /// Index and probability of the tokens from rounds without proposals, since the draft last ran.
    plain: Vec<(usize, f32)>,
    /// The target's logits `[k + 1, V]`, or the draft's when it looks back.
    logits: Vec<f32>,
    /// The draft's distribution at each proposal.
    q: Vec<Distribution>,
    p: Distribution,
    /// Dense scratch `[V]`, all zero between uses.
    dense: Vec<f32>,
    stats: SpeculativeStats,
    /// Tokens at the start of the generation.
    started_at: usize,
    /// When each of the draft's sequences was last followed, as a count of generations.
    last_used: Vec<usize>,
    generations: usize,
}

impl Speculator {
    /// Makes `draft` propose `k` tokens per round for `target`, which must have the same
    /// vocabulary. `None` chooses the number as [`SpeculativeDecoder::new`] describes.
    pub fn new(draft: InferenceEngine, target: &InferenceEngine, k: Option<usize>) -> anyhow::Result<Self> {
        let most = k.unwrap_or(MAX_ADAPTIVE);
        ensure!((1..=MAX_DRAFT_TOKENS).contains(&most), "draft tokens must be 1 to {MAX_DRAFT_TOKENS}, not {most}");
        let (t, d) = (target.tokenizer(), draft.tokenizer());
        let vocab = target.config().vocab_size;
        ensure!(
            draft.config().vocab_size == vocab
                && t.vocab_size() == d.vocab_size()
                && t.bos_id() == d.bos_id()
                && (0..t.vocab_size() as u32)
                    .all(|id| t.token_bytes(id) == d.token_bytes(id) && t.is_special_id(id) == d.is_special_id(id)),
            "the draft model's vocabulary differs from the target's"
        );
        Ok(Self {
            logits: vec![0.0; if k.is_none() { LOOK_BACK } else { most + 1 } * vocab],
            q: vec![Vec::new(); most],
            p: Vec::new(),
            dense: vec![0.0; vocab],
            stats: SpeculativeStats::default(),
            started_at: 0,
            last_used: vec![0; draft.sequences()],
            generations: 0,
            draft,
            k,
            length: DraftLength::new(),
            plain: Vec::new(),
        })
    }

    /// Gives the draft `n` sequences, which share a KV-cache of one context on a GPU. A
    /// generation takes what it needs from those followed the longest time ago.
    pub fn with_sequences(mut self, n: usize) -> anyhow::Result<Self> {
        let context = self.draft.max_seq_len();
        self.draft = self.draft.with_kv_pool(n, context)?;
        self.last_used = vec![0; n];
        Ok(self)
    }

    /// The draft model's engine.
    pub fn draft(&self) -> &InferenceEngine {
        &self.draft
    }

    /// Most tokens that a round proposes.
    pub fn most(&self) -> usize {
        self.q.len()
    }

    /// Statistics since the last [`Self::start`].
    pub fn stats(&self) -> SpeculativeStats {
        self.stats
    }

    /// Begins a generation on the draft's `sequence`, which keeps what it has cached of `tokens`.
    pub fn start(&mut self, sequence: usize, tokens: &[u32]) {
        self.stats = SpeculativeStats::default();
        self.length = DraftLength::new();
        self.plain.clear();
        self.started_at = tokens.len();
        self.generations += 1;
        self.last_used[sequence] = self.generations;
        self.draft.select(sequence);
        let cached = self.draft.history().iter().zip(tokens).take_while(|(a, b)| a == b).count();
        self.draft.rewind(cached.min(tokens.len().saturating_sub(1)));
    }

    /// Makes sure that the draft has KV-cache for `len` tokens of the current generation.
    fn make_room(&mut self, len: usize) {
        if self.draft.reserve(len) {
            return;
        }
        let current = self.last_used.iter().position(|&u| u == self.generations).expect("a generation was started");
        let mut others: Vec<usize> = (0..self.last_used.len()).filter(|&s| s != current).collect();
        others.sort_by_key(|&s| self.last_used[s]);
        for other in others {
            self.draft.select(other);
            self.draft.rewind(0);
            self.draft.select(current);
            if self.draft.reserve(len) {
                return;
            }
        }
        unreachable!("the draft's KV-cache holds a whole context");
    }

    /// Lets the draft catch up with `tokens` after rounds without it, and estimates from this how
    /// many of its proposals would have been accepted.
    ///
    /// A proposal is accepted with probability `sum(min(p, q))`. The mean of `min(1, q/p)` over
    /// tokens drawn from `p` is an estimate of that without bias.
    fn look_back(&mut self, sampler: &mut Sampler, tokens: &[u32]) {
        self.make_room(tokens.len() - 1);
        let Self { draft, logits, q, length, plain, .. } = self;
        let vocab = draft.config().vocab_size;
        let new = &tokens[draft.pos()..tokens.len() - 1];
        let (before, last) = new.split_at(new.len().saturating_sub(LOOK_BACK));
        if !before.is_empty() {
            draft.extend(before);
        }
        let first = draft.pos();
        let rows = &mut logits[..last.len() * vocab];
        draft.extend_into(last, rows);
        // The row of position `i - 1` predicts token `i`.
        let seen = plain.iter().filter(|(i, _)| *i > first);
        length.looked(seen.map(|&(i, p)| {
            sampler.distribution(&rows[(i - 1 - first) * vocab..][..vocab], &mut q[0]);
            let q = q[0].iter().find(|(t, _)| *t == tokens[i]).map_or(0.0, |x| x.1);
            f64::from((q / p).min(1.0))
        }));
        plain.clear();
    }

    /// The number of proposals for the next round of at most `room`, after what the draft has to
    /// do before it.
    fn plan(&mut self, sampler: &mut Sampler, tokens: &[u32], room: usize) -> usize {
        let (known, context) = (tokens.len(), self.draft.max_seq_len());
        if known > context {
            return 0; // the draft has no room for the last token
        }
        let behind = known - 1 - self.draft.pos();
        if behind > LOOK_BACK && behind > CATCH_UP_PER_TOKEN * (known - self.started_at) {
            return 0;
        }
        if behind > CATCH_UP {
            let from = self.draft.pos();
            self.make_room(from + CATCH_UP);
            self.draft.extend(&tokens[from..from + CATCH_UP]);
            return 0;
        }
        if self.k.is_none() && behind > 0 && self.length.look_is_due() {
            self.look_back(sampler, tokens);
        }
        // Of `k` proposals, the last one does not run in the draft.
        let k = self.k.unwrap_or_else(|| self.length.next()).min(room).min(context + 1 - known);
        if k > 0 {
            self.make_room(known + k - 1);
        }
        k
    }

    /// Lets the draft propose some tokens and `target` check them in one pass. Adds between 1 and
    /// [`Self::most`]` + 1` tokens to `tokens`, which grows to `end` at most.
    ///
    /// The target's selected sequence must have cached all of `tokens` but the last, and needs
    /// room for `tokens.len() + most()` tokens or `end - 1`. Afterwards it has again cached all
    /// but the last.
    pub fn round(&mut self, target: &mut InferenceEngine, sampler: &mut Sampler, tokens: &mut Vec<u32>, end: usize) {
        let known = tokens.len();
        assert!(target.pos() + 1 == known && known < end, "the target must have cached all tokens but the last");
        // The round also yields one token of the target's own.
        let k = self.plan(sampler, tokens, end - known - 1);
        let Self { draft, logits, q, p, dense, stats, length, plain, .. } = self;
        let vocab = target.config().vocab_size;

        if k > 0 {
            plain.clear(); // the draft catches up now
        }
        for q in &mut q[..k] {
            // In the first step, also what the last round added after the draft's cache ends.
            let new = tokens.len() - draft.pos();
            let t = Instant::now();
            draft.run(&tokens[draft.pos()..], draft.pos());
            if new <= 2 {
                // Not after rounds without the draft, when it has more to catch up with.
                length.drafted(t.elapsed().as_secs_f64() * 1e3);
            }
            sampler.distribution(draft.logits(), q);
            let u = sampler.uniform();
            tokens.push(pick(q, u));
        }

        let rows = &mut logits[..(k + 1) * vocab];
        let t = Instant::now();
        target.extend_into(&tokens[known - 1..], rows);
        let check_ms = t.elapsed().as_secs_f64() * 1e3;
        stats.rounds += 1;
        stats.plain_rounds += usize::from(k == 0);
        stats.drafted += k;

        let accepted_before = stats.accepted;
        for (i, row) in rows.chunks(vocab).enumerate() {
            sampler.distribution(row, p);
            if i == k {
                // Every proposal was accepted, and this row predicts the token after them.
                let u = sampler.uniform();
                let token = pick(p, u);
                if k == 0 {
                    let probability = p.iter().find(|(t, _)| *t == token).map_or(1.0, |x| x.1);
                    plain.push((known, probability));
                }
                tokens.push(token);
                break;
            }
            let (u, v) = (sampler.uniform(), sampler.uniform());
            match verify(tokens[known + i], p, &q[i], u, v, dense) {
                None => stats.accepted += 1,
                Some(replacement) => {
                    tokens.truncate(known + i);
                    tokens.push(replacement);
                    break;
                }
            }
        }
        length.finished(k, stats.accepted - accepted_before, check_ms);
        // Drop the rejected proposals. The newest token has not run in either model.
        for engine in [target, draft] {
            engine.rewind(engine.pos().min(tokens.len() - 1));
        }
    }
}

/// A target model and the draft model that speeds it up.
pub struct SpeculativeDecoder {
    target: InferenceEngine,
    sampler: Sampler,
    speculator: Speculator,
}

impl SpeculativeDecoder {
    /// Pairs `target` with `draft`, which proposes `k` tokens per round. Both must use the
    /// same vocabulary. `sampler` serves both; the engines' own samplers are not used.
    ///
    /// With `None`, the number is chosen while generating, from the measured times and the share
    /// of accepted proposals, and the draft is not used where plain decoding is faster. The
    /// output has the same distribution. But since times vary, sampling with the same seed can
    /// then give another text each time.
    pub fn new(
        target: InferenceEngine,
        draft: InferenceEngine,
        sampler: Sampler,
        k: Option<usize>,
    ) -> anyhow::Result<Self> {
        let speculator = Speculator::new(draft, &target, k)?;
        Ok(Self { target, sampler, speculator })
    }

    /// The target model's engine.
    pub fn target(&self) -> &InferenceEngine {
        &self.target
    }

    /// The draft model's engine.
    pub fn draft(&self) -> &InferenceEngine {
        self.speculator.draft()
    }

    /// Statistics of the last generation.
    pub fn stats(&self) -> SpeculativeStats {
        self.speculator.stats()
    }

    /// Generates like [`InferenceEngine::generate_stream`], with the target's output.
    pub fn generate_stream(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        mut callback: impl FnMut(&str),
    ) -> GenerationStats {
        let Self { target, sampler, speculator } = self;
        let context = target.max_seq_len().min(speculator.draft.max_seq_len());
        let mut tokens = target.tokenizer().encode(prompt, true, false);
        truncate_prompt(&mut tokens, context.saturating_sub(1).max(1), target.tokenizer().bos_id());
        let prompt_tokens = tokens.len();
        assert!(prompt_tokens > 0, "prefill needs at least one token");
        let mut utf8 = Utf8Stream::with_capacity(target.longest_token + 4);

        // Both caches hold a prefix of `tokens`, and never its last token: each round runs
        // that one, so its logits come with those of the proposals.
        let t0 = Instant::now();
        speculator.start(0, &[]);
        for engine in [&mut *target, &mut speculator.draft] {
            match &tokens[..prompt_tokens - 1] {
                [] => engine.rewind(0),
                rest => {
                    engine.prefill_into(rest);
                }
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t1 = Instant::now();
        // The last token may fall on the position after the context, as it never runs.
        let end = (prompt_tokens + max_tokens).min(context + 1);
        let mut stopped_on_eos = false;
        while tokens.len() < end && !stopped_on_eos {
            let first_new = tokens.len();
            speculator.round(target, sampler, &mut tokens, end);
            for i in first_new..tokens.len() {
                if target.tokenizer().stop_ids().contains(&tokens[i]) {
                    tokens.truncate(i);
                    stopped_on_eos = true;
                    break;
                }
                utf8.push(target.tokenizer().token_bytes(tokens[i]), &mut callback);
            }
        }
        utf8.finish(&mut callback);
        GenerationStats {
            prompt_tokens,
            generated_tokens: tokens.len() - prompt_tokens,
            prefill_ms,
            decode_ms: t1.elapsed().as_secs_f64() * 1e3,
            stopped_on_eos,
        }
    }
}

/// Decides on `token`, which was drawn from `q`, so that the result is distributed as `p`:
/// accepts it (`None`) with probability `min(1, p/q)`, and otherwise returns a replacement
/// drawn from the part of `p` that `q` falls short of, `max(0, p - q)`. `u` and `v` are
/// uniform random numbers, and `dense` is an all-zero scratch buffer over the vocabulary.
fn verify(token: u32, p: &Distribution, q: &Distribution, u: f32, v: f32, dense: &mut [f32]) -> Option<u32> {
    let prob = |d: &Distribution| d.iter().find(|(t, _)| *t == token).map_or(0.0, |&(_, p)| p);
    if u * prob(q) < prob(p) {
        return None;
    }
    for &(t, qt) in q {
        dense[t as usize] = qt;
    }
    let rest = |&(t, pt): &(u32, f32)| (pt - dense[t as usize]).max(0.0);
    let total: f32 = p.iter().map(rest).sum();
    let mut left = v * total;
    let mut chosen = None;
    for entry in p {
        let r = rest(entry);
        if r > 0.0 {
            chosen = Some(entry.0);
            if left < r {
                break;
            }
            left -= r;
        }
    }
    for &(t, _) in q {
        dense[t as usize] = 0.0;
    }
    // Nothing is left only if p equals q up to rounding, and then p itself is right.
    Some(chosen.unwrap_or_else(|| pick(p, v)))
}

/// The token of `d` at the point `u` of its cumulative distribution.
fn pick(d: &Distribution, u: f32) -> u32 {
    let mut acc = 0.0;
    for &(t, p) in d {
        acc += p;
        if u < acc {
            return t;
        }
    }
    d.last().expect("a distribution has candidates").0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuWeights, GpuWeights, KvFormat};
    use ferrum_model::{FerrumForCausalLM, ModelConfig};
    use ferrum_tensor::device::{self, Device};
    use ferrum_tokenizer::ByteLevelBpeTokenizer;

    fn model(seed: u64) -> FerrumForCausalLM {
        FerrumForCausalLM::new(ModelConfig::tiny_test(), seed).unwrap()
    }

    fn on(device: Device, seed: u64) -> InferenceEngine {
        let tok = ByteLevelBpeTokenizer::new();
        InferenceEngine::on_device_with(model(seed), tok, Sampler::greedy(), device, GpuWeights::F32)
    }

    /// The text must be the target's with a draft that is always right, and with one that is
    /// nearly always wrong, up to the end of the context.
    #[test]
    fn greedy_output_is_the_targets() {
        let quant = |seed| {
            let tok = ByteLevelBpeTokenizer::new();
            InferenceEngine::on_cpu_from(&model(seed), tok, Sampler::greedy(), CpuWeights::Q8_0)
                .unwrap()
                .with_kv_format(KvFormat::Q8)
                .unwrap()
        };
        let cpu = |seed| on(Device::Cpu, seed);
        let gpu = |seed| on(Device::Gpu, seed);
        let mut backends: Vec<(&str, &dyn Fn(u64) -> InferenceEngine)> = vec![("cpu", &cpu), ("quant", &quant)];
        if device::gpu_for_test("speculative decoding") {
            backends.push(("gpu", &gpu));
        }
        for (name, engine) in backends {
            for (prompt, max) in [("Hello world", 40), ("", 9), ("ab", 1), ("ab", 0), ("To the end", 10_000)] {
                let mut want = String::new();
                let plain = engine(1).generate_stream(prompt, max, |t| want.push_str(t));
                for (draft_seed, k) in [(1, Some(4)), (2, Some(4)), (2, Some(1)), (1, Some(16)), (1, None), (2, None)] {
                    let mut s = SpeculativeDecoder::new(engine(1), engine(draft_seed), Sampler::greedy(), k).unwrap();
                    let mut got = String::new();
                    let stats = s.generate_stream(prompt, max, |t| got.push_str(t));
                    let case = format!("{name}, {prompt:?}, {max} tokens, draft {draft_seed}, k = {k:?}");
                    assert_eq!(got, want, "{case}");
                    assert_eq!(stats.generated_tokens, plain.generated_tokens, "{case}");
                    assert_eq!(stats.stopped_on_eos, plain.stopped_on_eos, "{case}");
                    assert!(draft_seed != 1 || s.stats().accepted == s.stats().drafted, "{case}: {:?}", s.stats());
                }
            }
        }
    }

    /// Tokens drawn from q and verified against p must be distributed as p.
    #[test]
    fn verified_tokens_have_the_targets_distribution() {
        let p_logits = [1.0f32, 0.2, -0.5, 2.0, 0.0, -3.0];
        let q_logits = [2.0f32, 0.0, 0.5, -1.0, 0.0, 1.0];
        for (top_k, top_p) in [(0, 1.0), (3, 1.0), (0, 0.7)] {
            let mut s = Sampler::new(0.9, top_k, top_p, 11);
            let (mut p, mut q) = (Vec::new(), Vec::new());
            s.distribution(&p_logits, &mut p);
            s.distribution(&q_logits, &mut q);
            assert!((p.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-5);
            let (mut seen, mut dense) = ([0u32; 6], [0.0; 6]);
            let (mut accepted, mut estimate) = (0, 0.0);
            let prob = |d: &Distribution, t| d.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1);
            const N: u32 = 200_000;
            for _ in 0..N {
                let token = pick(&q, s.uniform());
                let (u, v) = (s.uniform(), s.uniform());
                let verdict = verify(token, &p, &q, u, v, &mut dense);
                accepted += u32::from(verdict.is_none());
                let out = verdict.unwrap_or(token);
                // What `look_back` takes for each token, here tokens distributed as p.
                estimate += f64::from((prob(&q, out) / prob(&p, out)).min(1.0));
                seen[out as usize] += 1;
            }
            assert_eq!(dense, [0.0; 6]);
            let (accepted, estimate) = (f64::from(accepted) / f64::from(N), estimate / f64::from(N));
            assert!((accepted - estimate).abs() < 0.006, "{accepted} accepted, {estimate} estimated");
            for t in 0..6u32 {
                let want = p.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1);
                let got = seen[t as usize] as f32 / N as f32;
                // About 4.5 standard deviations at most.
                assert!((got - want).abs() < 0.005, "top_k {top_k}, top_p {top_p}, token {t}: {got} vs {want}");
                assert!(want > 0.0 || got == 0.0);
            }
        }
    }

    /// The whole loop, sampled: the first tokens' frequencies match plain sampling.
    #[test]
    fn sampled_output_follows_the_target() {
        const N: usize = 4000;
        for k in [Some(2), None] {
            check_sampled_output(k, N);
        }
    }

    fn check_sampled_output(k: Option<usize>, n: usize) {
        let settings = |seed| Sampler::new(1.0, 4, 1.0, seed);
        let mut plain = on(Device::Cpu, 1);
        let mut spec = SpeculativeDecoder::new(on(Device::Cpu, 1), on(Device::Cpu, 2), settings(0), k).unwrap();
        let (mut a, mut b) = (std::collections::HashMap::new(), std::collections::HashMap::new());
        *plain.sampler_mut() = settings(1);
        for _ in 0..n {
            for (counts, speculate) in [(&mut a, false), (&mut b, true)] {
                let mut text = String::new();
                if speculate {
                    spec.generate_stream("x", 2, |t| text.push_str(t));
                } else {
                    plain.generate_stream("x", 2, |t| text.push_str(t));
                }
                *counts.entry(text).or_insert(0usize) += 1;
            }
        }
        // Total variation distance between the two samples of pairs of tokens.
        let keys: std::collections::HashSet<&String> = a.keys().chain(b.keys()).collect();
        let count = |m: &std::collections::HashMap<String, usize>, k: &String| m.get(k).copied().unwrap_or(0);
        let tv: usize = keys.iter().map(|k| count(&a, k).abs_diff(count(&b, k))).sum();
        assert!((tv as f64) / (2.0 * n as f64) < 0.06, "k = {k:?}: {}", tv as f64 / (2.0 * n as f64));
        assert!(spec.stats().rounds > 0);
    }

    /// Three conversations in turn, whose prompts are too long for the draft to catch up with at
    /// once and too many for its KV-cache. Now and then the target goes on without a round.
    #[test]
    fn rounds_continue_any_generation() {
        let cfg = ModelConfig { max_seq_len: 1500, ..ModelConfig::tiny_test() };
        let on = |device, seed, context| {
            let cfg = ModelConfig { max_seq_len: context, ..cfg.clone() };
            let (model, tok) = (FerrumForCausalLM::new(cfg, seed).unwrap(), ByteLevelBpeTokenizer::new());
            InferenceEngine::on_device_with(model, tok, Sampler::greedy(), device, GpuWeights::F32)
        };
        let gpu = device::gpu_for_test("speculation on several sequences");
        for device in [Device::Cpu].into_iter().chain(gpu.then_some(Device::Gpu)) {
            // The draft's context is shorter, and ends during the last turn.
            for (seed, k) in [(1, Some(4)), (2, Some(3)), (1, None), (2, None)] {
                let mut target = on(device, 1, 1500).with_sequences(3).unwrap();
                let mut spec = Speculator::new(on(device, seed, 1300), &target, k).unwrap().with_sequences(3).unwrap();
                let mut sampler = Sampler::greedy();
                let mut texts: Vec<Vec<u32>> =
                    (0..3).map(|s| (0..700 + 10 * s).map(|i| 5 + (i * (7 + s) % 90) as u32).collect()).collect();
                for turn in 0..2 {
                    for (s, tokens) in texts.iter_mut().enumerate() {
                        target.select(s);
                        let last = tokens.len() - 1;
                        target.extend(&tokens[target.pos()..last]);
                        spec.start(s, tokens);
                        let (first, end) = (tokens.len(), tokens.len() + [150, 510][turn]);
                        let mut steps = 0;
                        while tokens.len() < end {
                            steps += 1;
                            if steps % 7 == 0 {
                                target.extend(&tokens[target.pos()..]);
                                tokens.push(crate::argmax(target.logits()));
                            } else {
                                spec.round(&mut target, &mut sampler, tokens, end);
                            }
                            assert_eq!(target.history(), &tokens[..tokens.len() - 1]);
                        }
                        assert_eq!(tokens.len(), end);
                        let stats = spec.stats();
                        assert!(stats.drafted > 0 && stats.plain_rounds > 0, "{stats:?}");
                        assert!(seed != 1 || stats.accepted == stats.drafted, "{stats:?}");
                        // What was generated is the target's choice at every position.
                        let mut plain = on(Device::Cpu, 1, 1500);
                        let mut rows = vec![0.0; (end - first) * plain.config().vocab_size];
                        plain.extend(&tokens[..first - 1]);
                        for (part, rows) in
                            tokens[first - 1..end - 1].chunks(512).zip(rows.chunks_mut(512 * plain.config().vocab_size))
                        {
                            plain.extend_into(part, rows);
                        }
                        for (i, row) in rows.chunks(plain.config().vocab_size).enumerate() {
                            let (got, best) = (row[tokens[first + i] as usize], row[crate::argmax(row) as usize]);
                            assert!(
                                best - got < 1e-3,
                                "{device:?}, draft {seed}, k = {k:?}, token {i}: {got} < {best}"
                            );
                        }
                        tokens.extend([9, 8, 7]); // the next message
                    }
                }
            }
        }
    }

    #[test]
    fn refuses_models_that_do_not_fit_together() {
        let other = ModelConfig { vocab_size: 300, ..ModelConfig::tiny_test() };
        let draft = FerrumForCausalLM::new(other, 1).unwrap();
        let draft = InferenceEngine::on_device(draft, ByteLevelBpeTokenizer::new(), Sampler::greedy(), Device::Cpu);
        let pair = |draft, k| SpeculativeDecoder::new(on(Device::Cpu, 1), draft, Sampler::greedy(), Some(k));
        assert!(pair(draft, 4).is_err());
        assert!(pair(on(Device::Cpu, 1), 0).is_err());
        assert!(pair(on(Device::Cpu, 1), MAX_DRAFT_TOKENS + 1).is_err());
    }
}
