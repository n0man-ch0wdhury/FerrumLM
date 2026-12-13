//! Speculative decoding: a small draft model proposes several tokens, and the target model
//! checks them all in one forward pass.
//!
//! A pass over `k + 1` tokens costs the target much less than `k + 1` passes over one, since
//! it reads its weights once. How many proposals it accepts decides the gain. The output is
//! the target's own: [`verify`] accepts and replaces proposals so that every token has exactly
//! the distribution that sampling from the target alone would give it (Leviathan et al.,
//! 2023). With greedy sampling that means the same text, up to rounding: a pass over
//! several tokens can break a near-tie between two logits differently from a single one.

use std::time::Instant;

use anyhow::ensure;

use crate::{truncate_prompt, GenerationStats, InferenceEngine, Sampler, Utf8Stream};

/// `(token, probability)` pairs with distinct tokens; every other token has probability 0.
type Distribution = Vec<(u32, f32)>;

/// Largest number of draft tokens per round.
pub const MAX_DRAFT_TOKENS: usize = 16;

/// What speculation achieved.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    /// Forward passes of the target model after the prompt.
    pub rounds: usize,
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

/// A target model and the draft model that speeds it up.
pub struct SpeculativeDecoder {
    target: InferenceEngine,
    draft: InferenceEngine,
    sampler: Sampler,
    k: usize,
    /// The target's logits `[k + 1, V]`.
    logits: Vec<f32>,
    /// The draft's distribution at each proposal.
    q: Vec<Distribution>,
    p: Distribution,
    /// Dense scratch `[V]`, all zero between uses.
    dense: Vec<f32>,
    stats: SpeculativeStats,
}

impl SpeculativeDecoder {
    /// Pairs `target` with `draft`, which proposes `k` tokens per round. Both must use the
    /// same vocabulary. `sampler` serves both; the engines' own samplers are not used.
    pub fn new(target: InferenceEngine, draft: InferenceEngine, sampler: Sampler, k: usize) -> anyhow::Result<Self> {
        ensure!((1..=MAX_DRAFT_TOKENS).contains(&k), "draft tokens must be 1 to {MAX_DRAFT_TOKENS}, not {k}");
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
            logits: vec![0.0; (k + 1) * vocab],
            q: vec![Vec::new(); k],
            p: Vec::new(),
            dense: vec![0.0; vocab],
            stats: SpeculativeStats::default(),
            target,
            draft,
            sampler,
            k,
        })
    }

    /// The target model's engine.
    pub fn target(&self) -> &InferenceEngine {
        &self.target
    }

    /// The draft model's engine.
    pub fn draft(&self) -> &InferenceEngine {
        &self.draft
    }

    /// Statistics of the last generation.
    pub fn stats(&self) -> SpeculativeStats {
        self.stats
    }

    /// Generates like [`InferenceEngine::generate_stream`], with the target's output.
    pub fn generate_stream(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        mut callback: impl FnMut(&str),
    ) -> GenerationStats {
        self.stats = SpeculativeStats::default();
        let context = self.target.max_seq_len().min(self.draft.max_seq_len());
        let mut tokens = self.target.tokenizer().encode(prompt, true, false);
        truncate_prompt(&mut tokens, context.saturating_sub(1).max(1), self.target.tokenizer().bos_id());
        let prompt_tokens = tokens.len();
        assert!(prompt_tokens > 0, "prefill needs at least one token");
        let mut utf8 = Utf8Stream::with_capacity(self.target.longest_token + 4);

        // Both caches hold a prefix of `tokens`, and never its last token: each round runs
        // that one, so its logits come with those of the proposals.
        let t0 = Instant::now();
        for engine in [&mut self.target, &mut self.draft] {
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
            self.round(&mut tokens, end);
            for i in first_new..tokens.len() {
                if self.target.tokenizer().stop_ids().contains(&tokens[i]) {
                    tokens.truncate(i);
                    stopped_on_eos = true;
                    break;
                }
                utf8.push(self.target.tokenizer().token_bytes(tokens[i]), &mut callback);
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

    /// Adds between 1 and `k + 1` tokens to `tokens`, which grows to `end` at most.
    fn round(&mut self, tokens: &mut Vec<u32>, end: usize) {
        let Self { target, draft, sampler, logits, q, p, dense, stats, .. } = self;
        let vocab = target.config().vocab_size;
        let known = tokens.len();
        // The round also yields one token of the target's own.
        let k = self.k.min(end - known - 1);

        for q in &mut q[..k] {
            // In the first step, also what the last round added after the draft's cache ends.
            draft.run(&tokens[draft.pos()..], draft.pos());
            sampler.distribution(draft.logits(), q);
            let u = sampler.uniform();
            tokens.push(pick(q, u));
        }

        let rows = &mut logits[..(k + 1) * vocab];
        target.extend_into(&tokens[known - 1..], rows);
        stats.rounds += 1;
        stats.drafted += k;

        for (i, row) in rows.chunks(vocab).enumerate() {
            sampler.distribution(row, p);
            if i == k {
                // Every proposal was accepted, and this row predicts the token after them.
                let u = sampler.uniform();
                tokens.push(pick(p, u));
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
        // Drop the rejected proposals. The newest token has not run in either model.
        for engine in [target, draft] {
            engine.rewind(engine.pos().min(tokens.len() - 1));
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
                for (draft_seed, k) in [(1, 4), (2, 4), (2, 1), (1, 16)] {
                    let mut s = SpeculativeDecoder::new(engine(1), engine(draft_seed), Sampler::greedy(), k).unwrap();
                    let mut got = String::new();
                    let stats = s.generate_stream(prompt, max, |t| got.push_str(t));
                    let case = format!("{name}, {prompt:?}, {max} tokens, draft {draft_seed}, k = {k}");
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
            const N: u32 = 200_000;
            for _ in 0..N {
                let token = pick(&q, s.uniform());
                let (u, v) = (s.uniform(), s.uniform());
                let out = verify(token, &p, &q, u, v, &mut dense).unwrap_or(token);
                seen[out as usize] += 1;
            }
            assert_eq!(dense, [0.0; 6]);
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
        let settings = |seed| Sampler::new(1.0, 4, 1.0, seed);
        let mut plain = on(Device::Cpu, 1);
        let mut spec = SpeculativeDecoder::new(on(Device::Cpu, 1), on(Device::Cpu, 2), settings(0), 2).unwrap();
        let (mut a, mut b) = (std::collections::HashMap::new(), std::collections::HashMap::new());
        *plain.sampler_mut() = settings(1);
        for _ in 0..N {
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
        assert!((tv as f64) / (2.0 * N as f64) < 0.06, "{}", tv as f64 / (2.0 * N as f64));
        assert!(spec.stats().rounds > 0);
    }

    #[test]
    fn refuses_models_that_do_not_fit_together() {
        let other = ModelConfig { vocab_size: 300, ..ModelConfig::tiny_test() };
        let draft = FerrumForCausalLM::new(other, 1).unwrap();
        let draft = InferenceEngine::on_device(draft, ByteLevelBpeTokenizer::new(), Sampler::greedy(), Device::Cpu);
        let pair = |draft, k| SpeculativeDecoder::new(on(Device::Cpu, 1), draft, Sampler::greedy(), k);
        assert!(pair(draft, 4).is_err());
        assert!(pair(on(Device::Cpu, 1), 0).is_err());
        assert!(pair(on(Device::Cpu, 1), MAX_DRAFT_TOKENS + 1).is_err());
    }
}
