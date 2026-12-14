//! How many tokens a step may have while requests are generating.

use std::time::Duration;

/// The longest pause between two tokens of a generating request that a prompt should cause.
pub const MAX_PAUSE: Duration = Duration::from_millis(100);

/// Tokens of the smallest step: one tile of the matrix kernels.
const SMALLEST: usize = 64;

/// How often that can double: up to 512 tokens, the most that the engine runs in one pass.
const DOUBLINGS: usize = 3;

/// How much longer a step of twice the tokens is taken to be before one has run. It is about the
/// least we measured (SmolLM2 360M, from 64 to 128 tokens), so that a size is tried if it can fit.
const LEAST_GROWTH: f64 = 1.2;

/// Chooses the size of a step from how long the steps before it took.
///
/// Larger steps process a prompt faster, but the requests that are generating wait longer for
/// their next token. This takes the largest step expected to stay within a limit. How long one takes
/// depends on the model, the GPU and the length of the prompt so far, so it is measured.
pub struct StepSize {
    limit: f64,
    doublings: usize,
    /// Seconds of the last step, if it had the present size.
    last: Option<f64>,
    /// Seconds of the next larger size, if it has just proved too large.
    too_long: Option<f64>,
    /// For each size, how much longer the next larger one takes.
    growth: [f64; DOUBLINGS],
}

impl StepSize {
    pub fn new(limit: Duration) -> Self {
        Self { limit: limit.as_secs_f64(), doublings: 0, last: None, too_long: None, growth: [LEAST_GROWTH; DOUBLINGS] }
    }

    /// Most tokens of the next step.
    pub fn tokens(&self) -> usize {
        SMALLEST << self.doublings
    }

    /// Takes note that a step of [`Self::tokens`] tokens took `time`.
    pub fn record(&mut self, time: Duration) {
        let time = time.as_secs_f64();
        // The shorter one of two, as anything else that runs can hold up a single step.
        let Some(last) = self.last.replace(time) else { return };
        let time = time.min(last);
        let i = self.doublings;
        // Both times are from now, as a step takes longer the more of the prompt is cached.
        if let Some(larger) = self.too_long.take() {
            // Twice the tokens are at most twice the work.
            self.growth[i] = (larger / time).clamp(LEAST_GROWTH, 2.0);
        }
        if i > 0 && time > self.limit {
            self.resize(i - 1);
            self.too_long = Some(time);
        } else if i < DOUBLINGS && time * self.growth[i] <= self.limit {
            self.resize(i + 1);
        }
    }

    fn resize(&mut self, doublings: usize) {
        self.doublings = doublings;
        self.last = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(ms: f64) -> Duration {
        Duration::from_secs_f64(ms / 1e3)
    }

    /// The sizes of `n` steps that take `cost(tokens)` milliseconds.
    fn run(size: &mut StepSize, n: usize, cost: impl Fn(usize) -> f64) -> Vec<usize> {
        let step = |_| {
            let tokens = size.tokens();
            size.record(ms(cost(tokens)));
            tokens
        };
        (0..n).map(step).collect()
    }

    #[test]
    fn takes_the_largest_step_within_the_limit() {
        // Milliseconds for 64, 128, 256 and 512 tokens, and the size that fits into 100.
        for (costs, want) in [
            ([132.0, 223.0, 440.0, 850.0], 64),
            ([88.0, 138.0, 250.0, 480.0], 64),
            ([68.0, 80.0, 130.0, 230.0], 128),
            ([20.0, 30.0, 50.0, 90.0], 512),
            ([70.0, 110.0, 200.0, 400.0], 64),
        ] {
            let mut size = StepSize::new(ms(100.0));
            let cost = |tokens: usize| costs[(tokens / SMALLEST).ilog2() as usize];
            let sizes = run(&mut size, 60, cost);
            assert!(sizes[10..].iter().all(|&s| s == want), "{costs:?}: {sizes:?}");
            let over = sizes.iter().filter(|&&s| s > SMALLEST && cost(s) > 100.0).count();
            assert!(over <= 2, "{costs:?}: {over} steps over the limit in {sizes:?}");
        }
    }

    #[test]
    fn follows_the_length_of_the_prompt() {
        let mut size = StepSize::new(ms(100.0));
        let short = |tokens: usize| 20.0 + tokens as f64 * 0.25;
        let long = |tokens: usize| 60.0 + tokens as f64 * 0.5;
        for _ in 0..3 {
            assert_eq!(run(&mut size, 20, short).last(), Some(&256));
            assert_eq!(run(&mut size, 20, long).last(), Some(&64));
        }
    }

    #[test]
    fn a_single_slow_step_changes_nothing() {
        let mut size = StepSize::new(ms(100.0));
        let cost = |tokens: usize| 60.0 + tokens as f64 * 0.2;
        assert_eq!(run(&mut size, 20, cost).last(), Some(&128));
        size.record(ms(900.0));
        assert!(run(&mut size, 20, cost).iter().all(|&s| s == 128));
    }
}
