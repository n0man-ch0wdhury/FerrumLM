//! How many tokens a draft model should propose per round, chosen while generating.

/// Choices for the number of proposals. The GPU checks tokens in groups of 4, one more than
/// were proposed, which makes 3 and 7 natural lengths.
const CANDIDATES: [usize; 5] = [0, 1, 2, 3, 7];

/// The most proposals [`DraftLength`] asks for.
pub(crate) const MAX_ADAPTIVE: usize = 7;

/// Rounds between two tries of the second-best choice while the draft is in use.
const REFRESH: usize = 32;

/// Rounds without the draft before its proposals are compared with the text again: at first, and
/// at most. The first time is early, as the choice then rests on a few rounds. The number grows
/// four times each time that the draft is still not worth it, since it has to catch up with the
/// text for this. 60 and 240 are slightly less than multiples of 64, since the draft can be a few
/// tokens further behind and the GPU takes 64 at a time.
const LOOK: (usize, usize) = (15, 240);

/// What one more verdict on a proposal leaves of the weight of the earlier ones.
const MEMORY: f64 = 0.95;

/// Chooses the number of proposals with the most tokens per second, from what the rounds so far
/// took and how many proposals were accepted.
///
/// If a proposal is accepted with probability `a`, a round of `k` yields
/// `1 + a + … + a^k` tokens, for `k` steps of the draft and one pass of the target.
/// With `k = 0` this is plain decoding.
#[derive(Debug, Clone)]
pub(crate) struct DraftLength {
    /// Time of a target pass that checks `k` proposals.
    check: [Time; MAX_ADAPTIVE + 1],
    /// Time of a draft step.
    draft: Time,
    /// Accepted proposals and all that got a verdict, the older ones counting less.
    accepted: f64,
    judged: f64,
    /// Rounds since the second-best choice was measured.
    rounds: usize,
    /// Rounds without proposals since the draft last ran.
    without: usize,
    /// Rounds without the draft before the next look at what it would propose.
    look: usize,
}

/// A running estimate of a time.
#[derive(Debug, Clone, Copy, Default)]
struct Time {
    ms: f64,
    samples: usize,
}

impl Time {
    fn add(&mut self, ms: f64) {
        self.ms = match self.samples {
            0 => ms,
            // The first pass of a kind also prepares it.
            1 => self.ms.min(ms),
            // A pass that something else held up says little about the next.
            _ => self.ms + 0.25 * (ms.min(1.5 * self.ms) - self.ms),
        };
        self.samples += 1;
    }

    fn known(&self) -> bool {
        self.samples >= 2
    }
}

impl DraftLength {
    pub(crate) fn new() -> Self {
        Self {
            check: Default::default(),
            draft: Time::default(),
            // A guess that the first few verdicts outweigh.
            accepted: 1.5,
            judged: 2.0,
            rounds: 0,
            without: 0,
            look: LOOK.0,
        }
    }

    /// Time of a pass that checks `k` proposals. If it was not measured, it is assumed to lie on the
    /// line between the next shorter and longer ones that were, or beyond the longest to take 1.5
    /// times as long as one of half its length.
    fn check_ms(&self, k: usize) -> f64 {
        let known = |i: &usize| self.check[*i].known();
        let shorter = (0..=k).rev().find(known).map(|i| (i, self.check[i].ms));
        let longer = (k..self.check.len()).find(known).map(|i| (i, self.check[i].ms));
        match (shorter, longer) {
            (Some((i, a)), Some((j, b))) if i < j => a + (b - a) * (k - i) as f64 / (j - i) as f64,
            (Some((i, a)), _) => a * ((k + 1) as f64 / (i + 1) as f64).powf(0.585),
            (None, Some((_, b))) => b,
            (None, None) => 0.0,
        }
    }

    /// The share of proposals that are accepted.
    pub(crate) fn acceptance(&self) -> f64 {
        (self.accepted / self.judged).min(0.98)
    }

    /// Expected tokens per millisecond with `k` proposals per round.
    fn rate(&self, k: usize) -> f64 {
        let a = self.acceptance();
        let tokens = (1.0 - a.powi(k as i32 + 1)) / (1.0 - a);
        tokens / (k as f64 * self.draft.ms + self.check_ms(k))
    }

    /// [`CANDIDATES`], the fastest first.
    fn ranked(&self) -> [usize; 5] {
        let mut order = CANDIDATES;
        order.sort_by(|&a, &b| self.rate(b).total_cmp(&self.rate(a)));
        order
    }

    /// The number of proposals for the next round.
    pub(crate) fn next(&mut self) -> usize {
        // Both sides of the main question first.
        for k in [3, 0] {
            if !self.check[k].known() {
                return k;
            }
        }
        let [best, second, ..] = self.ranked();
        if best != 0 && self.rounds >= REFRESH {
            self.rounds = 0;
            return second;
        }
        self.rounds += 1;
        best
    }

    /// Whether the draft was out of use for so long that its proposals should be compared with
    /// the text since then ([`Self::looked`]).
    pub(crate) fn look_is_due(&self) -> bool {
        self.without >= self.look && self.ranked()[0] == 0
    }

    /// The same for a round of two generations, where [`PairChoice`] decides on the proposals.
    pub(crate) fn look_is_due_in_pair(&self) -> bool {
        self.without >= self.look
    }

    /// Takes in how likely the target would have accepted proposals for each of some tokens.
    pub(crate) fn looked(&mut self, accepted: impl IntoIterator<Item = f64>) {
        accepted.into_iter().for_each(|a| self.judge(a));
        self.without = 0;
        self.look = (4 * self.look).min(LOOK.1); // until there are proposals again
    }

    fn judge(&mut self, accepted: f64) {
        self.accepted = self.accepted * MEMORY + accepted;
        self.judged = self.judged * MEMORY + 1.0;
    }

    /// Takes in a round that checked `k` proposals in `check_ms` and accepted the first
    /// `accepted` of them.
    pub(crate) fn finished(&mut self, k: usize, accepted: usize, check_ms: f64) {
        if let Some(t) = self.check.get_mut(k) {
            t.add(check_ms);
        }
        self.checked(k, accepted);
    }

    /// [`Self::finished`] without the time, for a pass that other tokens shared.
    pub(crate) fn checked(&mut self, k: usize, accepted: usize) {
        if k == 0 {
            self.without += 1;
        } else {
            (self.without, self.look) = (0, LOOK.0);
        }
        // Those after the first rejected one got no verdict.
        for i in 0..k.min(accepted + 1) {
            self.judge(f64::from(i < accepted));
        }
    }

    /// Takes in the time of a draft step.
    pub(crate) fn drafted(&mut self, ms: f64) {
        self.draft.add(ms);
    }
}

/// Chooses for which of two generations the draft proposes a token, when one pass of the target
/// serves both.
///
/// One proposal each is the most that pays: with the tokens of the generations, that makes the 4
/// rows for which the GPU reads the weights once.
#[derive(Debug, Clone, Default)]
pub(crate) struct PairChoice {
    /// Times of the target's pass and the draft's, by the number of proposals.
    check: [Time; 3],
    draft: [Time; 3],
    /// Rounds since the second-best choice was measured.
    rounds: usize,
}

impl PairChoice {
    fn known(&self, proposals: usize) -> bool {
        self.check[proposals].known() && (proposals == 0 || self.draft[proposals].known())
    }

    /// The number of proposals for the next round, for the generations where most are accepted.
    /// `acceptance` is the share of accepted ones in those that can have a proposal, the largest first.
    pub(crate) fn next(&mut self, acceptance: &[f64]) -> usize {
        let most = acceptance.len();
        if let Some(unknown) = [most, 0, 1].into_iter().find(|&c| c <= most && !self.known(c)) {
            return unknown;
        }
        let rate = |c: usize| (2.0 + acceptance[..c].iter().sum::<f64>()) / (self.check[c].ms + self.draft[c].ms);
        let mut order: Vec<usize> = (0..=most).collect();
        order.sort_by(|&a, &b| rate(b).total_cmp(&rate(a)));
        if order[0] != 0 && self.rounds >= REFRESH {
            self.rounds = 0;
            return order[1];
        }
        self.rounds += 1;
        order[0]
    }

    /// Takes in the times of a round.
    pub(crate) fn finished(&mut self, proposals: usize, draft_ms: f64, check_ms: f64) {
        self.check[proposals].add(check_ms);
        if proposals > 0 {
            self.draft[proposals].add(draft_ms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pair_gets_the_proposals_that_pay() {
        // Times with SmolLM2 1.7B and 135M, and with a draft that is as slow as the target.
        let fast = ([24.2, 26.0, 27.1], [0.0, 4.7, 7.6]);
        let slow = ([24.2, 26.0, 27.1], [0.0, 20.0, 24.0]);
        for (times, acceptance, want) in [
            (fast, &[0.9, 0.8][..], 2),
            (fast, &[0.9, 0.1], 1),
            (fast, &[0.2, 0.1], 0),
            (fast, &[0.9], 1),
            (fast, &[], 0),
            (slow, &[0.9, 0.9], 0),
        ] {
            let (check, draft) = times;
            let mut pair = PairChoice::default();
            let mut chosen = [0; 3];
            for _ in 0..200 {
                let c = pair.next(acceptance);
                assert!(c <= acceptance.len());
                pair.finished(c, draft[c], check[c]);
                chosen[c] += 1;
            }
            assert!(chosen[want] >= 190, "{acceptance:?}: {chosen:?}");
        }
    }

    /// Times in ms of a target pass for each `k` in [`CANDIDATES`], and of a draft step.
    struct Costs {
        check: [f64; 5],
        draft: f64,
        /// Catching up with 64 tokens, and with each further one.
        look: (f64, f64),
    }

    /// SmolLM2 1.7B in q8 and 360M in f16 with a 135M draft, roughly as on an RTX 2050.
    const LARGE: Costs = Costs { check: [20.3, 22.0, 22.3, 22.6, 43.0], draft: 5.6, look: (50.0, 0.45) };
    const SMALL: Costs = Costs { check: [9.1, 11.5, 11.8, 12.0, 17.0], draft: 6.0, look: (50.0, 0.45) };

    struct Sim {
        seed: u64,
        ms: f64,
        tokens: f64,
        rounds: usize,
        without: usize,
    }

    impl Sim {
        fn uniform(&mut self) -> f64 {
            self.seed = self.seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (self.seed >> 33) as f64 / (1u64 << 31) as f64
        }

        fn new(seed: u64) -> Self {
            Self { seed: seed * 77 + 1, ms: 0.0, tokens: 0.0, rounds: 0, without: 0 }
        }

        /// Generates about `n` tokens, of which the draft guesses a share `a`, with `k` proposals
        /// per round or as `length` chooses, and returns the tokens per ms.
        fn run(&mut self, c: &Costs, a: f64, n: f64, k: usize, mut length: Option<&mut DraftLength>) -> f64 {
            (self.ms, self.tokens, self.rounds, self.without) = (0.0, 0.0, 0, 0);
            let mut behind = 0;
            while self.tokens < n {
                if let Some(l) = length.as_mut().filter(|l| l.look_is_due()) {
                    assert!(behind > 0, "nothing to look at");
                    self.ms += c.look.0 + c.look.1 * (behind as f64 - 64.0).max(0.0);
                    l.looked((0..behind.min(64)).map(|_| f64::from(self.uniform() < a)).collect::<Vec<_>>());
                    behind = 0;
                }
                let k = length.as_mut().map_or(k, |l| l.next());
                let mut accepted = 0;
                while accepted < k && self.uniform() < a {
                    accepted += 1;
                }
                // Times vary by 5%, and now and then something holds a pass up.
                let mut noise = 0.95 + 0.1 * self.uniform();
                if self.uniform() < 0.02 {
                    noise *= 4.0;
                }
                let i = CANDIDATES.iter().position(|&x| x == k).unwrap();
                let (check, draft) = (c.check[i] * noise, c.draft * noise);
                if let Some(l) = length.as_mut() {
                    (0..k).for_each(|_| l.drafted(draft));
                    l.finished(k, accepted, check);
                }
                behind = if k == 0 { behind + 1 } else { 0 };
                self.ms += check + k as f64 * draft;
                self.tokens += accepted as f64 + 1.0;
                self.rounds += 1;
                self.without += usize::from(k == 0);
            }
            self.tokens / self.ms
        }

        fn adaptive(&mut self, l: &mut DraftLength, c: &Costs, a: f64, n: f64) -> f64 {
            self.run(c, a, n, 0, Some(l))
        }

        fn best_fixed(&mut self, c: &Costs, a: f64) -> f64 {
            CANDIDATES.iter().map(|&k| self.run(c, a, 20_000.0, k, None)).fold(0.0, f64::max)
        }
    }

    /// The mean over 40 runs of the speed for the last of several stretches of text, `(share the
    /// draft guesses, tokens)`, relative to the best fixed length for that one.
    fn speed(costs: &Costs, text: &[(f64, f64)]) -> f64 {
        let runs = (0..40).map(|seed| {
            let (mut sim, mut length) = (Sim::new(seed), DraftLength::new());
            text.iter().map(|&(a, n)| sim.adaptive(&mut length, costs, a, n)).last().unwrap()
        });
        runs.sum::<f64>() / 40.0 / Sim::new(99).best_fixed(costs, text.last().unwrap().0)
    }

    #[test]
    fn comes_close_to_the_best_fixed_length() {
        for (name, costs) in [("large", &LARGE), ("small", &SMALL)] {
            for a in [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95] {
                for n in [200.0, 2_000.0] {
                    let got = speed(costs, &[(a, n)]);
                    assert!(got > 0.9, "{name} target, {a} accepted, {n} tokens: {:.1}% of the best", 100.0 * got);
                }
            }
        }
    }

    #[test]
    fn follows_the_text_when_it_changes() {
        for (name, costs, at_least) in [("large", &LARGE, 0.65), ("small", &SMALL, 0.85)] {
            // To text that the draft guesses, over the next 300 tokens and after that.
            let got = speed(costs, &[(0.2, 400.0), (0.95, 300.0)]);
            assert!(got > at_least, "{name} target: {:.1}% of the best after the change", 100.0 * got);
            let got = speed(costs, &[(0.2, 400.0), (0.95, 600.0), (0.95, 1_000.0)]);
            assert!(got > 0.92, "{name} target: {:.1}% of the best later", 100.0 * got);
            // And away from it.
            let got = speed(costs, &[(0.95, 400.0), (0.2, 300.0)]);
            assert!(got > 0.9, "{name} target: {:.1}% of the best after the change back", 100.0 * got);
        }
        let (mut sim, mut length) = (Sim::new(1), DraftLength::new());
        sim.adaptive(&mut length, &SMALL, 0.2, 600.0);
        assert!(sim.without * 100 > sim.rounds * 98, "{} of {} rounds without the draft", sim.without, sim.rounds);
    }
}
