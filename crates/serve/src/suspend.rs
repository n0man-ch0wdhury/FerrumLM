//! Detects that the system was suspended.
//!
//! Some GPU drivers (NVIDIA's on Linux, by default) lose the contents of video memory during
//! a suspend and report nothing afterwards: every later forward pass returns garbage. A
//! server lives long enough to meet this, so it checks, and uploads its weights again.

use std::time::Instant;

/// Seconds by which the two clocks must have moved apart to count as a suspend. Reading them
/// is not simultaneous, so they may differ a little without one.
const TOLERANCE: f64 = 1.0;

/// Compares time since boot, which includes time spent suspended, with the monotonic clock,
/// which on Linux does not.
pub struct SuspendClock {
    start: Instant,
    uptime: Option<f64>,
}

impl SuspendClock {
    /// Starts watching.
    pub fn new() -> Self {
        Self { start: Instant::now(), uptime: uptime() }
    }

    /// Whether the system was suspended since [`Self::new`]. Always `false` where the time
    /// since boot cannot be read (systems other than Linux).
    pub fn suspended(&self) -> bool {
        match (self.uptime, uptime()) {
            (Some(then), Some(now)) => now - then - self.start.elapsed().as_secs_f64() > TOLERANCE,
            _ => false,
        }
    }
}

/// Seconds since boot, suspends included.
fn uptime() -> Option<f64> {
    std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notices_time_that_the_monotonic_clock_missed() {
        let mut c = SuspendClock::new();
        assert!(!c.suspended());
        if let Some(up) = &mut c.uptime {
            *up -= 10.0; // as if 10 of the seconds since boot had been spent suspended
            assert!(c.suspended());
        }
    }
}
