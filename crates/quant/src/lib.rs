//! Block-quantized number formats for the CPU, in GGML's `Q8_0` and `Q4_0` layouts.
//!
//! A row of values is cut into blocks of [`BLOCK_SIZE`] (32) consecutive values that share
//! one f16 scale `d`; each value is stored as a small integer `q` with `x ≈ d · q`.
//!
//! | Format | Block | Bytes per block | Bytes per value |
//! | --- | --- | --- | --- |
//! | [`BlockQ8_0`] | f16 scale + 32 × i8 | 34 | 1.0625 |
//! | [`BlockQ4_0`] | f16 scale + 32 × 4 bits | 18 | 0.5625 |
//!
//! A per-block scale confines an outlier's damage to its own 32 values, where one scale per
//! tensor would coarsen every value. Dot products ([`vec_dot_q8_0_q8_0`],
//! [`vec_dot_q4_0_q8_0`]) multiply the integers directly, accumulate them in `i32` within a
//! block, and apply the two scales once per block, so the weights are never expanded to f32.
//! [`QMatrix::matmul`] quantizes each activation row to `Q8_0` once and then takes such dot
//! products against every weight row.

mod block;
mod matmul;

pub use block::*;
pub use matmul::{QFormat, QMatrix};
