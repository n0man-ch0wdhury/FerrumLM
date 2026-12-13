//! Measures products of a few rows with a resident weight matrix, per weight format: the
//! shapes of short prompts and of speculative decoding.
//!
//! `cargo run --release -p ferrum-gpu --example rows_bench`

use std::time::Instant;

use ferrum_gpu::{GpuContext, Kernels, MatmulDims, WeightFormat};

fn main() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("{e}"),
    };
    println!("device: {}", ctx.description());
    let (k, n) = (2048, 8192);
    let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.1).collect();
    for format in [WeightFormat::F16, WeightFormat::Q8, WeightFormat::Q4] {
        let mut words = Vec::new();
        let off = format.encode(&b, k, n, &mut words);
        let w = ctx.upload_u32(&words, "w").unwrap();
        for m in [1, 2, 4, 5, 8, 12, 16, 24, 32, 48, 64, 65, 128] {
            let x = ctx.upload(&vec![0.5; m * k], "x").unwrap();
            let c = ctx.zeros(m * n, "c").unwrap();
            let dims = MatmulDims::single(m, k, n, false, false, false);
            let run = |iters: usize| {
                let mut batch = ctx.batch();
                for _ in 0..iters {
                    batch.matmul_weights(&dims, (&x, 0), (&w, off), (&c, 0), format).unwrap();
                }
                let t = Instant::now();
                batch.submit();
                ctx.read(&c, 0, &mut [0.0]).unwrap();
                t.elapsed().as_secs_f64() * 1e3 / iters as f64
            };
            run(5);
            let ms = run(30);
            println!("{:>4} m = {m:>3}: {ms:>7.3} ms ({:>6.3} ms per row)", format.name(), ms / m as f64);
        }
    }
}
