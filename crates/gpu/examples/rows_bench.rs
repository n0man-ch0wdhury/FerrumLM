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
    // Weight shapes of Qwen2.5 0.5B, SmolLM2 360M, and Llama 3.2 1B and SmolLM2 1.7B: up, down,
    // attention.
    for (k, n) in
        [(896, 4864), (4864, 896), (960, 2560), (960, 960), (960, 320), (2048, 8192), (8192, 2048), (2048, 2048)]
    {
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.1).collect();
        for format in WeightFormat::ALL {
            let mut words = Vec::new();
            let off = format.encode(&b, k, n, &mut words);
            let w = ctx.upload_u32(&words, "w").unwrap();
            print!("{k} x {n} {:>5}, ms for m rows:", format.name());
            for m in [1, 4, 8, 16, 17, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 65, 80, 96, 112, 128] {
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
                let mut ms = [run(10), run(10), run(10)];
                ms.sort_by(f64::total_cmp);
                print!("  {m}: {:.2}", ms[1]);
            }
            println!();
        }
    }
}
