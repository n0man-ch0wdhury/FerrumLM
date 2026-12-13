//! Measures attention over the KV-cache with Llama 3.2 1B's heads (32 query, 8 KV, 64 wide),
//! for passes of `n` new tokens that end at a given context length.
//!
//! `cargo run --release -p ferrum-gpu --example attention_bench`

use std::time::Instant;

use ferrum_gpu::{GpuContext, Kernels, KvFormat};

fn main() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => return eprintln!("{e}"),
    };
    println!("device: {}", ctx.description());
    let (hq, hkv, dh) = (32, 8, 64);
    for kv in KvFormat::ALL {
        for len in [512, 4096] {
            let words = len * kv.row_words(hkv * dh);
            let (k, v) = (ctx.zeros(words, "k").unwrap(), ctx.zeros(words, "v").unwrap());
            for n in [1, 2, 4, 8, 16, 32, 64, 512] {
                let q = ctx.upload(&vec![0.5; n * hq * dh], "q").unwrap();
                let out = ctx.zeros(n * hq * dh, "out").unwrap();
                let run = |iters: usize| {
                    let mut batch = ctx.batch();
                    for _ in 0..iters {
                        batch.attention(&q, (&k, 0), (&v, 0), &out, n, len - n, hq, hkv, dh, kv).unwrap();
                    }
                    let t = Instant::now();
                    batch.submit();
                    ctx.read(&out, 0, &mut [0.0]).unwrap();
                    t.elapsed().as_secs_f64() * 1e3 / iters as f64
                };
                run(2);
                let ms = run(if n > 64 { 4 } else { 20 });
                println!(
                    "{:>4} context {len:>4} n = {n:>3}: {ms:>8.3} ms ({:>6.3} ms per token)",
                    kv.name(),
                    ms / n as f64
                );
            }
        }
    }
}
