//! Measures attention over the KV-cache with Llama 3.2 1B's heads (32 query, 8 KV, 64 wide),
//! for passes of `n` new tokens that end at a given context length.
//!
//! `cargo run --release -p ferrum-gpu --example attention_bench`

use std::time::Instant;

use ferrum_gpu::{kv_token, GpuContext, Kernels, KvFormat, KvMap, KV_PAGE};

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
                let tokens: Vec<u32> = (len - n..len).flat_map(|pos| kv_token(pos, pos, 0)).collect();
                let tokens = ctx.upload_u32(&tokens, "tokens").unwrap();
                let pages: Vec<u32> = (0..len.div_ceil(KV_PAGE) as u32).collect();
                let pages = ctx.upload_u32(&pages, "pages").unwrap();
                let map = KvMap { tokens: &tokens, pages: &pages };
                let run = |iters: usize| {
                    let mut batch = ctx.batch();
                    for _ in 0..iters {
                        batch.attention(&q, &k, &v, 0, &out, n, true, hq, hkv, dh, kv, map).unwrap();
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
