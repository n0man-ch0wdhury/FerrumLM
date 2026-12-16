//! Measures GPU matmul throughput: host round trip (upload + compute + readback) versus
//! device-resident compute only.
//!
//! `cargo run --release -p ferrum-gpu --example matmul_bench`

use std::time::Instant;

use ferrum_gpu::{GpuContext, Kernels, MatmulDims};

fn main() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return;
        }
    };
    println!("device: {}", ctx.description());
    // The last four are the two backward products of a layer (1024 rows, 512 → 1536 values) and of an
    // output head (512 → 20480): G · Wᵀ and Aᵀ · G.
    for &(m, k, n, a_trans, b_trans) in &[
        (512, 384, 1024, false, false),
        (1024, 1024, 1024, false, false),
        (2048, 512, 8192, false, false),
        (1, 384, 8192, false, false),
        (1, 1024, 384, false, false),
        (1024, 1536, 512, false, true),
        (512, 1024, 1536, true, false),
        (1024, 20480, 512, false, true),
        (512, 1024, 20480, true, false),
    ] {
        let a: Vec<f32> = (0..m * k).map(|i| (i % 7) as f32 * 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i % 5) as f32 * 0.1).collect();
        let mut c = vec![0.0; m * n];
        let dims = MatmulDims::single(m, k, n, a_trans, b_trans, false);
        let flops = 2.0 * (m * k * n) as f64;

        ctx.matmul(&dims, &a, &b, &mut c).unwrap();
        let iters = 10;
        let t = Instant::now();
        for _ in 0..iters {
            ctx.matmul(&dims, &a, &b, &mut c).unwrap();
        }
        let host = t.elapsed().as_secs_f64() / iters as f64;

        let (ab, bb, cb) = (ctx.upload(&a, "a").unwrap(), ctx.upload(&b, "b").unwrap(), ctx.zeros(m * n, "c").unwrap());
        let mut one = [0.0f32];
        let t = Instant::now();
        let mut batch = ctx.batch();
        for _ in 0..iters {
            batch.matmul(&dims, (&ab, 0), (&bb, 0), (&cb, 0)).unwrap();
        }
        batch.submit();
        ctx.read(&cb, 0, &mut one).unwrap();
        let resident = t.elapsed().as_secs_f64() / iters as f64;
        println!(
            "{m:>5}x{k:>5}x{n:>5}{}: round trip {:>8.3} ms ({:>6.1} GFLOP/s) | resident {:>8.3} ms ({:>6.1} GFLOP/s)",
            if a_trans {
                " Aᵀ"
            } else if b_trans {
                " Bᵀ"
            } else {
                "   "
            },
            host * 1e3,
            flops / host / 1e9,
            resident * 1e3,
            flops / resident / 1e9
        );
    }
}
