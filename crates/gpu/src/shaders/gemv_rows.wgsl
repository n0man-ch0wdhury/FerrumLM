// gemv_rows: C[i, j] (+)= Σ_q X[i, q] · W[q, j] for a few rows i, with the [k, n] weight
// matrix W at b_off (in the format's offset units, see ferrum-gpu's weights.rs).
// p0 = k, p1 = n, p2 = x_off, p3 = b_off, p4 = c_off, p5 = accumulate, p6 = m
//
// gemv.wgsl for RT rows of X at once: a workgroup owns CT · 8 output columns of RT rows, and
// reads each weight once for all of them. The tiled matmul would do the work of 64 rows
// however few there are, and separate GEMVs would read W once per row.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gr_x: array<f32>;
@group(0) @binding(2) var<storage, read> wp: array<f32>; // FERRUM_W_BINDING
@group(0) @binding(3) var<storage, read_write> gr_c: array<f32>;

// FERRUM_W_LOADERS

// Must match GEMV_COLS (= CT · 8) and GEMV_ROWS (= RT) in ferrum-gpu.
const CT: u32 = 4u;
const KS: u32 = 64u; // 256 / CT
const RT: u32 = 4u;

var<workgroup> part_lo: array<vec4<f32>, 256>;
var<workgroup> part_hi: array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn gemv_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let k = p.p0;
    let n = p.p1;
    let ks = li / CT;
    let c0 = (wg.x * CT + li % CT) * 8u;
    let row0 = wg.y * RT;
    // Rows past the end repeat the last one, and are not written.
    let x0 = p.p2 + row0 * k;
    let x1 = p.p2 + min(row0 + 1u, p.p6 - 1u) * k;
    let x2 = p.p2 + min(row0 + 2u, p.p6 - 1u) * k;
    let x3 = p.p2 + min(row0 + 3u, p.p6 - 1u) * k;
    let rows = (k + KS - 1u) / KS;
    let r0 = min(ks * rows, k);
    let r1 = min(r0 + rows, k);
    // One pair per row of X: named, as indexing an array here would leave the registers.
    var lo0 = vec4<f32>(0.0);
    var hi0 = vec4<f32>(0.0);
    var lo1 = vec4<f32>(0.0);
    var hi1 = vec4<f32>(0.0);
    var lo2 = vec4<f32>(0.0);
    var hi2 = vec4<f32>(0.0);
    var lo3 = vec4<f32>(0.0);
    var hi3 = vec4<f32>(0.0);
    if (c0 < n) {
        let fast = w8_fast(c0, n);
        var g = 0xffffffffu;
        var s = W8(vec4<f32>(0.0), vec4<f32>(0.0));
        for (var r = r0; r < r1; r++) {
            var wl = vec4<f32>(0.0);
            var wh = vec4<f32>(0.0);
            if (fast) {
                if (r / W_GROUP != g) {
                    g = r / W_GROUP;
                    s = w8_scale(p.p3, g, c0, n, k);
                }
                let w = w8_raw(p.p3, r, c0, n);
                wl = w.lo * s.lo;
                wh = w.hi * s.hi;
            } else {
                for (var i = 0u; i < 4u; i++) {
                    if (c0 + i < n) {
                        wl[i] = load_w(p.p3, r, c0 + i, n, k);
                    }
                    if (c0 + 4u + i < n) {
                        wh[i] = load_w(p.p3, r, c0 + 4u + i, n, k);
                    }
                }
            }
            let v0 = gr_x[x0 + r];
            let v1 = gr_x[x1 + r];
            let v2 = gr_x[x2 + r];
            let v3 = gr_x[x3 + r];
            lo0 += v0 * wl;
            hi0 += v0 * wh;
            lo1 += v1 * wl;
            hi1 += v1 * wh;
            lo2 += v2 * wl;
            hi2 += v2 * wh;
            lo3 += v3 * wl;
            hi3 += v3 * wh;
        }
    }
    finish(li, c0, row0, lo0, hi0);
    finish(li, c0, row0 + 1u, lo1, hi1);
    finish(li, c0, row0 + 2u, lo2, hi2);
    finish(li, c0, row0 + 3u, lo3, hi3);
}

// Reduces the KS partial sums of one row in shared memory and writes its eight columns.
fn finish(li: u32, c0: u32, row: u32, lo: vec4<f32>, hi: vec4<f32>) {
    let ks = li / CT;
    part_lo[li] = lo;
    part_hi[li] = hi;
    workgroupBarrier();
    for (var stride = KS / 2u; stride > 0u; stride = stride / 2u) {
        if (ks < stride) {
            part_lo[li] += part_lo[li + stride * CT];
            part_hi[li] += part_hi[li + stride * CT];
        }
        workgroupBarrier();
    }
    if (ks == 0u && row < p.p6) {
        let out = array<vec4<f32>, 2>(part_lo[li], part_hi[li]);
        for (var i = 0u; i < 8u; i++) {
            let j = c0 + i;
            if (j < p.p1) {
                let v = out[i / 4u][i % 4u];
                let idx = p.p4 + row * p.p1 + j;
                if (p.p5 == 1u) {
                    gr_c[idx] = gr_c[idx] + v;
                } else {
                    gr_c[idx] = v;
                }
            }
        }
    }
    workgroupBarrier();
}
