// Fused single-token (decode) kernels. Each replaces several dispatches of the general
// kernels in transformer.wgsl:
//
//   norm_qkv_rope : RMSNorm → Q, K, V projections → RoPE on Q and K → K/V into the cache
//   norm_swiglu   : RMSNorm → gate and up projections → silu(gate) · up
//
// RMSNorm is folded into the product: Σ_q (x_q · r · γ_q) W_qj = r · Σ_q (x_q γ_q) W_qj, so
// the reciprocal RMS `r` is reduced alongside the products and applied once at the end.
//
// Every invocation computes an adjacent pair of output columns: RoPE rotates pairs, and with
// f16 weights a pair is exactly one packed word. Projection matrices are row-major [k, n]
// in the projection buffer `wp`, at even element offsets with even widths.
//
// ferrum-gpu builds this module twice: as written (f32 weights) and with the two marked
// lines replaced by packed-f16 versions.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
    p8: u32, p9: u32, p10: u32, p11: u32,
    p12: u32, p13: u32, p14: u32, p15: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> x: array<f32>;
// Norm weights and RoPE tables (always f32).
@group(0) @binding(2) var<storage, read> wf: array<f32>;
@group(0) @binding(3) var<storage, read> wp: array<f32>; // FERRUM_WP_BINDING

// Elements i and i + 1 (i even) of the projection buffer.
fn load_w2(i: u32) -> vec2<f32> { return vec2<f32>(wp[i], wp[i + 1u]); } // FERRUM_LOAD_W2

var<workgroup> part0: array<f32, 256>;
var<workgroup> part1: array<f32, 256>;
var<workgroup> part2: array<f32, 256>;
var<workgroup> part3: array<f32, 256>;
var<workgroup> sumsq: array<f32, 256>;

// Sum of x² over the row of width d, reduced across the whole workgroup into sumsq[0].
fn reduce_sumsq(li: u32, d: u32) {
    var s = 0.0;
    for (var q = li; q < d; q += 256u) {
        let v = x[q];
        s += v * v;
    }
    sumsq[li] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            sumsq[li] += sumsq[li + stride];
        }
        workgroupBarrier();
    }
}

// ----------------------------------------------------------------------------------------
// norm_qkv_rope: columns 0..qd go to Q, qd..qd+kvd to the K cache row, the rest to the V
// cache row. Workgroup (16, 16): 16 column pairs, the k loop split 16 ways.
// p0 = d, p1 = qd, p2 = kvd, p3 = d_head, p5 = norm_off, p6 = wq_off, p7 = wk_off,
// p8 = wv_off, p9 = bits(eps), p10 = k_row_off, p11 = v_row_off, p12 = cos_off,
// p13 = sin_off, p14 = pos
// ----------------------------------------------------------------------------------------

@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_cache: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn norm_qkv_rope(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
                 @builtin(local_invocation_index) li: u32) {
    let d = p.p0;
    let qd = p.p1;
    let kvd = p.p2;
    let pairs = (qd + 2u * kvd) / 2u;
    let pair = wg.x * 16u + lid.x;
    let c = 2u * pair;

    var w_off = p.p6;
    var width = qd;
    var col = c;
    if (c >= qd + kvd) {
        w_off = p.p8;
        width = kvd;
        col = c - qd - kvd;
    } else if (c >= qd) {
        w_off = p.p7;
        width = kvd;
        col = c - qd;
    }

    var s = vec2<f32>(0.0);
    if (pair < pairs) {
        for (var q = lid.y; q < d; q += 16u) {
            s += (x[q] * wf[p.p5 + q]) * load_w2(w_off + q * width + col);
        }
    }
    part0[li] = s.x;
    part1[li] = s.y;
    reduce_sumsq(li, d);
    for (var stride = 8u; stride > 0u; stride = stride / 2u) {
        if (lid.y < stride) {
            part0[li] += part0[li + stride * 16u];
            part1[li] += part1[li + stride * 16u];
        }
        workgroupBarrier();
    }
    if (lid.y != 0u || pair >= pairs) {
        return;
    }
    let r = inverseSqrt(sumsq[0] / f32(d) + bitcast<f32>(p.p9));
    var a = part0[lid.x] * r;
    var b = part1[lid.x] * r;
    if (c < qd + kvd) {
        // RoPE: rotate (a, b) = elements (2i, 2i + 1) of a head by angle pos · θ_i.
        let half = p.p3 / 2u;
        let i = (col % p.p3) / 2u;
        let t = p.p14 * half + i;
        let cs = wf[p.p12 + t];
        let sn = wf[p.p13 + t];
        let ra = a * cs - b * sn;
        let rb = a * sn + b * cs;
        a = ra;
        b = rb;
    }
    if (c < qd) {
        q_out[col] = a;
        q_out[col + 1u] = b;
    } else if (c < qd + kvd) {
        k_cache[p.p10 + col] = a;
        k_cache[p.p10 + col + 1u] = b;
    } else {
        v_cache[p.p11 + col] = a;
        v_cache[p.p11 + col + 1u] = b;
    }
}

// ----------------------------------------------------------------------------------------
// norm_swiglu: OUT[j] = silu(r · Σ x̂ W_gate[:, j]) · (r · Σ x̂ W_up[:, j]), x̂ = x ⊙ γ.
// Workgroup (16, 16): 16 column pairs, the k loop split 16 ways.
// p0 = d, p1 = f, p2 = norm_off, p3 = w_gate_off, p4 = w_up_off, p5 = bits(eps)
// ----------------------------------------------------------------------------------------

@group(0) @binding(4) var<storage, read_write> sw_out: array<f32>;

fn silu(v: f32) -> f32 {
    return v / (1.0 + exp(-v));
}

@compute @workgroup_size(16, 16, 1)
fn norm_swiglu(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>,
               @builtin(local_invocation_index) li: u32) {
    let d = p.p0;
    let f = p.p1;
    let pair = wg.x * 16u + lid.x;
    let j = 2u * pair;

    var g = vec2<f32>(0.0);
    var u = vec2<f32>(0.0);
    if (j < f) {
        for (var q = lid.y; q < d; q += 16u) {
            let xv = x[q] * wf[p.p2 + q];
            g += xv * load_w2(p.p3 + q * f + j);
            u += xv * load_w2(p.p4 + q * f + j);
        }
    }
    part0[li] = g.x;
    part1[li] = g.y;
    part2[li] = u.x;
    part3[li] = u.y;
    reduce_sumsq(li, d);
    for (var stride = 8u; stride > 0u; stride = stride / 2u) {
        if (lid.y < stride) {
            part0[li] += part0[li + stride * 16u];
            part1[li] += part1[li + stride * 16u];
            part2[li] += part2[li + stride * 16u];
            part3[li] += part3[li + stride * 16u];
        }
        workgroupBarrier();
    }
    if (lid.y != 0u || j >= f) {
        return;
    }
    let r = inverseSqrt(sumsq[0] / f32(d) + bitcast<f32>(p.p5));
    sw_out[j] = silu(part0[lid.x] * r) * (part2[lid.x] * r);
    sw_out[j + 1u] = silu(part1[lid.x] * r) * (part3[lid.x] * r);
}
