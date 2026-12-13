// Fused single-token (decode) kernels. Each replaces several dispatches of the general
// kernels in transformer.wgsl:
//
//   norm_qkv_rope : RMSNorm → Q, K, V projections → RoPE on Q and K → K/V into the cache
//   norm_swiglu   : RMSNorm → gate and up projections → silu(gate) · up
//
// RMSNorm is folded into the product: Σ_q (x_q · r · γ_q) W_qj = r · Σ_q (x_q γ_q) W_qj, so
// the reciprocal RMS `r` is reduced alongside the products and applied once at the end.
//
// Projection matrices are row-major [k, n] in the projection buffer `wp`, with widths that
// are multiples of 8 (and even offsets for f16).
//
// ferrum-gpu builds this module once per weight format (see weights.rs).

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
@group(0) @binding(3) var<storage, read> wp: array<f32>; // FERRUM_W_BINDING

// The weight loaders (w8_raw, w8_scale, ...) for the buffer's format; see weights.rs.
// FERRUM_W_LOADERS

// Each workgroup computes CT · 8 output columns: CT column threads own 8 adjacent columns
// each (one 4-bit word, two 8-bit words) and the d input rows are split KS ways into
// contiguous runs, so a thread reloads its scales only when it enters the next quantization
// group. Widths are multiples of 8, so a thread's columns never straddle two matrices.
const CT: u32 = 4u;
const KS: u32 = 64u; // 256 / CT

var<workgroup> part_lo: array<vec4<f32>, 256>;
var<workgroup> part_hi: array<vec4<f32>, 256>;

// Sum of x² over the row of width d, reduced across the whole workgroup (wg_sum comes from
// the reduction prelude, reduce.wgsl or reduce_subgroup.wgsl).
fn sum_sq(lane: Lane, d: u32) -> f32 {
    var s = 0.0;
    for (var q = lane.li; q < d; q += 256u) {
        let v = x[q];
        s += v * v;
    }
    return wg_sum(s, lane);
}

// Σ_r x̂_r · W[r, c0..c0 + 8] over this thread's run of rows, with x̂ = x ⊙ γ (γ at norm_off
// in wf) and W the [d, n] matrix at w_off.
fn dot8(li: u32, w_off: u32, c0: u32, n: u32, d: u32, norm_off: u32) -> W8 {
    let rows = (d + KS - 1u) / KS;
    let r0 = min((li / CT) * rows, d);
    let r1 = min(r0 + rows, d);
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    var g = 0xffffffffu;
    var s = W8(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var r = r0; r < r1; r++) {
        if (r / W_GROUP != g) {
            g = r / W_GROUP;
            s = w8_scale(w_off, g, c0, n, d);
        }
        let w = w8_raw(w_off, r, c0, n);
        let xv = x[r] * wf[norm_off + r];
        lo += xv * (w.lo * s.lo);
        hi += xv * (w.hi * s.hi);
    }
    return W8(lo, hi);
}

// Sums the KS partial results of each column thread; the totals are valid in the threads
// with li < CT. Every invocation must call it (it contains barriers).
fn reduce8(v: W8, li: u32) -> W8 {
    part_lo[li] = v.lo;
    part_hi[li] = v.hi;
    workgroupBarrier();
    for (var stride = KS / 2u; stride > 0u; stride = stride / 2u) {
        if (li / CT < stride) {
            part_lo[li] += part_lo[li + stride * CT];
            part_hi[li] += part_hi[li + stride * CT];
        }
        workgroupBarrier();
    }
    return W8(part_lo[li], part_hi[li]);
}

// ----------------------------------------------------------------------------------------
// norm_qkv_rope: columns 0..qd go to Q, qd..qd+kvd to the K cache row, the rest to the V
// cache row.
// p0 = d, p1 = qd, p2 = kvd, p3 = d_head, p4 = bias_off, p5 = norm_off, p6 = wq_off,
// p7 = wk_off, p8 = wv_off, p9 = bits(eps), p10 = k_row_off, p11 = v_row_off,
// p12 = cos_off, p13 = sin_off, p14 = pos, p15 = 1 if the projections have biases (the
// concatenated [qd + 2·kvd] Q, K and V biases at bias_off in wf), else 0
// ----------------------------------------------------------------------------------------

@group(0) @binding(4) var<storage, read_write> q_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(6) var<storage, read_write> v_cache: array<f32>;

// RoPE: rotates (a, b) = elements (col, col + 1), col even, of a head by angle pos · θ_i.
fn rope_pair(a: f32, b: f32, col: u32) -> vec2<f32> {
    let half = p.p3 / 2u;
    let i = (col % p.p3) / 2u;
    let t = p.p14 * half + i;
    let cs = wf[p.p12 + t];
    let sn = wf[p.p13 + t];
    return vec2<f32>(a * cs - b * sn, a * sn + b * cs);
}

@compute @workgroup_size(256, 1, 1)
fn norm_qkv_rope(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let li = lane.li;
    let d = p.p0;
    let qd = p.p1;
    let kvd = p.p2;
    let c = (wg.x * CT + li % CT) * 8u;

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

    var acc = W8(vec4<f32>(0.0), vec4<f32>(0.0));
    let in_range = c < qd + 2u * kvd;
    if (in_range) {
        acc = dot8(li, w_off, col, width, d, p.p5);
    }
    let ss = sum_sq(lane, d);
    let tot = reduce8(acc, li);
    if (li >= CT || !in_range) {
        return;
    }
    let r = inverseSqrt(ss / f32(d) + bitcast<f32>(p.p9));
    var lo = tot.lo * r;
    var hi = tot.hi * r;
    if (p.p15 != 0u) {
        let b = p.p4 + c;
        lo += vec4<f32>(wf[b], wf[b + 1u], wf[b + 2u], wf[b + 3u]);
        hi += vec4<f32>(wf[b + 4u], wf[b + 5u], wf[b + 6u], wf[b + 7u]);
    }
    if (c < qd + kvd) {
        lo = vec4<f32>(rope_pair(lo.x, lo.y, col), rope_pair(lo.z, lo.w, col + 2u));
        hi = vec4<f32>(rope_pair(hi.x, hi.y, col + 4u), rope_pair(hi.z, hi.w, col + 6u));
    }
    for (var i = 0u; i < 4u; i++) {
        if (c < qd) {
            q_out[col + i] = lo[i];
            q_out[col + 4u + i] = hi[i];
        } else if (c < qd + kvd) {
            k_cache[p.p10 + col + i] = lo[i];
            k_cache[p.p10 + col + 4u + i] = hi[i];
        } else {
            v_cache[p.p11 + col + i] = lo[i];
            v_cache[p.p11 + col + 4u + i] = hi[i];
        }
    }
}

// ----------------------------------------------------------------------------------------
// norm_swiglu: OUT[j] = silu(r · Σ x̂ W_gate[:, j]) · (r · Σ x̂ W_up[:, j]), x̂ = x ⊙ γ.
// p0 = d, p1 = f, p2 = norm_off, p3 = w_gate_off, p4 = w_up_off, p5 = bits(eps)
// ----------------------------------------------------------------------------------------

@group(0) @binding(4) var<storage, read_write> sw_out: array<f32>;

fn silu(v: vec4<f32>) -> vec4<f32> {
    return v / (1.0 + exp(-v));
}

@compute @workgroup_size(256, 1, 1)
fn norm_swiglu(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let li = lane.li;
    let d = p.p0;
    let f = p.p1;
    let j = (wg.x * CT + li % CT) * 8u;

    var g = W8(vec4<f32>(0.0), vec4<f32>(0.0));
    var u = W8(vec4<f32>(0.0), vec4<f32>(0.0));
    if (j < f) {
        g = dot8(li, p.p3, j, f, d, p.p2);
        u = dot8(li, p.p4, j, f, d, p.p2);
    }
    let ss = sum_sq(lane, d);
    let gate = reduce8(g, li);
    let up = reduce8(u, li);
    if (li >= CT || j >= f) {
        return;
    }
    let r = inverseSqrt(ss / f32(d) + bitcast<f32>(p.p5));
    let lo = silu(gate.lo * r) * (up.lo * r);
    let hi = silu(gate.hi * r) * (up.hi * r);
    for (var i = 0u; i < 4u; i++) {
        sw_out[j + i] = lo[i];
        sw_out[j + 4u + i] = hi[i];
    }
}
