// Transformer inference kernels. Every entry point takes the same uniform block of eight
// u32 values whose meaning is documented per kernel; element offsets let one large buffer
// (e.g. all weights) serve many tensors. f32 parameters are passed as raw bits.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

// ----------------------------------------------------------------------------------------
// rms_norm: OUT[row] = X[row] / sqrt(mean(X[row]²) + eps) ⊙ W, one workgroup per row.
// p0 = rows, p1 = d, p2 = x_off, p3 = w_off, p4 = out_off, p5 = bits(eps)
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> rn_x: array<f32>;
@group(0) @binding(2) var<storage, read> rn_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rn_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let li = lane.li;
    let d = p.p1;
    let base = p.p2 + wg.x * d;
    var s = 0.0;
    for (var i = li; i < d; i += 256u) {
        let v = rn_x[base + i];
        s += v * v;
    }
    let r = inverseSqrt(wg_sum(s, lane) / f32(d) + bitcast<f32>(p.p5));
    let out_base = p.p4 + wg.x * d;
    for (var i = li; i < d; i += 256u) {
        rn_out[out_base + i] = rn_x[base + i] * r * rn_w[p.p3 + i];
    }
}

// ----------------------------------------------------------------------------------------
// rope: rotates pairs (x_2i, x_2i+1) of X laid out [n, heads, 2·half] in place.
// p0 = n·heads·half (pair count), p1 = heads, p2 = half, p3 = start_pos,
// p4 = x_off, p5 = cos_off, p6 = sin_off (tables [max_seq, half] inside T)
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> rp_x: array<f32>;
@group(0) @binding(2) var<storage, read> rp_t: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.p0) {
        return;
    }
    let half = p.p2;
    let i = idx % half;
    let row = idx / half;
    let t = row / p.p1;
    let table = (p.p3 + t) * half + i;
    let c = rp_t[p.p5 + table];
    let s = rp_t[p.p6 + table];
    let base = p.p4 + row * 2u * half + 2u * i;
    let a = rp_x[base];
    let b = rp_x[base + 1u];
    rp_x[base] = a * c - b * s;
    rp_x[base + 1u] = a * s + b * c;
}

// ----------------------------------------------------------------------------------------
// attention: causal GQA over the KV-cache, any context length. Workgroup (h, t) handles
// query head h of new token t (absolute position start_pos + t) against cache rows
// 0..=start_pos + t, in tiles of 256 keys with an online softmax (as in FlashAttention):
// a running max m and sum l, the output rescaled by exp(m_old - m_new) whenever m grows,
// so no score array the length of the context is ever stored. Lane d accumulates output
// dimension d, hence d_head <= 256.
// p0 = start_pos, p1 = n_q_heads, p2 = n_kv_heads, p3 = d_head, p4 = k_off, p5 = v_off,
// p6 = bits(1/sqrt(d_head))
// Q: [n, H_q, d_head]; K/V caches: [T_max, H_kv, d_head]; OUT: [n, H_q, d_head]
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<f32>;
@group(0) @binding(3) var<storage, read> at_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;

const AT_TILE: u32 = 256u;
var<workgroup> at_scores: array<f32, 256>;
var<workgroup> at_qs: array<f32, 256>;
@compute @workgroup_size(256, 1, 1)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let li = lane.li;
    let h = wg.x;
    let t = wg.y;
    let hq = p.p1;
    let dh = p.p3;
    let kvd = p.p2 * dh;
    let kh = h / (hq / p.p2);
    let len = p.p0 + t + 1u;
    let q_base = (t * hq + h) * dh;
    let scale = bitcast<f32>(p.p6);
    if (li < dh) {
        at_qs[li] = at_q[q_base + li] * scale;
    }
    workgroupBarrier();

    var m = -3.0e38;
    var l = 0.0;
    var acc = 0.0;
    for (var s0 = 0u; s0 < len; s0 += AT_TILE) {
        let s = s0 + li;
        var score = -3.0e38;
        if (s < len) {
            let k_base = p.p4 + s * kvd + kh * dh;
            var dot = 0.0;
            for (var d = 0u; d < dh; d++) {
                dot += at_qs[d] * at_k[k_base + d];
            }
            score = dot;
        }
        let m_new = max(m, wg_max(score, lane));
        let pr = select(0.0, exp(score - m_new), s < len);
        at_scores[li] = pr;
        let c = exp(m - m_new);
        l = l * c + wg_sum(pr, lane);
        m = m_new;
        if (li < dh) {
            let n_tile = min(AT_TILE, len - s0);
            var a = 0.0;
            for (var j = 0u; j < n_tile; j++) {
                a += at_scores[j] * at_v[p.p5 + (s0 + j) * kvd + kh * dh + li];
            }
            acc = acc * c + a;
        }
        workgroupBarrier();
    }
    if (li < dh) {
        at_out[q_base + li] = acc / l;
    }
}

// ----------------------------------------------------------------------------------------
// silu_mul: A[a_off + i] = silu(A[a_off + i]) · B[b_off + i]        (SwiGLU gating)
// add_assign: A[a_off + i] += B[b_off + i]                           (residual add)
// p0 = len, p1 = a_off, p2 = b_off
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read_write> ew_a: array<f32>;
@group(0) @binding(2) var<storage, read> ew_b: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.p0) {
        return;
    }
    let g = ew_a[p.p1 + i];
    ew_a[p.p1 + i] = g / (1.0 + exp(-g)) * ew_b[p.p2 + i];
}

@compute @workgroup_size(256, 1, 1)
fn add_assign(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.p0) {
        return;
    }
    ew_a[p.p1 + i] = ew_a[p.p1 + i] + ew_b[p.p2 + i];
}

// ----------------------------------------------------------------------------------------
// add_bias: A[a_off + i] += B[b_off + i % width] for i < len    (a bias on every row)
// p0 = len, p1 = a_off, p2 = b_off, p3 = width
// ----------------------------------------------------------------------------------------

@compute @workgroup_size(256, 1, 1)
fn add_bias(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.p0) {
        return;
    }
    ew_a[p.p1 + i] = ew_a[p.p1 + i] + ew_b[p.p2 + i % p.p3];
}
