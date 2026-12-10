// Transformer inference kernels. Every entry point takes the same uniform block of eight
// u32 values whose meaning is documented per kernel; element offsets let one large buffer
// (e.g. all weights) serve many tensors. f32 parameters are passed as raw bits.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

// ----------------------------------------------------------------------------------------
// gemv: C[c_off + j] (+)= Σ_q X[x_off + q] · B[b_off + q·n + j]
// p0 = k, p1 = n, p2 = x_off, p3 = b_off, p4 = c_off, p5 = accumulate
// Workgroup (16, 16): 16 output columns per workgroup, the k loop split 16 ways and reduced
// in shared memory. Narrow outputs (d_model) still launch enough workgroups to fill the GPU.
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> gv_x: array<f32>;
@group(0) @binding(2) var<storage, read> gv_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> gv_c: array<f32>;

var<workgroup> gv_part: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = wg.x * 16u + lid.x;
    var s = 0.0;
    if (j < p.p1) {
        for (var q = lid.y; q < p.p0; q += 16u) {
            s += gv_x[p.p2 + q] * gv_b[p.p3 + q * p.p1 + j];
        }
    }
    gv_part[lid.y * 16u + lid.x] = s;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride = stride / 2u) {
        if (lid.y < stride) {
            gv_part[lid.y * 16u + lid.x] += gv_part[(lid.y + stride) * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (lid.y == 0u && j < p.p1) {
        let idx = p.p4 + j;
        if (p.p5 == 1u) {
            gv_c[idx] = gv_c[idx] + gv_part[lid.x];
        } else {
            gv_c[idx] = gv_part[lid.x];
        }
    }
}

// ----------------------------------------------------------------------------------------
// gemv_f16: gemv whose B holds f16 weights packed two per u32 (element i is half i & 1 of
// word i >> 1). Same parameters and layout as gemv; the arithmetic stays in f32. Adjacent
// invocations read adjacent halves, so each weight row costs half the memory traffic.
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> gh_x: array<f32>;
@group(0) @binding(2) var<storage, read> gh_b: array<u32>;
@group(0) @binding(3) var<storage, read_write> gh_c: array<f32>;

var<workgroup> gh_part: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemv_f16(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let j = wg.x * 16u + lid.x;
    var s = 0.0;
    if (j < p.p1) {
        for (var q = lid.y; q < p.p0; q += 16u) {
            let i = p.p3 + q * p.p1 + j;
            s += gh_x[p.p2 + q] * unpack2x16float(gh_b[i >> 1u])[i & 1u];
        }
    }
    gh_part[lid.y * 16u + lid.x] = s;
    workgroupBarrier();
    for (var stride = 8u; stride > 0u; stride = stride / 2u) {
        if (lid.y < stride) {
            gh_part[lid.y * 16u + lid.x] += gh_part[(lid.y + stride) * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (lid.y == 0u && j < p.p1) {
        let idx = p.p4 + j;
        if (p.p5 == 1u) {
            gh_c[idx] = gh_c[idx] + gh_part[lid.x];
        } else {
            gh_c[idx] = gh_part[lid.x];
        }
    }
}

// ----------------------------------------------------------------------------------------
// rms_norm: OUT[row] = X[row] / sqrt(mean(X[row]²) + eps) ⊙ W, one workgroup per row.
// p0 = rows, p1 = d, p2 = x_off, p3 = w_off, p4 = out_off, p5 = bits(eps)
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> rn_x: array<f32>;
@group(0) @binding(2) var<storage, read> rn_w: array<f32>;
@group(0) @binding(3) var<storage, read_write> rn_out: array<f32>;

var<workgroup> rn_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let d = p.p1;
    let base = p.p2 + wg.x * d;
    var s = 0.0;
    for (var i = li; i < d; i += 256u) {
        let v = rn_x[base + i];
        s += v * v;
    }
    rn_red[li] = s;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            rn_red[li] += rn_red[li + stride];
        }
        workgroupBarrier();
    }
    let r = inverseSqrt(rn_red[0] / f32(d) + bitcast<f32>(p.p5));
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
// attention: causal GQA over the KV-cache. Workgroup (h, t) handles query head h of new
// token t (absolute position start_pos + t) against cache rows 0..=start_pos + t.
// p0 = start_pos, p1 = n_q_heads, p2 = n_kv_heads, p3 = d_head, p4 = k_off, p5 = v_off,
// p6 = bits(1/sqrt(d_head))
// Q: [n, H_q, d_head]; K/V caches: [T_max, H_kv, d_head]; OUT: [n, H_q, d_head]
// ----------------------------------------------------------------------------------------

const MAX_CTX: u32 = 2048u;

@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<f32>;
@group(0) @binding(3) var<storage, read> at_v: array<f32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;

var<workgroup> at_scores: array<f32, 2048>;
var<workgroup> at_red: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = wg.y;
    let hq = p.p1;
    let dh = p.p3;
    let kvd = p.p2 * dh;
    let kh = h / (hq / p.p2);
    let len = min(p.p0 + t + 1u, MAX_CTX);
    let q_base = (t * hq + h) * dh;
    let scale = bitcast<f32>(p.p6);

    for (var s = li; s < len; s += 256u) {
        let k_base = p.p4 + s * kvd + kh * dh;
        var dot = 0.0;
        for (var d = 0u; d < dh; d++) {
            dot += at_q[q_base + d] * at_k[k_base + d];
        }
        at_scores[s] = dot * scale;
    }
    workgroupBarrier();

    var m = -3.0e38;
    for (var s = li; s < len; s += 256u) {
        m = max(m, at_scores[s]);
    }
    at_red[li] = m;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            at_red[li] = max(at_red[li], at_red[li + stride]);
        }
        workgroupBarrier();
    }
    let mx = at_red[0];
    workgroupBarrier();

    var sum = 0.0;
    for (var s = li; s < len; s += 256u) {
        let e = exp(at_scores[s] - mx);
        at_scores[s] = e;
        sum += e;
    }
    at_red[li] = sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (li < stride) {
            at_red[li] += at_red[li + stride];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / at_red[0];

    for (var d = li; d < dh; d += 256u) {
        var acc = 0.0;
        for (var s = 0u; s < len; s++) {
            acc += at_scores[s] * at_v[p.p5 + s * kvd + kh * dh + d];
        }
        at_out[q_base + d] = acc * inv;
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
// embed: OUT[out_off + t·d + i] = T[table_off + IDS[t]·d + i]
// p0 = n·d, p1 = d, p2 = table_off, p3 = out_off
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> em_ids: array<u32>;
@group(0) @binding(2) var<storage, read> em_table: array<f32>;
@group(0) @binding(3) var<storage, read_write> em_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.p0) {
        return;
    }
    let t = idx / p.p1;
    let i = idx % p.p1;
    em_out[p.p3 + idx] = em_table[p.p2 + em_ids[t] * p.p1 + i];
}
