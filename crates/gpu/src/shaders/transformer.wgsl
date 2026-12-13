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
    if (gid.x < p.p0) {
        rotate(gid.x, p.p3 + gid.x / p.p2 / p.p1);
    }
}

// rope_rows: the same with token t at position rp_rows[t].x. p3 is unused.
@group(0) @binding(3) var<storage, read> rp_rows: array<vec2<u32>>;

@compute @workgroup_size(256, 1, 1)
fn rope_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < p.p0) {
        rotate(gid.x, rp_rows[gid.x / p.p2 / p.p1].x);
    }
}

// Rotates pair idx, of a token at position pos.
fn rotate(idx: u32, pos: u32) {
    let half = p.p2;
    let i = idx % half;
    let row = idx / half;
    let table = pos * half + i;
    let c = rp_t[p.p5 + table];
    let s = rp_t[p.p6 + table];
    let base = p.p4 + row * 2u * half + 2u * i;
    let a = rp_x[base];
    let b = rp_x[base + 1u];
    rp_x[base] = a * c - b * s;
    rp_x[base + 1u] = a * s + b * c;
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
