// Batched, strided SGEMM: C[b] (+)= op(A[b]) · op(B[b]).
//
// The same tiles and register blocks as matmul_weights.wgsl, which explains them. Only the
// loading differs: transposes and batch layouts are expressed through element strides, so every
// value is read on its own. Products without either take that kernel, which is faster.

struct Params {
    m: u32, n: u32, k: u32, accumulate: u32,
    a_off: u32, a_rs: u32, a_cs: u32, a_bs: u32,
    b_off: u32, b_rs: u32, b_cs: u32, b_bs: u32,
    c_off: u32, c_bs: u32, _pad0: u32, _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

// Must match TILE and TILE_COLS in ferrum-gpu.
const BM: u32 = 64u;
const BN: u32 = 128u;
const BK: u32 = 16u;

// The current slice of A, [64 rows][4 groups of 4 of k], and of B, [16 of k][32 groups of 4
// columns].
var<workgroup> left: array<vec4<f32>, 256>;
var<workgroup> right: array<vec4<f32>, 512>;

@compute @workgroup_size(32, 8, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let li = lid.y * 32u + lid.x;
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    // What this lane loads of each slice: 4 of k of a row of A, and 8 columns of a row of B.
    let a_row = row0 + li / 4u;
    let b_col = col0 + (li % 16u) * 8u;
    let a_base = p.a_off + wg.z * p.a_bs + a_row * p.a_rs;
    let b_base = p.b_off + wg.z * p.b_bs;

    // One vector per row: named, as indexing an array here would leave the registers.
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);
    var acc4 = vec4<f32>(0.0);
    var acc5 = vec4<f32>(0.0);
    var acc6 = vec4<f32>(0.0);
    var acc7 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < p.k; k0 += BK) {
        left[li] = load_a(a_base, a_row, k0 + (li % 4u) * 4u);
        let r = k0 + li / 16u;
        right[li * 2u] = load_b(b_base, r, b_col);
        right[li * 2u + 1u] = load_b(b_base, r, b_col + 4u);
        workgroupBarrier();
        for (var g = 0u; g < BK / 4u; g++) {
            let at = g * 128u + lid.x;
            let b0 = right[at];
            let b1 = right[at + 32u];
            let b2 = right[at + 64u];
            let b3 = right[at + 96u];
            let x = lid.y * 32u + g;
            acc0 = add(acc0, left[x], b0, b1, b2, b3);
            acc1 = add(acc1, left[x + 4u], b0, b1, b2, b3);
            acc2 = add(acc2, left[x + 8u], b0, b1, b2, b3);
            acc3 = add(acc3, left[x + 12u], b0, b1, b2, b3);
            acc4 = add(acc4, left[x + 16u], b0, b1, b2, b3);
            acc5 = add(acc5, left[x + 20u], b0, b1, b2, b3);
            acc6 = add(acc6, left[x + 24u], b0, b1, b2, b3);
            acc7 = add(acc7, left[x + 28u], b0, b1, b2, b3);
        }
        workgroupBarrier();
    }

    let c_base = p.c_off + wg.z * p.c_bs;
    let r0 = row0 + lid.y * 8u;
    let c0 = col0 + lid.x * 4u;
    store_row(c_base, r0, c0, acc0);
    store_row(c_base, r0 + 1u, c0, acc1);
    store_row(c_base, r0 + 2u, c0, acc2);
    store_row(c_base, r0 + 3u, c0, acc3);
    store_row(c_base, r0 + 4u, c0, acc4);
    store_row(c_base, r0 + 5u, c0, acc5);
    store_row(c_base, r0 + 6u, c0, acc6);
    store_row(c_base, r0 + 7u, c0, acc7);
}

// acc + a · [b0, b1, b2, b3]
fn add(acc: vec4<f32>, a: vec4<f32>, b0: vec4<f32>, b1: vec4<f32>, b2: vec4<f32>, b3: vec4<f32>) -> vec4<f32> {
    let one = fma(vec4<f32>(a.x), b0, acc);
    let two = fma(vec4<f32>(a.y), b1, one);
    let three = fma(vec4<f32>(a.z), b2, two);
    return fma(vec4<f32>(a.w), b3, three);
}

// op(A)[row, k0..k0 + 4], 0 outside. `base` is where the row begins.
fn load_a(base: u32, row: u32, k0: u32) -> vec4<f32> {
    if (row >= p.m) {
        return vec4<f32>(0.0);
    }
    let k = vec4<u32>(k0) + vec4<u32>(0u, 1u, 2u, 3u);
    let i = vec4<u32>(base) + k * p.a_cs;
    return select(vec4<f32>(0.0), vec4<f32>(A[i.x], A[i.y], A[i.z], A[i.w]), k < vec4<u32>(p.k));
}

// op(B)[k, c0..c0 + 4], 0 outside.
fn load_b(base: u32, k: u32, c0: u32) -> vec4<f32> {
    if (k >= p.k || c0 >= p.n) {
        return vec4<f32>(0.0);
    }
    let c = vec4<u32>(c0) + vec4<u32>(0u, 1u, 2u, 3u);
    let i = vec4<u32>(base + k * p.b_rs) + c * p.b_cs;
    return select(vec4<f32>(0.0), vec4<f32>(B[i.x], B[i.y], B[i.z], B[i.w]), c < vec4<u32>(p.n));
}

// Writes (or adds) the four values of `v` to C[r, c0..c0+4], skipping out-of-range cells.
fn store_row(c_base: u32, r: u32, c0: u32, v: vec4<f32>) {
    if (r >= p.m) {
        return;
    }
    let base = c_base + r * p.n;
    store_cell(base, c0, v.x);
    store_cell(base, c0 + 1u, v.y);
    store_cell(base, c0 + 2u, v.z);
    store_cell(base, c0 + 3u, v.w);
}

fn store_cell(row_base: u32, c: u32, value: f32) {
    if (c >= p.n) {
        return;
    }
    let idx = row_base + c;
    if (p.accumulate == 1u) {
        C[idx] = C[idx] + value;
    } else {
        C[idx] = value;
    }
}
