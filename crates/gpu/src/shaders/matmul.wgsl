// Batched, strided SGEMM: C[b] (+)= op(A[b]) · op(B[b]).
//
// Each 16×16 workgroup computes a 64×64 tile of C. Every invocation accumulates a 4×4
// register block, staging 64×16 slices of A and 16×64 slices of B in workgroup memory.
// Transposes and batch layouts are expressed purely through element strides.

struct Params {
    m: u32, n: u32, k: u32, accumulate: u32,
    a_off: u32, a_rs: u32, a_cs: u32, a_bs: u32,
    b_off: u32, b_rs: u32, b_cs: u32, b_bs: u32,
    c_off: u32, c_bs: u32, _pad0: u32, _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>; // FERRUM_W_BINDING
// ferrum-gpu builds one module per weight format: B's element type and load_w (element
// (r, c) of B, inserted at the loaders marker) differ. f32 and f16 B honour the strides;
// quantized B must be a plain row-major [k, n] matrix (no transpose, no batch).
// FERRUM_W_LOADERS
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;

var<workgroup> As: array<f32, 1024>; // [BK][BM]
var<workgroup> Bs: array<f32, 1024>; // [BK][BN]

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    let tid = lid.y * 16u + lid.x;
    let a_base = p.a_off + wg.z * p.a_bs;
    let b_base = p.b_off + wg.z * p.b_bs;

    // The 4×4 register block lives in four vec4 rows. Function-local arrays indexed by loop
    // variables get bounds-checked dynamic indexing from the shader compiler, which pushes
    // them out of registers into local memory and made this kernel ~10× slower.
    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    for (var k0 = 0u; k0 < p.k; k0 += BK) {
        for (var e = 0u; e < 4u; e++) {
            let idx = tid + e * 256u;
            // A tile: consecutive invocations walk k (contiguous for row-major A).
            let mm = idx / BK;
            let ka = idx % BK;
            let gr = row0 + mm;
            let gka = k0 + ka;
            var av = 0.0;
            if (gr < p.m && gka < p.k) {
                av = A[a_base + gr * p.a_rs + gka * p.a_cs];
            }
            As[ka * BM + mm] = av;
            // B tile: consecutive invocations walk n (contiguous for row-major B).
            let kb = idx / BN;
            let nn = idx % BN;
            let gkb = k0 + kb;
            let gc = col0 + nn;
            var bv = 0.0;
            if (gkb < p.k && gc < p.n) {
                bv = load_w(b_base, gkb, gc, p.n, p.k);
            }
            Bs[kb * BN + nn] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk++) {
            let ai = kk * BM + lid.y * 4u;
            let bi = kk * BN + lid.x * 4u;
            let a = vec4<f32>(As[ai], As[ai + 1u], As[ai + 2u], As[ai + 3u]);
            let b = vec4<f32>(Bs[bi], Bs[bi + 1u], Bs[bi + 2u], Bs[bi + 3u]);
            acc0 += a.x * b;
            acc1 += a.y * b;
            acc2 += a.z * b;
            acc3 += a.w * b;
        }
        workgroupBarrier();
    }

    let c_base = p.c_off + wg.z * p.c_bs;
    let r0 = row0 + lid.y * 4u;
    let c0 = col0 + lid.x * 4u;
    store_row(c_base, r0, c0, acc0);
    store_row(c_base, r0 + 1u, c0, acc1);
    store_row(c_base, r0 + 2u, c0, acc2);
    store_row(c_base, r0 + 3u, c0, acc3);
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
