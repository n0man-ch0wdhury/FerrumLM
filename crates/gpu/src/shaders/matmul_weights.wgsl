// matmul_weights: C (+)= A · W for many rows, with the [k, n] weight matrix W at b_off (in the
// format's offset units, see ferrum-gpu's weights.rs). The same result as matmul.wgsl, which
// also takes transposed and batched operands, but more than twice as fast.
//
// Each 32×8 workgroup computes a 64×128 tile of C, and every lane 8 rows × 4 columns of it in
// registers. What limits a kernel like this is how much the lanes read from workgroup memory.
// For 4 of k, a lane reads 8 + 4 vectors and does 32 multiply-adds of vectors, where the
// 4×4 blocks of matmul.wgsl read twice as much per multiply-add. Weights are loaded 8 columns at a
// time, as they are packed.
//
// Workgroup memory: 12 KiB, within the 16 KiB every WebGPU device has.

struct Params {
    m: u32, n: u32, k: u32, accumulate: u32,
    a_off: u32, b_off: u32, c_off: u32, unused: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> mw_a: array<f32>;
@group(0) @binding(2) var<storage, read> wp: array<f32>; // FERRUM_W_BINDING
@group(0) @binding(3) var<storage, read_write> mw_c: array<f32>;

// FERRUM_W_LOADERS

// Must match TILE and WEIGHT_TILE_COLS in ferrum-gpu.
const BM: u32 = 64u;
const BN: u32 = 128u;
const BK: u32 = 16u; // divides every W_GROUP

// The current slice of A, [64 rows][4 groups of 4 of k], and of W, [16 of k][32 groups of 4
// columns].
var<workgroup> left: array<vec4<f32>, 256>;
var<workgroup> right: array<vec4<f32>, 512>;

@compute @workgroup_size(32, 8, 1)
fn matmul_weights(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let li = lid.y * 32u + lid.x;
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    // What this lane loads of each slice: 4 of k of a row of A, and 8 columns of a row of W.
    let a_row = row0 + li / 4u;
    let a_at = p.a_off + a_row * p.k + (li % 4u) * 4u;
    let w_row = li / 16u;
    let c0 = col0 + (li % 16u) * 8u;
    var s = W8(vec4<f32>(0.0), vec4<f32>(0.0));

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
        var w = W8(vec4<f32>(0.0), vec4<f32>(0.0));
        let r = k0 + w_row;
        if (r < p.k && c0 < p.n) {
            if (k0 % W_GROUP == 0u) {
                s = w8_scale(p.b_off, r / W_GROUP, c0, p.n, p.k);
            }
            w = load8(r, c0);
        }
        right[li * 2u] = w.lo * s.lo;
        right[li * 2u + 1u] = w.hi * s.hi;
        var a = vec4<f32>(0.0);
        if (a_row < p.m) {
            let i = a_at + k0;
            let inside = vec4<u32>(k0 + (li % 4u) * 4u) + vec4<u32>(0u, 1u, 2u, 3u) < vec4<u32>(p.k);
            a = select(a, vec4<f32>(mw_a[i], mw_a[i + 1u], mw_a[i + 2u], mw_a[i + 3u]), inside);
        }
        left[li] = a;
        workgroupBarrier();
        for (var g = 0u; g < BK / 4u; g++) {
            let at = g * 128u + lid.x;
            let w0 = right[at];
            let w1 = right[at + 32u];
            let w2 = right[at + 64u];
            let w3 = right[at + 96u];
            let x = lid.y * 32u + g;
            acc0 = add(acc0, left[x], w0, w1, w2, w3);
            acc1 = add(acc1, left[x + 4u], w0, w1, w2, w3);
            acc2 = add(acc2, left[x + 8u], w0, w1, w2, w3);
            acc3 = add(acc3, left[x + 12u], w0, w1, w2, w3);
            acc4 = add(acc4, left[x + 16u], w0, w1, w2, w3);
            acc5 = add(acc5, left[x + 20u], w0, w1, w2, w3);
            acc6 = add(acc6, left[x + 24u], w0, w1, w2, w3);
            acc7 = add(acc7, left[x + 28u], w0, w1, w2, w3);
        }
        workgroupBarrier();
    }

    let r0 = row0 + lid.y * 8u;
    let c = col0 + lid.x * 4u;
    store(r0, c, acc0);
    store(r0 + 1u, c, acc1);
    store(r0 + 2u, c, acc2);
    store(r0 + 3u, c, acc3);
    store(r0 + 4u, c, acc4);
    store(r0 + 5u, c, acc5);
    store(r0 + 6u, c, acc6);
    store(r0 + 7u, c, acc7);
}

// acc + a · [w0, w1, w2, w3]
fn add(acc: vec4<f32>, a: vec4<f32>, w0: vec4<f32>, w1: vec4<f32>, w2: vec4<f32>, w3: vec4<f32>) -> vec4<f32> {
    let one = fma(vec4<f32>(a.x), w0, acc);
    let two = fma(vec4<f32>(a.y), w1, one);
    let three = fma(vec4<f32>(a.z), w2, two);
    return fma(vec4<f32>(a.w), w3, three);
}

// Stored values of row r, columns c0..c0 + 8 (without scales), 0 past the last column.
fn load8(r: u32, c0: u32) -> W8 {
    if (w8_fast(c0, p.n)) {
        return w8_raw(p.b_off, r, c0, p.n);
    }
    // Only float formats come here, and their scales are 1.
    var w = W8(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var i = 0u; i < 4u; i++) {
        if (c0 + i < p.n) {
            w.lo[i] = load_w(p.b_off, r, c0 + i, p.n, p.k);
        }
        if (c0 + 4u + i < p.n) {
            w.hi[i] = load_w(p.b_off, r, c0 + 4u + i, p.n, p.k);
        }
    }
    return w;
}

// Writes (or adds) v to C[r, c0..c0 + 4], skipping cells past the end.
fn store(r: u32, c0: u32, v: vec4<f32>) {
    if (r >= p.m) {
        return;
    }
    for (var i = 0u; i < 4u; i++) {
        let c = c0 + i;
        if (c < p.n) {
            let at = p.c_off + r * p.n + c;
            if (p.accumulate == 1u) {
                mw_c[at] += v[i];
            } else {
                mw_c[at] = v[i];
            }
        }
    }
}
