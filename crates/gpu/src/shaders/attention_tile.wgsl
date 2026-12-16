// Attention over the KV-cache for passes of several tokens (prompts): the same result as
// `attention` in attention.wgsl, but 64 query tokens share every key and value that is read.
//
// Workgroup (h, b) handles query head h of new tokens 64b..64b+64 against the cache, in
// tiles of 128 keys. A tile is two matrix products of the shape matmul_weights.wgsl computes:
//   scores  S[64 q, 128 keys] = Q · K^T   16 dimensions at a time
//   output  O[64 q, d_head] += P · V      P = exp(S - max)
// Each of the 32×8 lanes holds an 8×4 block of S (queries 8·y.., keys 4·x..) in registers, and
// one of O (queries 8·y.., dimensions 4·(x % 16)..), hence d_head <= 64. For O the tile is split:
// lanes x < 16 add up its first 64 keys and the others the rest, 16 keys at a time each, and
// only at the end are the two halves put together. In between, each query takes its online
// softmax step: the running max m and sum l, with the output rescaled by exp(m_old - m_new).
// Keys after a query's own position are masked.
//
// The tokens are consecutive ones of a single sequence, the first of the pass. A tile lies within
// one page of the cache, as a page holds two.
//
// Training runs several sequences of n tokens each, one after the other in Q and OUT, and a
// workgroup's z says which it computes. The cache rows of sequence z start n·z rows after those of
// the first, so each can have the same page table. Inference has one sequence.
//
// `load4_k`/`load4_v` come from kv.rs: four adjacent values of a cache row.
// Workgroup memory: 16 KiB, all that every WebGPU device has.

struct Params {
    unused: u32, n_q_heads: u32, n_kv_heads: u32, d_head: u32,
    k_off: u32, v_off: u32, scale: f32, row_words: u32,
    n: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
// Q, OUT: [sequences, n, H_q, d_head] f32; K/V caches: [rows, row_words]
@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<u32>;
@group(0) @binding(3) var<storage, read> at_v: array<u32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;
// Where the first token and the pages of its sequence are; see attention.wgsl.
@group(0) @binding(5) var<storage, read> kv_tokens: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> kv_pages: array<u32>;

//{{LOADERS}}

const QUERIES: u32 = 64u; // per workgroup
const KEYS: u32 = 128u; // per tile
const NONE: f32 = -3.0e38;

// The left operand of the current slice: Q [64 queries][4 groups of 4 dimensions], then P
// [64 queries][2 halves][4 groups of 4 keys]. In between, partial maxima and sums.
var<workgroup> left: array<vec4<f32>, 512>;
// The right operand: K [128 keys][4 groups of 4 dimensions], then V [2 halves][16 keys][16 groups].
var<workgroup> right: array<vec4<f32>, 512>;

// A value for each of a lane's 8 queries.
struct Rows { lo: vec4<f32>, hi: vec4<f32> }

// The maxima (or sums) over the 32 lanes of row y of what each passes. Half of the lanes reduce
// 4 lanes each, and then all read these 8 results.
fn reduce(x: u32, y: u32, v: Rows, maximum: bool) -> Rows {
    let base = y * 64u;
    left[base + x * 2u] = v.lo;
    left[base + x * 2u + 1u] = v.hi;
    workgroupBarrier();
    if (x < 16u) {
        let at = base + (x / 2u) * 8u + x % 2u;
        let a = left[at];
        let b = left[at + 2u];
        let c = left[at + 4u];
        let d = left[at + 6u];
        right[y * 16u + x] = select(a + b + c + d, max(max(a, b), max(c, d)), maximum);
    }
    workgroupBarrier();
    var r = Rows(right[y * 16u], right[y * 16u + 1u]);
    for (var i = 1u; i < 8u; i++) {
        let lo = right[y * 16u + i * 2u];
        let hi = right[y * 16u + i * 2u + 1u];
        r.lo = select(r.lo + lo, max(r.lo, lo), maximum);
        r.hi = select(r.hi + hi, max(r.hi, hi), maximum);
    }
    workgroupBarrier();
    return r;
}

fn hmax(v: vec4<f32>) -> f32 {
    return max(max(v.x, v.y), max(v.z, v.w));
}

fn hsum(v: vec4<f32>) -> f32 {
    return v.x + v.y + v.z + v.w;
}

// acc + a · [v0, v1, v2, v3]
fn add(acc: vec4<f32>, a: vec4<f32>, v0: vec4<f32>, v1: vec4<f32>, v2: vec4<f32>, v3: vec4<f32>) -> vec4<f32> {
    let one = fma(vec4<f32>(a.x), v0, acc);
    let two = fma(vec4<f32>(a.y), v1, one);
    let three = fma(vec4<f32>(a.z), v2, two);
    return fma(vec4<f32>(a.w), v3, three);
}

// Four scaled values of the query of new token t of sequence z in head h, 0 past the last token.
fn query(z: u32, t: u32, h: u32, g: u32) -> vec4<f32> {
    if (t >= p.n || g >= p.d_head / 4u) {
        return vec4<f32>(0.0);
    }
    let i = ((z * p.n + t) * p.n_q_heads + h) * p.d_head + g * 4u;
    return vec4<f32>(at_q[i], at_q[i + 1u], at_q[i + 2u], at_q[i + 3u]) * p.scale;
}

@compute @workgroup_size(32, 8, 1)
fn attention_tile(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let x = lid.x;
    let y = lid.y;
    let li = y * 32u + x;
    let h = wg.x;
    let t0 = wg.y * QUERIES;
    let dh = p.d_head;
    let groups = dh / 4u;
    let kvd = p.n_kv_heads * dh;
    let head = (h / (p.n_q_heads / p.n_kv_heads)) * dh;
    // Position of this lane's first query, and the keys the last query of the block sees.
    let start_pos = kv_tokens[wg.z * p.n].x;
    let pages = kv_tokens[wg.z * p.n].z;
    let sequence = wg.z * p.n * p.row_words;
    let pos = start_pos + t0 + y * 8u;
    let len = start_pos + min(t0 + QUERIES, p.n);
    let half = x / 16u;
    let og = x % 16u;

    var m = Rows(vec4<f32>(NONE), vec4<f32>(NONE));
    var l = Rows(vec4<f32>(0.0), vec4<f32>(0.0));
    // One vector per query. Named, not arrays: arrays indexed by a loop variable leave registers.
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    var o4 = vec4<f32>(0.0);
    var o5 = vec4<f32>(0.0);
    var o6 = vec4<f32>(0.0);
    var o7 = vec4<f32>(0.0);
    for (var tile = 0u; tile < len; tile += KEYS) {
        let rows = kv_pages[pages + tile / 256u] * 256u + tile % 256u;
        // Scores: s_i holds query i of the lane against its four keys.
        var s0 = vec4<f32>(0.0);
        var s1 = vec4<f32>(0.0);
        var s2 = vec4<f32>(0.0);
        var s3 = vec4<f32>(0.0);
        var s4 = vec4<f32>(0.0);
        var s5 = vec4<f32>(0.0);
        var s6 = vec4<f32>(0.0);
        var s7 = vec4<f32>(0.0);
        for (var g0 = 0u; g0 < groups; g0 += 4u) {
            left[li] = query(wg.z, t0 + li / 4u, h, g0 + li % 4u);
            for (var e = 0u; e < 2u; e++) {
                let i = li + e * 256u;
                let g = g0 + i % 4u;
                var kv = vec4<f32>(0.0);
                if (g < groups && tile + i / 4u < len) {
                    kv = load4_k(p.k_off + sequence + (rows + i / 4u) * p.row_words, head + g * 4u, kvd);
                }
                right[i] = kv;
            }
            workgroupBarrier();
            for (var e = 0u; e < 4u; e++) {
                let ki = x * 16u + e;
                let k = mat4x4<f32>(right[ki], right[ki + 4u], right[ki + 8u], right[ki + 12u]);
                let qi = y * 32u + e;
                // v * M is the dot product of v with each column of M.
                s0 += left[qi] * k;
                s1 += left[qi + 4u] * k;
                s2 += left[qi + 8u] * k;
                s3 += left[qi + 12u] * k;
                s4 += left[qi + 16u] * k;
                s5 += left[qi + 20u] * k;
                s6 += left[qi + 24u] * k;
                s7 += left[qi + 28u] * k;
            }
            workgroupBarrier();
        }

        // Online softmax step of each query.
        let key = vec4<u32>(tile + x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
        let no = vec4<f32>(NONE);
        s0 = select(no, s0, key <= vec4<u32>(pos));
        s1 = select(no, s1, key <= vec4<u32>(pos + 1u));
        s2 = select(no, s2, key <= vec4<u32>(pos + 2u));
        s3 = select(no, s3, key <= vec4<u32>(pos + 3u));
        s4 = select(no, s4, key <= vec4<u32>(pos + 4u));
        s5 = select(no, s5, key <= vec4<u32>(pos + 5u));
        s6 = select(no, s6, key <= vec4<u32>(pos + 6u));
        s7 = select(no, s7, key <= vec4<u32>(pos + 7u));
        let best = reduce(x, y, Rows(vec4<f32>(hmax(s0), hmax(s1), hmax(s2), hmax(s3)),
                                     vec4<f32>(hmax(s4), hmax(s5), hmax(s6), hmax(s7))), true);
        let top = Rows(max(m.lo, best.lo), max(m.hi, best.hi));
        let zero = vec4<f32>(0.0);
        s0 = select(zero, exp(s0 - top.lo.x), key <= vec4<u32>(pos));
        s1 = select(zero, exp(s1 - top.lo.y), key <= vec4<u32>(pos + 1u));
        s2 = select(zero, exp(s2 - top.lo.z), key <= vec4<u32>(pos + 2u));
        s3 = select(zero, exp(s3 - top.lo.w), key <= vec4<u32>(pos + 3u));
        s4 = select(zero, exp(s4 - top.hi.x), key <= vec4<u32>(pos + 4u));
        s5 = select(zero, exp(s5 - top.hi.y), key <= vec4<u32>(pos + 5u));
        s6 = select(zero, exp(s6 - top.hi.z), key <= vec4<u32>(pos + 6u));
        s7 = select(zero, exp(s7 - top.hi.w), key <= vec4<u32>(pos + 7u));
        let sum = reduce(x, y, Rows(vec4<f32>(hsum(s0), hsum(s1), hsum(s2), hsum(s3)),
                                    vec4<f32>(hsum(s4), hsum(s5), hsum(s6), hsum(s7))), false);
        let c = Rows(exp(m.lo - top.lo), exp(m.hi - top.hi));
        l = Rows(l.lo * c.lo + sum.lo, l.hi * c.hi + sum.hi);
        m = top;
        o0 *= c.lo.x;
        o1 *= c.lo.y;
        o2 *= c.lo.z;
        o3 *= c.lo.w;
        o4 *= c.hi.x;
        o5 *= c.hi.y;
        o6 *= c.hi.z;
        o7 *= c.hi.w;

        // Output: 16 keys of each half at a time, published by the four lane columns that hold them.
        for (var k0 = 0u; k0 < min(64u, len - tile); k0 += 16u) {
            if (og / 4u == k0 / 16u) {
                let i = y * 64u + half * 4u + x % 4u;
                left[i] = s0;
                left[i + 8u] = s1;
                left[i + 16u] = s2;
                left[i + 24u] = s3;
                left[i + 32u] = s4;
                left[i + 40u] = s5;
                left[i + 48u] = s6;
                left[i + 56u] = s7;
            }
            for (var e = 0u; e < 2u; e++) {
                let i = li + e * 256u;
                let k = e * 64u + k0 + (i / 16u) % 16u;
                let g = i % 16u;
                var vv = vec4<f32>(0.0);
                if (g < groups && tile + k < len) {
                    vv = load4_v(p.v_off + sequence + (rows + k) * p.row_words, head + g * 4u, kvd);
                }
                right[i] = vv;
            }
            workgroupBarrier();
            for (var e = 0u; e < 4u; e++) {
                let vi = half * 256u + e * 64u + og;
                let v0 = right[vi];
                let v1 = right[vi + 16u];
                let v2 = right[vi + 32u];
                let v3 = right[vi + 48u];
                let pi = y * 64u + half * 4u + e;
                o0 = add(o0, left[pi], v0, v1, v2, v3);
                o1 = add(o1, left[pi + 8u], v0, v1, v2, v3);
                o2 = add(o2, left[pi + 16u], v0, v1, v2, v3);
                o3 = add(o3, left[pi + 24u], v0, v1, v2, v3);
                o4 = add(o4, left[pi + 32u], v0, v1, v2, v3);
                o5 = add(o5, left[pi + 40u], v0, v1, v2, v3);
                o6 = add(o6, left[pi + 48u], v0, v1, v2, v3);
                o7 = add(o7, left[pi + 56u], v0, v1, v2, v3);
            }
            workgroupBarrier();
        }
    }

    // The second half of the lanes hands over its sums.
    let i = (y * 16u + og) * 4u;
    if (half == 1u) {
        left[i] = o0;
        left[i + 1u] = o1;
        left[i + 2u] = o2;
        left[i + 3u] = o3;
        right[i] = o4;
        right[i + 1u] = o5;
        right[i + 2u] = o6;
        right[i + 3u] = o7;
    }
    workgroupBarrier();
    if (half == 0u && og < groups) {
        let t = t0 + y * 8u;
        store(wg.z, h, t, og, (o0 + left[i]) / l.lo.x);
        store(wg.z, h, t + 1u, og, (o1 + left[i + 1u]) / l.lo.y);
        store(wg.z, h, t + 2u, og, (o2 + left[i + 2u]) / l.lo.z);
        store(wg.z, h, t + 3u, og, (o3 + left[i + 3u]) / l.lo.w);
        store(wg.z, h, t + 4u, og, (o4 + right[i]) / l.hi.x);
        store(wg.z, h, t + 5u, og, (o5 + right[i + 1u]) / l.hi.y);
        store(wg.z, h, t + 6u, og, (o6 + right[i + 2u]) / l.hi.z);
        store(wg.z, h, t + 7u, og, (o7 + right[i + 3u]) / l.hi.w);
    }
}

// Writes dimensions 4g..4g+4 of head h of new token t, if there is such a token.
fn store(z: u32, h: u32, t: u32, g: u32, v: vec4<f32>) {
    if (t >= p.n) {
        return;
    }
    let i = ((z * p.n + t) * p.n_q_heads + h) * p.d_head + g * 4u;
    at_out[i] = v.x;
    at_out[i + 1u] = v.y;
    at_out[i + 2u] = v.z;
    at_out[i + 3u] = v.w;
}
