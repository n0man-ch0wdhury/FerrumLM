// Attention over the KV-cache for passes of several tokens (prompts): the same result as
// `attention` in attention.wgsl, but 64 query tokens share every key and value that is read.
//
// Workgroup (h, b) handles query head h of new tokens 64b..64b+64 against the cache, in
// tiles of 64 keys. A tile is two matrix products of the shape matmul.wgsl computes:
//   scores  S[64 q, 64 keys] = Q · K^T   16 dimensions at a time
//   output  O[64 q, d_head] += P · V     16 keys at a time, P = exp(S - max)
// Each of the 16×16 lanes holds a 4×4 block of S (queries 4·y.., keys 4·x..) and one of O
// (queries 4·y.., dimensions 4·x..) in registers, hence d_head <= 64. In between, each query
// row takes its online softmax step: the running max m and sum l, with the output rescaled by
// exp(m_old - m_new). Keys after a query's own position are masked.
//
// The tokens are consecutive ones of a single sequence. A tile lies within one page of the
// cache, as a page holds four.
//
// `load4_k`/`load4_v` come from kv.rs: four adjacent values of a cache row.
// Workgroup memory: 12 KiB, within the 16 KiB every WebGPU device has.

struct Params {
    unused: u32, n_q_heads: u32, n_kv_heads: u32, d_head: u32,
    k_off: u32, v_off: u32, scale: f32, row_words: u32,
    n: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
// Q: [n, H_q, d_head] f32; K/V caches: [rows, row_words]; OUT: [n, H_q, d_head] f32
@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<u32>;
@group(0) @binding(3) var<storage, read> at_v: array<u32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;
// Where the first token and the pages of its sequence are; see attention.wgsl.
@group(0) @binding(5) var<storage, read> kv_tokens: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> kv_pages: array<u32>;

//{{LOADERS}}

const ROWS: u32 = 64u; // queries per workgroup, and keys per tile
const NONE: f32 = -3.0e38;

// The left operand of the current slice: Q [64 queries][4 groups of 4 dimensions], then P
// [16 keys][16 groups of 4 queries].
var<workgroup> left: array<vec4<f32>, 256>;
// The right operand: K [64 keys][4 groups of 4 dimensions], then V [16 keys][16 groups].
var<workgroup> right: array<vec4<f32>, 256>;
// Partial maxima and sums, [16 query groups][16 lanes].
var<workgroup> part: array<vec4<f32>, 256>;

fn row_max(y: u32) -> vec4<f32> {
    var m = part[y * 16u];
    for (var x = 1u; x < 16u; x++) {
        m = max(m, part[y * 16u + x]);
    }
    return m;
}

fn row_sum(y: u32) -> vec4<f32> {
    var s = part[y * 16u];
    for (var x = 1u; x < 16u; x++) {
        s += part[y * 16u + x];
    }
    return s;
}

@compute @workgroup_size(16, 16, 1)
fn attention_tile(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let x = lid.x;
    let y = lid.y;
    let li = y * 16u + x;
    let h = wg.x;
    let t0 = wg.y * ROWS;
    let dh = p.d_head;
    let groups = dh / 4u;
    let kvd = p.n_kv_heads * dh;
    let head = (h / (p.n_q_heads / p.n_kv_heads)) * dh;
    // Positions of this lane's four queries, and the keys the last query of the block sees.
    let start_pos = kv_tokens[0].x;
    let pages = kv_tokens[0].z;
    let pos = vec4<u32>(start_pos + t0 + y * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    let len = start_pos + min(t0 + ROWS, p.n);

    var m = vec4<f32>(NONE);
    var l = vec4<f32>(0.0);
    // Named vectors, not arrays: arrays indexed by a loop variable leave registers.
    var o0 = vec4<f32>(0.0);
    var o1 = vec4<f32>(0.0);
    var o2 = vec4<f32>(0.0);
    var o3 = vec4<f32>(0.0);
    for (var s0 = 0u; s0 < len; s0 += ROWS) {
        let tile = kv_pages[pages + s0 / 256u] * 256u + s0 % 256u;
        // Scores: s_j holds key s0 + 4x + j against the four queries.
        var s_0 = vec4<f32>(0.0);
        var s_1 = vec4<f32>(0.0);
        var s_2 = vec4<f32>(0.0);
        var s_3 = vec4<f32>(0.0);
        for (var g0 = 0u; g0 < groups; g0 += 4u) {
            let row = li / 4u;
            let g = g0 + li % 4u;
            var qv = vec4<f32>(0.0);
            var kv = vec4<f32>(0.0);
            if (g < groups) {
                if (t0 + row < p.n) {
                    let i = ((t0 + row) * p.n_q_heads + h) * dh + g * 4u;
                    qv = vec4<f32>(at_q[i], at_q[i + 1u], at_q[i + 2u], at_q[i + 3u]) * p.scale;
                }
                if (s0 + row < len) {
                    kv = load4_k(p.k_off + (tile + row) * p.row_words, head + g * 4u, kvd);
                }
            }
            left[li] = qv;
            right[li] = kv;
            workgroupBarrier();
            for (var e = 0u; e < 4u; e++) {
                let qi = y * 16u + e;
                let q = mat4x4<f32>(left[qi], left[qi + 4u], left[qi + 8u], left[qi + 12u]);
                let ki = x * 16u + e;
                // v * M is the dot product of v with each column of M.
                s_0 += right[ki] * q;
                s_1 += right[ki + 4u] * q;
                s_2 += right[ki + 8u] * q;
                s_3 += right[ki + 12u] * q;
            }
            workgroupBarrier();
        }

        // Online softmax step of each query row.
        let key = s0 + x * 4u;
        let no = vec4<f32>(NONE);
        s_0 = select(no, s_0, vec4<u32>(key) <= pos);
        s_1 = select(no, s_1, vec4<u32>(key + 1u) <= pos);
        s_2 = select(no, s_2, vec4<u32>(key + 2u) <= pos);
        s_3 = select(no, s_3, vec4<u32>(key + 3u) <= pos);
        part[li] = max(max(s_0, s_1), max(s_2, s_3));
        workgroupBarrier();
        let m_new = max(m, row_max(y));
        workgroupBarrier();
        let zero = vec4<f32>(0.0);
        s_0 = select(zero, exp(s_0 - m_new), vec4<u32>(key) <= pos);
        s_1 = select(zero, exp(s_1 - m_new), vec4<u32>(key + 1u) <= pos);
        s_2 = select(zero, exp(s_2 - m_new), vec4<u32>(key + 2u) <= pos);
        s_3 = select(zero, exp(s_3 - m_new), vec4<u32>(key + 3u) <= pos);
        part[li] = s_0 + s_1 + s_2 + s_3;
        workgroupBarrier();
        let c = exp(m - m_new);
        l = l * c + row_sum(y);
        m = m_new;
        o0 *= c.x;
        o1 *= c.y;
        o2 *= c.z;
        o3 *= c.w;
        workgroupBarrier();

        // Output: 16 keys at a time, published by the four lane columns that hold them.
        let n_keys = min(ROWS, len - s0);
        for (var k0 = 0u; k0 < n_keys; k0 += 16u) {
            if (x / 4u == k0 / 16u) {
                let k = (x % 4u) * 4u;
                left[k * 16u + y] = s_0;
                left[(k + 1u) * 16u + y] = s_1;
                left[(k + 2u) * 16u + y] = s_2;
                left[(k + 3u) * 16u + y] = s_3;
            }
            var vv = vec4<f32>(0.0);
            if (s0 + k0 + y < len && x < groups) {
                vv = load4_v(p.v_off + (tile + k0 + y) * p.row_words, head + x * 4u, kvd);
            }
            right[li] = vv;
            workgroupBarrier();
            for (var k = 0u; k < 16u; k++) {
                let pr = left[k * 16u + y];
                let v = right[k * 16u + x];
                o0 += pr.x * v;
                o1 += pr.y * v;
                o2 += pr.z * v;
                o3 += pr.w * v;
            }
            workgroupBarrier();
        }
    }

    if (x < groups) {
        store(h, t0 + y * 4u, x, o0 / l.x);
        store(h, t0 + y * 4u + 1u, x, o1 / l.y);
        store(h, t0 + y * 4u + 2u, x, o2 / l.z);
        store(h, t0 + y * 4u + 3u, x, o3 / l.w);
    }
}

// Writes dimensions 4g..4g+4 of head h of new token t, if there is such a token.
fn store(h: u32, t: u32, g: u32, v: vec4<f32>) {
    if (t >= p.n) {
        return;
    }
    let i = (t * p.n_q_heads + h) * p.d_head + g * 4u;
    at_out[i] = v.x;
    at_out[i + 1u] = v.y;
    at_out[i + 2u] = v.z;
    at_out[i + 3u] = v.w;
}
