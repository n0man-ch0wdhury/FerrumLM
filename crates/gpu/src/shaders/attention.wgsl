// Attention over the KV-cache and the store that fills it, generated per KV format: the
// loaders `load_k`/`load_v` and storers `store_k`/`store_v` come from `kv.rs` and read or
// write one row of `kv_dim = H_kv·d_head` values in the format's layout (`row_words` u32
// words per row):
//   f32: one word per value
//   f16: two values per word
//   q8:  kv_dim / 4 words of 8-bit integers (4 per word, value i in byte i % 4), then
//        ceil(kv_dim / 64) words of f16 scales (two 32-value blocks per word)
//
// Rows are found through `kv_tokens`, which holds (position, cache row, page table, unused)
// for each new token, and `kv_pages`, the page tables: positions 256·i..256·i + 256 of the
// sequence whose table is at t are the cache rows from 256·kv_pages[t + i].

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

// ----------------------------------------------------------------------------------------
// attention: causal GQA over the KV-cache, any context length. Workgroup (h, i) handles
// query head h of new token t = p0 + i against every position of its sequence up to its own, in
// tiles of 256 keys, one page of the cache each, with an online softmax (as in FlashAttention):
// a running max m and sum l, the output rescaled by exp(m_old - m_new) whenever m grows,
// so no score array the length of the context is ever stored. Lane d accumulates output
// dimension d, hence d_head <= 256.
// p0 = first token, p1 = n_q_heads, p2 = n_kv_heads, p3 = d_head, p4 = k_off, p5 = v_off
// (words), p6 = bits(1/sqrt(d_head)), p7 = row_words
// Q: [n, H_q, d_head] f32; K/V caches: [rows, row_words]; OUT: [n, H_q, d_head] f32
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<u32>;
@group(0) @binding(3) var<storage, read> at_v: array<u32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;
@group(0) @binding(5) var<storage, read> kv_tokens: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> kv_pages: array<u32>;

//{{LOADERS}}

const AT_TILE: u32 = 256u;
var<workgroup> at_scores: array<f32, 256>;
var<workgroup> at_qs: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let li = lane.li;
    let h = wg.x;
    let t = p.p0 + wg.y;
    let len = kv_tokens[t].x + 1u;
    let pages = kv_tokens[t].z;
    let hq = p.p1;
    let dh = p.p3;
    let kvd = p.p2 * dh;
    let rw = p.p7;
    let head = (h / (hq / p.p2)) * dh;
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
        let page = kv_pages[pages + s0 / AT_TILE] * AT_TILE;
        var score = -3.0e38;
        if (s < len) {
            let row = p.p4 + (page + li) * rw;
            var dot = 0.0;
            for (var d = 0u; d < dh; d++) {
                dot += at_qs[d] * load_k(row, head + d, kvd);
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
                a += at_scores[j] * load_v(p.p5 + (page + j) * rw, head + li, kvd);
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
// kv_store: converts n new f32 rows of keys and values into the cache rows that kv_tokens
// gives them, in the format.
// One invocation per (row, unit), where a unit is what one invocation writes alone: a
// value (f32), a pair (f16), or two 32-value blocks sharing a scale word (q8).
// p0 = n, p1 = kv_dim, p2 = word offset of cache row 0, p3 = row_words,
// p4 = units per row
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> ks_k: array<f32>;
@group(0) @binding(2) var<storage, read> ks_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> ks_kc: array<u32>;
@group(0) @binding(4) var<storage, read_write> ks_vc: array<u32>;

//{{STORERS}}

@compute @workgroup_size(64, 1, 1)
fn kv_store(@builtin(global_invocation_id) g: vec3<u32>) {
    let units = p.p4;
    if (g.x >= p.p0 * units) {
        return;
    }
    let r = g.x / units;
    let u = g.x % units;
    let src = r * p.p1;
    let dst = p.p2 + kv_tokens[r].y * p.p3;
    store_k(src, dst, u, p.p1);
    store_v(src, dst, u, p.p1);
}
