// Attention over the KV-cache and the store that fills it, generated per KV format: the
// loaders `load_k`/`load_v` and storers `store_k`/`store_v` come from `kv.rs` and read or
// write one row of `kv_dim = H_kv·d_head` values in the format's layout (`row_words` u32
// words per row):
//   f32: one word per value
//   f16: two values per word
//   q8:  kv_dim / 4 words of 8-bit integers (4 per word, value i in byte i % 4), then
//        ceil(kv_dim / 64) words of f16 scales (two 32-value blocks per word)

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

// ----------------------------------------------------------------------------------------
// attention: causal GQA over the KV-cache, any context length. Workgroup (h, t) handles
// query head h of new token t (absolute position start_pos + t) against cache rows
// 0..=start_pos + t, in tiles of 256 keys with an online softmax (as in FlashAttention):
// a running max m and sum l, the output rescaled by exp(m_old - m_new) whenever m grows,
// so no score array the length of the context is ever stored. Lane d accumulates output
// dimension d, hence d_head <= 256.
// p0 = start_pos, p1 = n_q_heads, p2 = n_kv_heads, p3 = d_head, p4 = k_off, p5 = v_off
// (words), p6 = bits(1/sqrt(d_head)), p7 = row_words
// Q: [n, H_q, d_head] f32; K/V caches: [T_max, row_words]; OUT: [n, H_q, d_head] f32
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<u32>;
@group(0) @binding(3) var<storage, read> at_v: array<u32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;

//{{LOADERS}}

const AT_TILE: u32 = 256u;
var<workgroup> at_scores: array<f32, 256>;
var<workgroup> at_qs: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn attention(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    attend(lane, wg.x, wg.y, p.p0 + wg.y + 1u, 0u);
}

// attention_rows: the same for tokens of different sequences. Token t is at position
// at_rows[t].x, stored in cache row at_rows[t].y (counted from k_off/v_off), with the rest of
// its sequence in the rows before that. p0 is unused.
@group(0) @binding(5) var<storage, read> at_rows: array<vec2<u32>>;

@compute @workgroup_size(256, 1, 1)
fn attention_rows(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let row = at_rows[wg.y];
    attend(lane, wg.x, wg.y, row.x + 1u, row.y - row.x);
}

// Query head h of new token t against the `len` cache rows from row `first`.
fn attend(lane: Lane, h: u32, t: u32, len: u32, first: u32) {
    let li = lane.li;
    let hq = p.p1;
    let dh = p.p3;
    let kvd = p.p2 * dh;
    let rw = p.p7;
    let head = (h / (hq / p.p2)) * dh;
    let k_off = p.p4 + first * rw;
    let v_off = p.p5 + first * rw;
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
            let row = k_off + s * rw;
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
                a += at_scores[j] * load_v(v_off + (s0 + j) * rw, head + li, kvd);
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
// kv_store: converts n new f32 rows of keys and values into cache rows, in the format.
// One invocation per (row, unit), where a unit is what one invocation writes alone: a
// value (f32), a pair (f16), or two 32-value blocks sharing a scale word (q8).
// p0 = n, p1 = kv_dim, p2 = destination word offset of the first row, p3 = row_words,
// p4 = units per row
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> ks_k: array<f32>;
@group(0) @binding(2) var<storage, read> ks_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> ks_kc: array<u32>;
@group(0) @binding(4) var<storage, read_write> ks_vc: array<u32>;

//{{STORERS}}

@compute @workgroup_size(64, 1, 1)
fn kv_store(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    let units = p.p4;
    if (i >= p.p0 * units) {
        return;
    }
    let r = i / units;
    let u = i % units;
    store_unit(r, p.p2 + r * p.p3, u);
}

fn store_unit(r: u32, dst: u32, u: u32) {
    let src = r * p.p1;
    store_k(src, dst, u, p.p1);
    store_v(src, dst, u, p.p1);
}

// kv_store_rows: the same with new row r going to cache row ks_rows[r].y (counted from p2).
@group(0) @binding(5) var<storage, read> ks_rows: array<vec2<u32>>;

@compute @workgroup_size(64, 1, 1)
fn kv_store_rows(@builtin(global_invocation_id) g: vec3<u32>) {
    let units = p.p4;
    if (g.x >= p.p0 * units) {
        return;
    }
    let r = g.x / units;
    store_unit(r, p.p2 + ks_rows[r].y * p.p3, g.x % units);
}
