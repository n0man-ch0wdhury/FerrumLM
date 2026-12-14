// Attention over the KV-cache for single tokens: the same result as `attention` in
// attention.wgsl, for heads of at most 64 values in groups of 4, several times as fast.
//
// Workgroup (h, i) handles query head h of token t = first + i, in tiles of 256 keys, one page of the
// cache each. Lane li scores key
// li of the tile, then adds its 4 output dimensions (group li % 16) of the 16 keys of its
// split, li / 16. So every lane has work in both passes, and loads four values at a time.
//
// Each split runs an online softmax of its own over its keys: a running max m and sum l, with
// the output rescaled by exp(m_old - m_new). The 16 lanes of a split compute the same m and l.
// Only at the end are the splits put together, rescaled to the largest m.
//
// `load4_k`/`load4_v` come from kv.rs: four adjacent values of a cache row.

struct Params {
    first: u32, n_q_heads: u32, n_kv_heads: u32, d_head: u32,
    k_off: u32, v_off: u32, scale: f32, row_words: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
// Q: [n, H_q, d_head] f32; K/V caches: [rows, row_words]; OUT: [n, H_q, d_head] f32
@group(0) @binding(1) var<storage, read> at_q: array<f32>;
@group(0) @binding(2) var<storage, read> at_k: array<u32>;
@group(0) @binding(3) var<storage, read> at_v: array<u32>;
@group(0) @binding(4) var<storage, read_write> at_out: array<f32>;
// Where each token and the pages of its sequence are; see attention.wgsl.
@group(0) @binding(5) var<storage, read> kv_tokens: array<vec4<u32>>;
@group(0) @binding(6) var<storage, read> kv_pages: array<u32>;

//{{LOADERS}}

const NONE: f32 = -3.0e38;

var<workgroup> query: array<vec4<f32>, 16>;
var<workgroup> scores: array<f32, 256>;
var<workgroup> part: array<vec4<f32>, 256>;
var<workgroup> split_m: array<f32, 16>;
var<workgroup> split_l: array<f32, 16>;

@compute @workgroup_size(256, 1, 1)
fn attention_decode(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let h = wg.x;
    let t = p.first + wg.y;
    let len = kv_tokens[t].x + 1u;
    let pages = kv_tokens[t].z;
    let dh = p.d_head;
    let groups = dh / 4u;
    let kvd = p.n_kv_heads * dh;
    let head = (h / (p.n_q_heads / p.n_kv_heads)) * dh;
    let q_base = (t * p.n_q_heads + h) * dh;
    let split = li / 16u;
    let g = li % 16u;
    if (li < groups) {
        let i = q_base + li * 4u;
        query[li] = vec4<f32>(at_q[i], at_q[i + 1u], at_q[i + 2u], at_q[i + 3u]) * p.scale;
    }
    workgroupBarrier();

    var m = NONE;
    var l = 0.0;
    var acc = vec4<f32>(0.0);
    for (var s0 = 0u; s0 < len; s0 += 256u) {
        let s = s0 + li;
        let page = kv_pages[pages + s0 / 256u] * 256u;
        var score = NONE;
        if (s < len) {
            let row = p.k_off + (page + li) * p.row_words;
            score = 0.0;
            for (var i = 0u; i < groups; i++) {
                score += dot(query[i], load4_k(row, head + i * 4u, kvd));
            }
        }
        scores[li] = score;
        workgroupBarrier();
        var m_new = m;
        for (var j = 0u; j < 16u; j++) {
            m_new = max(m_new, scores[split * 16u + j]);
        }
        workgroupBarrier();
        scores[li] = select(0.0, exp(score - m_new), s < len);
        workgroupBarrier();
        // A split without any key so far has m = NONE and nothing to rescale.
        let c = exp(m - m_new);
        m = m_new;
        l *= c;
        acc *= c;
        let k0 = split * 16u;
        for (var j = 0u; j < 16u; j++) {
            if (s0 + k0 + j < len) {
                let pr = scores[k0 + j];
                l += pr;
                if (g < groups) {
                    acc += pr * load4_v(p.v_off + (page + k0 + j) * p.row_words, head + g * 4u, kvd);
                }
            }
        }
        workgroupBarrier();
    }

    part[li] = acc;
    if (g == 0u) {
        split_m[split] = m;
        split_l[split] = l;
    }
    workgroupBarrier();
    if (li < groups) {
        var top = NONE;
        for (var j = 0u; j < 16u; j++) {
            top = max(top, split_m[j]);
        }
        var sum = 0.0;
        var out = vec4<f32>(0.0);
        for (var j = 0u; j < 16u; j++) {
            let c = exp(split_m[j] - top);
            sum += split_l[j] * c;
            out += part[j * 16u + li] * c;
        }
        out /= sum;
        let i = q_base + li * 4u;
        at_out[i] = out.x;
        at_out[i + 1u] = out.y;
        at_out[i + 2u] = out.z;
        at_out[i + 3u] = out.w;
    }
}
