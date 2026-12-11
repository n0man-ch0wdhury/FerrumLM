// gemv: C[c_off + j] (+)= Σ_q X[x_off + q] · W[q, j] for the [k, n] weight matrix W at
// b_off (in the format's offset units, see ferrum-gpu's weights.rs).
// p0 = k, p1 = n, p2 = x_off, p3 = b_off, p4 = c_off, p5 = accumulate
//
// Each workgroup computes CT · 8 output columns: CT column threads own 8 adjacent columns
// each (one 4-bit word, two 8-bit words) and the k rows are split KS ways into contiguous
// runs, so a thread reloads its scales only when it enters the next quantization group.
// The KS partial sums are then reduced in shared memory.
//
// ferrum-gpu builds one module per weight format: the W binding's element type and the
// loaders (inserted at the loaders marker) differ.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> gv_x: array<f32>;
@group(0) @binding(2) var<storage, read> wp: array<f32>; // FERRUM_W_BINDING
@group(0) @binding(3) var<storage, read_write> gv_c: array<f32>;

// FERRUM_W_LOADERS

// Must match GEMV_COLS (= CT · 8) in ferrum-gpu.
const CT: u32 = 4u;
const KS: u32 = 64u; // 256 / CT

var<workgroup> part_lo: array<vec4<f32>, 256>;
var<workgroup> part_hi: array<vec4<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn gemv(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let k = p.p0;
    let n = p.p1;
    let ks = li / CT;
    let c0 = (wg.x * CT + li % CT) * 8u;
    let rows = (k + KS - 1u) / KS;
    let r0 = min(ks * rows, k);
    let r1 = min(r0 + rows, k);
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    if (c0 < n) {
        if (w8_fast(c0, n)) {
            var g = 0xffffffffu;
            var s = W8(vec4<f32>(0.0), vec4<f32>(0.0));
            for (var r = r0; r < r1; r++) {
                if (r / W_GROUP != g) {
                    g = r / W_GROUP;
                    s = w8_scale(p.p3, g, c0, n, k);
                }
                let w = w8_raw(p.p3, r, c0, n);
                let xv = gv_x[p.p2 + r];
                lo += xv * (w.lo * s.lo);
                hi += xv * (w.hi * s.hi);
            }
        } else {
            for (var r = r0; r < r1; r++) {
                let xv = gv_x[p.p2 + r];
                for (var i = 0u; i < 4u; i++) {
                    if (c0 + i < n) {
                        lo[i] += xv * load_w(p.p3, r, c0 + i, n, k);
                    }
                    if (c0 + 4u + i < n) {
                        hi[i] += xv * load_w(p.p3, r, c0 + 4u + i, n, k);
                    }
                }
            }
        }
    }
    part_lo[li] = lo;
    part_hi[li] = hi;
    workgroupBarrier();
    for (var stride = KS / 2u; stride > 0u; stride = stride / 2u) {
        if (ks < stride) {
            part_lo[li] += part_lo[li + stride * CT];
            part_hi[li] += part_hi[li + stride * CT];
        }
        workgroupBarrier();
    }
    if (ks == 0u) {
        let out = array<vec4<f32>, 2>(part_lo[li], part_hi[li]);
        for (var i = 0u; i < 8u; i++) {
            let j = c0 + i;
            if (j < n) {
                let v = out[i / 4u][i % 4u];
                let idx = p.p4 + j;
                if (p.p5 == 1u) {
                    gv_c[idx] = gv_c[idx] + v;
                } else {
                    gv_c[idx] = v;
                }
            }
        }
    }
}
