// Kernels that only training and evaluation need. Like transformer.wgsl, every entry point takes
// a block of eight u32 values, and a reduction prelude comes first.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;

// ----------------------------------------------------------------------------------------
// gather_rows: OUT[t] = E[ids[t]], rows of the [vocab, d] embedding table as training stores it
// (inference reads columns of the transposed table, see embed.wgsl).
// p0 = n·d, p1 = d
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> gr_ids: array<u32>;
@group(0) @binding(2) var<storage, read> gr_table: array<f32>;
@group(0) @binding(3) var<storage, read_write> gr_out: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn gather_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.p0) {
        return;
    }
    gr_out[i] = gr_table[gr_ids[i / p.p1] * p.p1 + i % p.p1];
}

// ----------------------------------------------------------------------------------------
// cross_entropy: LOSS[first + r] = ln Σ_j exp(Z[r, j]) − Z[r, TARGET[first + r]], one workgroup
// per row, with the largest logit subtracted first. 0 for a target that is not in the vocabulary.
// p0 = vocab, p1 = first
// ----------------------------------------------------------------------------------------

@group(0) @binding(1) var<storage, read> ce_z: array<f32>;
@group(0) @binding(2) var<storage, read> ce_targets: array<u32>;
@group(0) @binding(3) var<storage, read_write> ce_loss: array<f32>;

@compute @workgroup_size(256, 1, 1)
fn cross_entropy(@builtin(workgroup_id) wg: vec3<u32>, lane: Lane) {
    let vocab = p.p0;
    let base = wg.x * vocab;
    var m = -3.0e38;
    for (var j = lane.li; j < vocab; j += 256u) {
        m = max(m, ce_z[base + j]);
    }
    m = wg_max(m, lane);
    var s = 0.0;
    for (var j = lane.li; j < vocab; j += 256u) {
        s += exp(ce_z[base + j] - m);
    }
    s = wg_sum(s, lane);
    if (lane.li == 0u) {
        let row = p.p1 + wg.x;
        let y = ce_targets[row];
        var loss = 0.0;
        if (y < vocab) {
            loss = log(s) + (m - ce_z[base + y]);
        }
        ce_loss[row] = loss;
    }
}
