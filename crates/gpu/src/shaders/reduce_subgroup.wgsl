// Whole-workgroup reductions, subgroup version: each subgroup reduces in registers, then one
// barrier publishes one partial per subgroup (8 on a 32-wide GPU) instead of an 8-level
// shared-memory tree with a barrier per level. Same interface as reduce.wgsl.
// No `enable subgroups;`: naga 31 rejects the directive and enables subgroup operations
// through the device feature (wgpu::Features::SUBGROUP) instead.

struct Lane {
    @builtin(local_invocation_index) li: u32,
    @builtin(subgroup_invocation_id) sg_lane: u32,
    @builtin(subgroup_id) sg: u32,
    @builtin(num_subgroups) n_sg: u32,
}

var<workgroup> red_part: array<f32, 256>;

fn wg_sum(v: f32, lane: Lane) -> f32 {
    let s = subgroupAdd(v);
    if (lane.sg_lane == 0u) {
        red_part[lane.sg] = s;
    }
    workgroupBarrier();
    var total = 0.0;
    for (var i = 0u; i < lane.n_sg; i++) {
        total += red_part[i];
    }
    workgroupBarrier();
    return total;
}

fn wg_max(v: f32, lane: Lane) -> f32 {
    let s = subgroupMax(v);
    if (lane.sg_lane == 0u) {
        red_part[lane.sg] = s;
    }
    workgroupBarrier();
    var total = -3.0e38;
    for (var i = 0u; i < lane.n_sg; i++) {
        total = max(total, red_part[i]);
    }
    workgroupBarrier();
    return total;
}

