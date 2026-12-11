// Whole-workgroup reductions, shared-memory version (any adapter). ferrum-gpu prepends this
// file, or reduce_subgroup.wgsl when the adapter supports subgroups, to the kernel modules.
// Both define the same `Lane` and functions; every invocation of a 256-wide workgroup must
// call them together (they contain barriers), and every invocation receives the result.

struct Lane {
    @builtin(local_invocation_index) li: u32,
}

var<workgroup> red_part: array<f32, 256>;

fn wg_sum(v: f32, lane: Lane) -> f32 {
    red_part[lane.li] = v;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (lane.li < stride) {
            red_part[lane.li] += red_part[lane.li + stride];
        }
        workgroupBarrier();
    }
    let total = red_part[0];
    workgroupBarrier();
    return total;
}

fn wg_max(v: f32, lane: Lane) -> f32 {
    red_part[lane.li] = v;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (lane.li < stride) {
            red_part[lane.li] = max(red_part[lane.li], red_part[lane.li + stride]);
        }
        workgroupBarrier();
    }
    let total = red_part[0];
    workgroupBarrier();
    return total;
}

