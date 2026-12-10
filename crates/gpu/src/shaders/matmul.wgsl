// Batched, strided SGEMM: C[b] (+)= op(A[b]) · op(B[b]).
//
// Each 16×16 workgroup computes a 64×64 tile of C. Every invocation accumulates a 4×4
// register block, staging 64×16 slices of A and 16×64 slices of B in workgroup memory.
// Transposes and batch layouts are expressed purely through element strides.

struct Params {
    m: u32, n: u32, k: u32, accumulate: u32,
    a_off: u32, a_rs: u32, a_cs: u32, a_bs: u32,
    b_off: u32, b_rs: u32, b_cs: u32, b_bs: u32,
    c_off: u32, c_bs: u32, _pad0: u32, _pad1: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 16u;

var<workgroup> As: array<f32, 1024>; // [BK][BM]
var<workgroup> Bs: array<f32, 1024>; // [BK][BN]

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row0 = wg.y * BM;
    let col0 = wg.x * BN;
    let tid = lid.y * 16u + lid.x;
    let a_base = p.a_off + wg.z * p.a_bs;
    let b_base = p.b_off + wg.z * p.b_bs;

    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) {
        acc[i] = 0.0;
    }

    for (var k0 = 0u; k0 < p.k; k0 += BK) {
        for (var e = 0u; e < 4u; e++) {
            let idx = tid + e * 256u;
            // A tile: consecutive invocations walk k (contiguous for row-major A).
            let mm = idx / BK;
            let ka = idx % BK;
            let gr = row0 + mm;
            let gka = k0 + ka;
            var av = 0.0;
            if (gr < p.m && gka < p.k) {
                av = A[a_base + gr * p.a_rs + gka * p.a_cs];
            }
            As[ka * BM + mm] = av;
            // B tile: consecutive invocations walk n (contiguous for row-major B).
            let kb = idx / BN;
            let nn = idx % BN;
            let gkb = k0 + kb;
            let gc = col0 + nn;
            var bv = 0.0;
            if (gkb < p.k && gc < p.n) {
                bv = B[b_base + gkb * p.b_rs + gc * p.b_cs];
            }
            Bs[kb * BN + nn] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < BK; kk++) {
            var a: array<f32, 4>;
            var b: array<f32, 4>;
            for (var i = 0u; i < 4u; i++) {
                a[i] = As[kk * BM + lid.y * 4u + i];
                b[i] = Bs[kk * BN + lid.x * 4u + i];
            }
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acc[i * 4u + j] += a[i] * b[j];
                }
            }
        }
        workgroupBarrier();
    }

    let c_base = p.c_off + wg.z * p.c_bs;
    for (var i = 0u; i < 4u; i++) {
        let r = row0 + lid.y * 4u + i;
        if (r >= p.m) {
            continue;
        }
        for (var j = 0u; j < 4u; j++) {
            let c = col0 + lid.x * 4u + j;
            if (c < p.n) {
                let idx = c_base + r * p.n + c;
                if (p.accumulate == 1u) {
                    C[idx] = C[idx] + acc[i * 4u + j];
                } else {
                    C[idx] = acc[i * 4u + j];
                }
            }
        }
    }
}
