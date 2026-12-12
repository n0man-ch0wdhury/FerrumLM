// embed: OUT[t · d + i] = W[i, IDS[t]] for t < n, i < d, where W is the [d, V] embedding
// matrix at w_off (in the format's offset units, see ferrum-gpu's weights.rs).
// p0 = n · d, p1 = d, p2 = w_off, p3 = V
//
// The table is stored transposed, [d, V], like the output head: a token's embedding is a
// column, so quantization groups run along d within one token, and a model whose output
// head is tied to its embeddings needs only one copy of the matrix.
//
// ferrum-gpu builds one module per weight format: the W binding's element type and the
// loaders (inserted at the loaders marker) differ.

struct Params {
    p0: u32, p1: u32, p2: u32, p3: u32,
    p4: u32, p5: u32, p6: u32, p7: u32,
}

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> em_ids: array<u32>;
@group(0) @binding(2) var<storage, read> wp: array<f32>; // FERRUM_W_BINDING
@group(0) @binding(3) var<storage, read_write> em_out: array<f32>;

// FERRUM_W_LOADERS

@compute @workgroup_size(256, 1, 1)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.p0) {
        return;
    }
    let t = idx / p.p1;
    let i = idx % p.p1;
    em_out[idx] = load_w(p.p2, i, em_ids[t], p.p3, p.p1);
}
