# FerrumLM

**FerrumLM** (`ferrum-lm`) is a decoder-only Large Language Model engine written from
scratch in Rust. It does not call into PyTorch, candle, ndarray or BLAS. It covers the whole lifecycle of a small
Llama-3 / Qwen-style model:

| Stage          | Crate               | What it does                                                                 |
| -------------- | ------------------- | ---------------------------------------------------------------------------- |
| Tokenization   | `ferrum-tokenizer`  | Byte-level BPE trainer (Rayon-parallel), rank-ordered encoder, O(1) decoder |
| Math           | `ferrum-tensor`     | Strided `f32` tensors, broadcasting, SGEMM matmul, reverse-mode autograd     |
| Architecture   | `ferrum-model`      | RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, `FerrumForCausalLM`          |
| Training       | `ferrum-train`      | Token-stream DataLoader, cross-entropy, AdamW, cosine LR, SafeTensors I/O    |
| Inference      | `ferrum-infer`      | Pre-allocated KV-cache, prefill/decode split, temperature/top-k/top-p        |
| Interface      | `ferrum-cli`        | `train-tok`, `pretrain`, `chat`, `bench`                                     |

## Quickstart

```bash
# 1. Build & test everything
cargo test --workspace --release

# 2. Train a byte-level BPE tokenizer
cargo run --release -p ferrum-cli -- train-tok \
    --input corpus.txt --vocab-size 4096 --out tokenizer.json

# 3. Pre-train a model (tiny preset for a quick run; nano/small for real runs)
cargo run --release -p ferrum-cli -- pretrain \
    --data corpus.txt --tokenizer tokenizer.json --preset tiny \
    --steps 200 --batch-size 8 --seq-len 64 --out-dir checkpoints/

# 4. Chat / complete a prompt with KV-cached streaming generation
cargo run --release -p ferrum-cli -- chat \
    --checkpoint checkpoints/ --tokenizer tokenizer.json \
    --prompt "Once upon a time" --max-tokens 100 --temp 0.8 --top-k 40 --top-p 0.95

# 5. Benchmark prefill latency, decode throughput and KV-cache footprint
cargo run --release -p ferrum-cli -- bench --preset nano --prompt-len 128 --gen-tokens 128
```

## Architecture summary

```text
ferrum-cli
 ├── tokenizer
 ├── train ──▶ model ──▶ tensor
 │     └────▶ tokenizer
 └── infer ──▶ model ──▶ tensor
       └────▶ tokenizer
```

* **Model:** token embedding → N × pre-norm blocks
  (`x + GQA(RMSNorm(x))`, then `x + SwiGLU(RMSNorm(x))`) → final RMSNorm → untied `lm_head`.
* **Training path:** every op builds a node in a dynamic autograd graph. `loss.backward()`
  sorts the graph topologically and runs each node's analytical backward closure in reverse order.
* **Inference path:** a separate kernel path works on raw slices. It reads the same weights
  and keeps K/V in a static cache sized `[max_seq_len, n_kv_heads, d_head]` per layer. After
  the first call, the decode loop allocates nothing on the heap.
* **Checkpoints:** `model.safetensors` plus `config.json`, with Llama-style tensor names.

### Presets

| Preset      | Layers | d_model | Q heads | KV heads | FFN  | Context | Default vocab | Params  |
| ----------- | ------ | ------- | ------- | -------- | ---- | ------- | ------------- | ------- |
| `tiny`      | 2      | 64      | 4       | 2        | 128  | 128     | 512           | 0.14M   |
| `nano`      | 6      | 384     | 6       | 2        | 1024 | 512     | 8192          | 15.73M  |
| `small`     | 8      | 512     | 8       | 2        | 1536 | 1024    | 20480         | 45.10M  |

During `pretrain`, the vocabulary size always comes from the tokenizer you pass in.

## Hardware notes

The project targets a Linux workstation with a multi-core CPU and a 4 GB GPU
(RTX 2050-class). The current compute backend is **CPU only**: SGEMM comes from the
pure-Rust `matrixmultiply` crate, and Rayon spreads row-wise kernels across cores.
Training micro-batches and KV-cache buffers are sized so that the same workloads
would fit in 4 GB of VRAM. The budgets are in [`docs/01-architecture.md`](docs/01-architecture.md).

### Measured performance

`ferrum-cli bench --prompt-len 128 --gen-tokens 128` on a 16-thread Linux workstation (CPU backend, release build):

| Preset | Prefill (128 tok) | Decode         | KV-cache |
| ------ | ----------------- | -------------- | -------- |
| nano   | 28 ms (4.6k tok/s) | 403 tok/s (2.5 ms/token) | 3.15 MB |
| small  | 53 ms (2.4k tok/s) | 155 tok/s (6.4 ms/token) | 8.39 MB |

These figures depend on the machine. Run `bench` to measure your own.

## Testing

`cargo test --workspace` runs 96 unit tests, including:

* finite-difference gradient checks for every autograd op and fused kernel (RMSNorm, RoPE, cross-entropy),
* a SafeTensors round trip and a tiny-model overfit (loss < 0.05),
* prefill + decode logits matching the uncached forward pass to within `1e-4`,
* a counting global allocator proving that the decode loop makes zero heap allocations.

## Documentation

1. [Architecture](docs/01-architecture.md)
2. [Tokenizer](docs/02-tokenizer.md)
3. [Tensor & Autograd](docs/03-tensor-autograd.md)
4. [Transformer Blocks](docs/04-transformer-blocks.md)
5. [Training Pipeline](docs/05-training-pipeline.md)
6. [Inference & KV-Cache](docs/06-inference-kv-cache.md)

## License

MIT. See [LICENSE](LICENSE).
