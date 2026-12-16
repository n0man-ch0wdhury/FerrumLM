# FerrumLM

**FerrumLM** (`ferrum-lm`) is a decoder-only Large Language Model engine written from
scratch in Rust. It does not call into PyTorch, candle, ndarray or BLAS. It runs on the **GPU** (Vulkan, Metal
or DX12 through `wgpu`) whenever one can be used, and on the CPU only when it cannot. It covers the whole lifecycle
of a small Llama-3 / Qwen-style model, and runs pretrained models such as SmolLM2,
Qwen2.5 and Llama 3.2 from their Hugging Face files:

| Stage          | Crate               | What it does                                                                 |
| -------------- | ------------------- | ---------------------------------------------------------------------------- |
| Tokenization   | `ferrum-tokenizer`  | Byte-level BPE trainer (Rayon-parallel), rank-ordered encoder, O(1) decoder |
| GPU            | `ferrum-gpu`        | wgpu device selection, WGSL SGEMM/GEMV, attention and norm kernels          |
| Math           | `ferrum-tensor`     | Strided `f32` tensors, broadcasting, GPU/CPU matmul, reverse-mode autograd   |
| Architecture   | `ferrum-model`      | RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, `FerrumForCausalLM`          |
| Quantization   | `ferrum-quant`      | `Q8_0`/`Q4_0` block formats, integer dot products (AVX2), quantized matmul   |
| KV paging      | `ferrum-kv`         | Fixed page pool, per-sequence page tables, `Q8_0` pages, attention over pages |
| Training       | `ferrum-train`      | Token-stream DataLoader, cross-entropy, AdamW, cosine LR, SafeTensors I/O, Hugging Face Llama/Qwen2 import |
| Inference      | `ferrum-infer`      | GPU-resident or CPU KV-cache, prefill/decode split, sampling, chat templates |
| Serving        | `ferrum-serve`      | OpenAI-compatible HTTP API: continuous batching, streaming, prefix reuse     |
| Interface      | `ferrum-cli`        | `train-tok`, `tokenize`, `pretrain`, `eval`, `chat`, `serve`, `bench`        |

## Run a pretrained model

```bash
M=SmolLM2-135M-Instruct
for f in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors; do
  curl -fL --create-dirs -o $M/$f https://huggingface.co/HuggingFaceTB/$M/resolve/main/$f
done
cargo run --release -p ferrum-cli -- chat --model $M --prompt "What is the capital of France?"
```

`chat` and `eval` take a Hugging Face Llama or Qwen2 model directory (weights in bf16, f16
or f32, and its own `tokenizer.json`) as well as FerrumLM checkpoints. On the GPU, `chat`
streams the weights from disk into the chosen format (`--gpu-weights f16|q8|q4|q4g16`)
without an f32 copy in memory, so SmolLM2-1.7B runs on a 4 GB GPU in `q8` or `q4`. Chat
models get their ChatML or Llama 3 prompt automatically (`--chat-template`, `--system`).
Supported models, the conversions and how they were verified:
[docs/08](docs/08-pretrained-models.md).

`serve` takes the same options and answers OpenAI-compatible requests
([docs/10](docs/10-serving.md)):

```bash
cargo run --release -p ferrum-cli -- serve --model $M
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

## Train your own

```bash
# 1. Build & test everything
cargo test --workspace --release

# 2. Train a byte-level BPE tokenizer
cargo run --release -p ferrum-cli -- train-tok \
    --input corpus.txt --vocab-size 4096 --out tokenizer.json

# 2b. Optional, for large corpora: tokenize once into a memory-mapped token file, then
#     pass --data corpus.bin to pretrain and eval
cargo run --release -p ferrum-cli -- tokenize \
    --input corpus.txt --tokenizer tokenizer.json --out corpus.bin

# 3. Pre-train a model (tiny preset for a quick run; nano/small for real runs)
cargo run --release -p ferrum-cli -- pretrain \
    --data corpus.txt --tokenizer tokenizer.json --preset tiny \
    --steps 200 --batch-size 8 --seq-len 64 --out-dir checkpoints/

#    Add --save-every N to checkpoint during the run, and --resume to continue an
#    interrupted run from --out-dir. --doc-separator '<|endoftext|>' keeps blank lines
#    (paragraph breaks) inside documents; the default separator is a blank line.
#    --grad-accum N trains on N micro-batches per step: an N× larger effective batch with
#    the memory of one micro-batch.
#    The last 5% of the corpus is held out (--val-fraction) and the validation loss and
#    perplexity are printed every --eval-every steps and at the end.

# 3b. Loss and perplexity of a checkpoint on any text file
cargo run --release -p ferrum-cli -- eval \
    --model checkpoints/ --tokenizer tokenizer.json --data heldout.txt --seq-len 64

# 4. Chat / complete a prompt with KV-cached streaming generation
cargo run --release -p ferrum-cli -- chat \
    --model checkpoints/ --tokenizer tokenizer.json \
    --prompt "Once upon a time" --max-tokens 100 --temp 0.8 --top-k 40 --top-p 0.95

#    chat and bench keep GPU weights in f16 by default: --gpu-weights f32 for exact
#    parity with the CPU, q8 for 8-bit weights (nearly lossless, faster), q4 for 4-bit
#    (smallest and fastest, less accurate) or q4g16 (4-bit with twice the scales: a little
#    larger and slower than q4, more accurate). See docs/07 §6.
#    --cpu-weights q8_0|q4_0 runs a Hugging Face model on the CPU with quantized weights
#    (3-5x faster, less memory); --kv-cache f16|q8 shrinks the KV-cache. See docs/09.
#    --draft-model DIR speeds up a large model with a small one that shares its vocabulary
#    (25-86% faster for SmolLM2-1.7B on an RTX 2050 with short prompts, little with long
#    ones), with the same output. See docs/11 for when it pays. serve takes it too, and uses
#    it while one or two requests run (docs/10 §2).

# 5. Benchmark prefill latency, decode throughput and KV-cache footprint
cargo run --release -p ferrum-cli -- bench --preset nano --prompt-len 128 --gen-tokens 128
```

Every subcommand takes `--device auto|gpu|cpu`. `FERRUM_DEVICE` sets the same thing, and
`auto` is the default. `auto` uses the GPU and falls back to the CPU only when no hardware
GPU can be opened. `gpu` makes a missing GPU an error. The chosen device is printed at
start-up. If the GPU fails during inference (for example out of memory on a longer prompt),
the engine prints a warning and continues on the CPU, rebuilding the KV-cache from the
tokens seen so far. Building requires Rust 1.90 or newer.

## Architecture summary

```text
ferrum-cli
 ├── tokenizer
 ├── train ──▶ model ──▶ tensor ──▶ gpu
 │     └────▶ tokenizer
 ├── serve ──▶ infer
 └── infer ──▶ model ──▶ tensor ──▶ gpu
       ├────▶ kv ──▶ model, quant
       ├────▶ quant
       ├────▶ gpu
       └────▶ tokenizer
```

* **Model:** token embedding → N × pre-norm blocks
  (`x + GQA(RMSNorm(x))`, then `x + SwiGLU(RMSNorm(x))`) → final RMSNorm → untied `lm_head`.
* **Training path:** every op builds a node in a dynamic autograd graph. `loss.backward()`
  sorts the graph topologically and runs each node's analytical backward closure in reverse order.
  Every matrix product, forward and backward, runs on the GPU when one is available.
* **Inference path (GPU):** weights, activations and the KV-cache stay in device memory.
  Each decode step replays a pre-recorded plan of compute dispatches, and only the token
  id and one row of logits cross the bus.
* **Inference path (CPU):** slice kernels over the same weights, with a static KV-cache
  sized `[max_seq_len, n_kv_heads, d_head]` per layer. After the first call, the decode
  loop allocates nothing on the heap. `--cpu-weights` swaps in a runner over
  block-quantized weights, and `--kv-cache q8` a paged 8-bit cache.
* **Attention (training):** one fused causal GQA op with an analytical backward pass. It
  keeps only the `[B, H, T, T]` probabilities and needs no mask tensor or repeated K/V.
* **Checkpoints:** `model.safetensors` plus `config.json`, with Llama-style tensor names.
  `pretrain` also keeps a resumable set (weights, AdamW moments, step) under `train-state/`,
  committed through a `LATEST` pointer. A crash mid-save resumes from the previous save.

### Presets

| Preset      | Layers | d_model | Q heads | KV heads | FFN  | Context | Default vocab | Params  |
| ----------- | ------ | ------- | ------- | -------- | ---- | ------- | ------------- | ------- |
| `tiny`      | 2      | 64      | 4       | 2        | 128  | 128     | 512           | 0.14M   |
| `nano`      | 6      | 384     | 6       | 2        | 1024 | 512     | 8192          | 15.73M  |
| `small`     | 8      | 512     | 8       | 2        | 1536 | 1024    | 20480         | 45.10M  |

During `pretrain`, the vocabulary size always comes from the tokenizer you pass in.

## Hardware notes

The project targets a Linux workstation with a multi-core CPU and a 4 GB GPU
(RTX 2050-class). The GPU backend uses `wgpu`, so it runs on NVIDIA through the Vulkan
driver and also on AMD and Intel GPUs, with no CUDA toolkit needed. Software
rasterisers such as llvmpipe are never chosen. When no hardware GPU is usable, SGEMM
comes from the pure-Rust `matrixmultiply` crate, and Rayon spreads row-wise kernels
across cores. Training micro-batches and KV-cache buffers are sized to fit in 4 GB of
VRAM. The budgets are in [`docs/01-architecture.md`](docs/01-architecture.md), and the
GPU design is in [`docs/07-gpu-backend.md`](docs/07-gpu-backend.md).

> On a hybrid-graphics laptop the NVIDIA GPU must be visible to Linux, with its driver
> installed and the Vulkan ICD present. If `ferrum-cli` reports an integrated or
> CPU-only device, check `vulkaninfo --summary`.

### Measured performance

`ferrum-cli --device <d> bench --prompt-len 128 --gen-tokens 128`, release build. GPU: NVIDIA
GeForce RTX 2050 (4 GB, Vulkan). CPU: 12 threads. Both were measured in the same session:

| Preset | GPU prefill | GPU decode | CPU prefill | CPU decode | KV-cache |
| ------ | ----------- | ---------- | ----------- | ---------- | -------- |
| nano   | 5.5 ms      | 626 tok/s  | 32 ms       | 372 tok/s  | 3.15 MB  |
| small  | 9.8 ms      | 310 tok/s  | 68 ms       | 145 tok/s  | 8.39 MB  |

Device-resident SGEMM (`cargo run --release -p ferrum-gpu --example matmul_bench`) reaches
about 1.3–2.2 TFLOP/s on this card. Training also runs faster on the GPU for the `nano` and
`small` presets (about 1.1–1.3×), even though each training matmul still round-trips
through host memory. Evaluation (`eval`, and validation during `pretrain`) stays on the GPU
and is about 10× faster than one operation at a time. These figures depend on the machine, so run `bench` to measure your own.

## Testing

`cargo test --workspace` runs 148 unit tests, including:

* finite-difference gradient checks for every autograd op and fused kernel (RMSNorm, RoPE,
  cross-entropy, causal attention), and the fused attention matching the unfused graph,
* a SafeTensors round trip, a tiny-model overfit (loss < 0.05), and a save/resume run that is
  bit-identical to an uninterrupted one,
* incremental BPE training producing exactly the merges of a full recount,
* prefill + decode logits matching the uncached forward pass to within `1e-4`,
* GPU kernels (SGEMM, GEMV, RMSNorm, RoPE, attention, SwiGLU) checked against CPU references,
  the GPU engine matching CPU logits to within `1e-4` (also after a mid-sequence GPU failure
  falls back to the CPU), and dispatches beyond device limits being rejected,
* a counting global allocator proving that the CPU decode loop makes zero heap allocations.

GPU tests print a skip message on machines without a usable GPU. Set `FERRUM_REQUIRE_GPU=1`
to make a missing GPU fail those tests instead (for CI runners that are meant to have one).

Without a GPU, the GPU code can still be tested on Mesa's software Vulkan driver (lavapipe,
package `mesa-vulkan-drivers`). Software adapters are never chosen by default, so opt in:

```bash
FERRUM_ALLOW_SOFTWARE_GPU=1 FERRUM_REQUIRE_GPU=1 cargo test --workspace --release
```

GPU reductions use subgroup operations when the adapter has them; `FERRUM_GPU_SUBGROUPS=0`
forces the shared-memory fallback.

CI (`.github/workflows/ci.yml`) runs fmt, clippy, docs, the tests on the CPU and on
lavapipe (with and without subgroups), a build on the minimum Rust (1.90), Windows and macOS, and `cargo deny`.

## Documentation

1. [Architecture](docs/01-architecture.md)
2. [Tokenizer](docs/02-tokenizer.md)
3. [Tensor & Autograd](docs/03-tensor-autograd.md)
4. [Transformer Blocks](docs/04-transformer-blocks.md)
5. [Training Pipeline](docs/05-training-pipeline.md)
6. [Inference & KV-Cache](docs/06-inference-kv-cache.md)
7. [GPU Backend](docs/07-gpu-backend.md)
8. [Running Pretrained Models](docs/08-pretrained-models.md)
9. [Quantization & Long Context](docs/09-quantization-and-long-context.md)
10. [Serving over HTTP](docs/10-serving.md)
11. [Speculative Decoding](docs/11-speculative-decoding.md)
12. [150 Interview Questions](docs/12-interview-questions.md)
13. [Batched Decoding](docs/13-batched-decoding.md)

## License

MIT. See [LICENSE](LICENSE).
