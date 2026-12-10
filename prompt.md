# Task: Build FerrumLM — A Complete Decoder-Only LLM Engine from Scratch in Rust

You are a Senior Systems & ML Infrastructure Engineer. Build **FerrumLM** (`ferrum-lm`), a modular, memory-safe, zero-bloat Large Language Model engine in Rust from scratch—covering Byte-Level BPE tokenization, strided tensor operations with reverse-mode autograd, a modern Llama-3/Qwen-style Transformer (RMSNorm, RoPE, GQA, SwiGLU), a pre-training loop with AdamW & SafeTensors checkpointing, a KV-cached Prefill/Decode inference runtime, a unified CLI, and complete engineering documentation in `docs/`.

---

## 1. Environment & Target Constraints
- **Language & Edition:** Rust 2021 (`cargo` workspace).
- **Target Hardware:** Linux workstation with an NVIDIA RTX 2050 (4GB VRAM) and multi-core CPU.
- **Memory Discipline:** Keep training micro-batches and KV-Cache allocations strictly bounded to fit comfortably within 4GB VRAM / system RAM. Zero heap allocations inside the decode token loop.
- **No Shortcuts / No Stubs:** Every crate must compile cleanly (`cargo check --workspace` and `cargo test --workspace`) with real, working implementations and unit/integration tests—no `todo!()` or placeholder functions.

---

## 2. Exact Repository & Workspace Layout

Create the following workspace structure:

```text
ferrum-lm/
├── Cargo.toml                  # Workspace manifest & shared dependency versions
├── README.md                   # Project overview, quickstart commands, architecture summary
├── docs/                       # Comprehensive architecture & engineering docs
│   ├── 01-architecture.md
│   ├── 02-tokenizer.md
│   ├── 03-tensor-autograd.md
│   ├── 04-transformer-blocks.md
│   ├── 05-training-pipeline.md
│   └── 06-inference-kv-cache.md
├── crates/
│   ├── tokenizer/              # Byte-Level BPE trainer, encoder, decoder
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   ├── tensor/                 # Strided Tensor storage, matmul, autograd tape
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   ├── model/                  # RMSNorm, RoPE, GQA, SwiGLU, LlamaBlock, ModelConfig
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   ├── train/                  # Streaming DataLoader, CrossEntropy, AdamW, SafeTensors I/O
│   │   ├── Cargo.toml
│   │   └── src/lib.rs
│   └── infer/                  # Pre-allocated KV-Cache, Prefill/Decode engine, Samplers
│       ├── Cargo.toml
│       └── src/lib.rs
└── bin/
    └── ferrum-cli/             # Unified CLI: `train-tok`, `pretrain`, `chat`, `bench`
        ├── Cargo.toml
        └── src/main.rs
```

### Crate Dependency DAG

```text
ferrum-cli
 ├── tokenizer
 ├── train ──▶ model ──▶ tensor
 └── infer ──▶ model ──▶ tensor
```

---

## 3. Detailed Technical Specifications per Component

### A. `docs/` Folder Documentation

Populate all 6 Markdown files in `docs/` with thorough technical specifications, equations, memory layout diagrams, and API contracts:

1. `docs/01-architecture.md`: Crate DAG, zero-allocation decode principles, SafeTensors interoperability, and 4GB VRAM target profiles.
2. `docs/02-tokenizer.md`: Byte-Level BPE design (`0..=255` raw bytes, `256..=258` special tokens `<BOS>`, `<EOS>`, `<PAD>`, `259..V` learned merges), Rayon parallel pair counting, merge-rank encoding, and $O(1)$ lookup decoding.
3. `docs/03-tensor-autograd.md`: Strided `Tensor` struct (`Arc<RwLock<Vec<f32>>>`, `grad`, `shape`, `strides`, `BackwardOp`), topological post-order `backward()` traversal, gradient accumulation across residual branches, and `no_grad` inference mode.
4. `docs/04-transformer-blocks.md`: Hyperparameter presets (`Nano-15M`: 6 layers, `d_model=384`, 6 Q-heads, 2 KV-heads, `ffn=1024`, `ctx=512`; `Small-45M`: 8 layers, `d_model=512`, 8 Q-heads, 2 KV-heads, `ffn=1536`, `ctx=1024`), plus exact formulations for RMSNorm, RoPE ($\theta = 10000.0$), GQA, and SwiGLU.
5. `docs/05-training-pipeline.md`: Shifted next-token Cross-Entropy loss (numerically stable Log-Softmax), decoupled AdamW ($\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$, weight decay $0.1$ on 2D weights only), linear warmup (5%) + cosine decay (`3e-4` to `3e-5`), global L2 gradient norm clipping (`1.0`), and `.safetensors` + `config.json` checkpointing.
6. `docs/06-inference-kv-cache.md`: Prefill vs. Decode execution split, static KV-Cache memory equation ($2 \times N_{\text{layers}} \times H_{kv} \times d_{\text{head}} \times T_{\text{max}} \times 4\text{ bytes} = 8.39\text{ MB}$ for Small-45M), and Temperature $\rightarrow$ Top-K $\rightarrow$ Top-P $\rightarrow$ Multinomial sampling pipeline.

### B. `crates/tokenizer`

* Implement `ByteLevelBpeTokenizer`:
* Base vocabulary: IDs `0..=255` mapped to single bytes `0x00..=0xFF`.
* Special tokens: `<BOS>` (`256`), `<EOS>` (`257`), `<PAD>` (`258`).
* Regex-based pre-tokenization (`regex` crate) to split words, contractions, numbers, and punctuation before BPE merging.
* Parallel pair-frequency counting using `rayon` during `train(corpus: &str, vocab_size: usize)`.
* Ordered merge table `Vec<(u32, u32, u32)>` and `HashMap<(u32, u32), (u32, usize)>` (mapping pair to `(new_id, rank)`).
* `encode(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32>` replaying merges in strict rank order.
* `decode(&self, ids: &[u32]) -> String` using direct `vocab[id]` byte concatenation and `String::from_utf8_lossy`.
* `save(&self, path: &Path)` and `load(path: &Path)` via `serde_json`.

### C. `crates/tensor`

* Implement a clean, self-contained strided `Tensor` and reverse-mode autograd engine:
* `Tensor` wraps `Arc<RwLock<TensorInner>>` containing `data: Vec<f32>`, `grad: Option<Vec<f32>>`, `shape: Vec<usize>`, `strides: Vec<usize>`, `requires_grad: bool`, and `op: Option<BackwardOp>`.
* Thread-local or scoped `no_grad()` guard to disable graph construction during inference.
* Core ops with analytical backward closures:
* Elementwise `add`, `sub`, `mul`, `scale` (with broadcasting support).
* Matrix multiplication `matmul` (`[M, K] @ [K, N]` and batched `[B, M, K] @ [B, K, N]`), accelerated via `matrixmultiply` crate.
* Activations & reductions: `silu`, `softmax` (last dim, max-shifted for numerical stability), `log_softmax`, `sum`, `mean`, `transpose`, `reshape`.
* `embedding_lookup(weights: &Tensor, indices: &[u32]) -> Tensor` with sparse gradient scatter-add in backward.
* `backward(&self)`: topological sort of the computation graph, initializing root `grad` to `1.0` and accumulating gradients in reverse topological order.
* Numerical finite-difference gradient check tests (`eps = 1e-4`) verifying autograd accuracy on `matmul`, `silu`, `softmax`, and broadcasted `add`/`mul`.

### D. `crates/model`

* Define `ModelConfig` (with `ModelConfig::nano_15m()`, `ModelConfig::small_45m()`, and `ModelConfig::tiny_test()` for fast unit tests).
* Implement modern decoder-only modules using `crates/tensor`:
* `RMSNorm`: learnable `gamma` `[d_model]`, $\epsilon = 10^{-5}$.
* `RoPE`: precomputed `cos` and `sin` frequency tables `[max_seq_len, d_head / 2]` rotating $(x_{2i}, x_{2i+1})$ pairs in $Q$ and $K$.
* `GroupedQueryAttention`: separate `wq`, `wk`, `wv`, `wo` projections (no bias), repeating KV heads `n_q_heads / n_kv_heads` times, causal attention mask, and optional `KvCache` integration for single-token decode.
* `SwiGLU`: `w_gate`, `w_up`, `w_down` projections computing `(silu(x @ w_gate) * (x @ w_up)) @ w_down`.
* `TransformerBlock` & `FerrumForCausalLM`: token embeddings $\rightarrow N \times$ pre-norm blocks $\rightarrow$ final `RMSNorm` $\rightarrow$ `lm_head` projection `[B, T, vocab_size]`.

### E. `crates/train`

* `TextDataset`: tokenizes raw text files into contiguous `u32` token streams and yields `(input_ids, target_ids)` batches of shape `[B, T]`.
* `cross_entropy_loss(logits: &Tensor, targets: &[u32], ignore_index: u32) -> Tensor`: differentiable token-level cross-entropy loss.
* `AdamW`: tracks first moment $m$, second moment $v$, and step count $t$ per parameter; applies decoupled weight decay only to 2D tensors; implements `clip_grad_norm(params, max_norm: f32)` and `CosineScheduler` (linear warmup + cosine decay).
* Checkpointing: serialize and deserialize all named model tensors using the `safetensors` crate alongside `config.json`.

### F. `crates/infer`

* `KvCache`: pre-allocated buffers for `k_cache` and `v_cache` per layer with shape `[max_seq_len, n_kv_heads, d_head]`, tracking current sequence offset `pos`.
* `Sampler`: configurable `temperature`, `top_k`, `top_p`, and seeded `StdRng` (`rand` crate).
* `InferenceEngine`:
* `prefill(&mut self, prompt_tokens: &[u32]) -> Vec<f32>`: runs full prompt through all layers, populates `KvCache[0..P]`, returns final-position logits.
* `decode_step(&mut self, token: u32, pos: usize) -> Vec<f32>`: runs 1 token at `pos`, appends to `KvCache`, returns logits.
* `generate_stream(&mut self, prompt: &str, max_tokens: usize, callback: impl FnMut(&str))`: end-to-end streaming generation loop stopping on `<EOS>` or `max_tokens`.

### G. `bin/ferrum-cli`

Build a clean CLI using `clap` (derive API) with 4 subcommands:

1. `ferrum-cli train-tok --input <corpus.txt> --vocab-size <usize> --out <tokenizer.json>`
2. `ferrum-cli pretrain --data <corpus.txt> --tokenizer <tokenizer.json> --preset <tiny|nano|small> --steps <usize> --batch-size <usize> --seq-len <usize> --out-dir <checkpoints/>`
3. `ferrum-cli chat --checkpoint <checkpoints/> --tokenizer <tokenizer.json> --prompt <text> --max-tokens <usize> --temp <f32> --top-k <usize> --top-p <f32>`
4. `ferrum-cli bench --preset <nano|small> --prompt-len <usize> --gen-tokens <usize>` (measures prefill ms, decode tokens/sec, and KV-cache memory footprint).

---

## 4. Execution & Verification Order

Execute step-by-step and verify each stage before moving to the next:

1. Initialize the Cargo workspace (`Cargo.toml`) and write all 6 documentation files in `docs/` + `README.md`.
2. Implement `crates/tokenizer` + unit tests (round-trip encode/decode on UTF-8, code, and punctuation; BPE merge order).
3. Implement `crates/tensor` + finite-difference gradient verification tests.
4. Implement `crates/model` + forward/backward shape & RoPE/GQA tests.
5. Implement `crates/train` + SafeTensors save/load round-trip test and a mini overfitting test proving loss converges near zero on a small sequence.
6. Implement `crates/infer` + test verifying that `prefill` + `decode_step` with `KvCache` produces identical logits (within `1e-4`) to a full uncached forward pass.
7. Implement `bin/ferrum-cli`, run `cargo test --workspace`, and execute an end-to-end smoke test (`train-tok` $\rightarrow$ `pretrain` for 20 steps on a sample text $\rightarrow$ `chat` $\rightarrow$ `bench`).
