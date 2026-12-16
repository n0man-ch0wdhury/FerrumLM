# 05 — Training Pipeline

Crate: `crates/train` (`ferrum-train`)

```text
corpus.txt ─▶ TextDataset ─▶ (input_ids, target_ids) [B,T]
                                   │
                                   ▼
               model.forward ─▶ logits [B,T,V] ─▶ cross_entropy_loss ─▶ loss
                                                                         │
                         loss.backward() ◀────────────────────────────────┘
                                   │
               clip_grad_norm(1.0) ─▶ lr = CosineScheduler(step) ─▶ AdamW.step ─▶ zero_grad
                                   │
          every N steps / at the end: save_training_state(dir)   (--resume reloads it)
```

## 1. `TextDataset`: streaming next-token batches

```rust
TextDataset::from_file(path, &tokenizer, seq_len, batch_size, seed) -> Result<Self>
TextDataset::from_file_with_separator(path, &tokenizer, separator, seq_len, batch_size, seed) -> Result<Self>
TextDataset::from_tokens(tokens: Vec<u32>, seq_len, batch_size, seed) -> Result<Self>
dataset.next_batch() -> (Vec<u32> /*inputs B·T*/, Vec<u32> /*targets B·T*/)
```

The file is encoded once into one contiguous `Vec<u32>` stream. It is split into documents
on a separator, by default a blank line (`DEFAULT_DOC_SEPARATOR = "\n\n"`). Each trimmed
document is wrapped as `<BOS>` (256) … `<EOS>` (257). With the default separator the model
never sees a blank line, so it cannot learn paragraph breaks. For corpora with multi-paragraph
documents, delimit them with a string that never appears inside one and pass it as
`pretrain --doc-separator '<|endoftext|>'`, which keeps blank lines inside documents. The leading
`<BOS>` matches inference, which encodes every prompt with `<BOS>` first, so generation
starts from a token the model was trained on. Each sample is a window
of `T + 1` tokens starting at a random offset `o`:

```text
stream:   … t_o  t_{o+1}  t_{o+2}  …  t_{o+T−1}  t_{o+T} …
inputs:       t_o  t_{o+1}  …           t_{o+T−1}
targets:      t_{o+1}  t_{o+2}  …       t_{o+T}            (shifted by one)
```

Offsets come from a seeded `StdRng`, so runs are reproducible. A batch is `B` windows laid
out row-major as `[B, T]`. Only `2·B·T` `u32`s are materialised per batch, whatever the
corpus size. The stream must hold at least `T + 1` tokens.

### Token files: large corpora

```rust
tokenize_file(input, &tokenizer, separator, output) -> Result<u64>
TextDataset::from_token_file(path, vocab_size, seq_len, batch_size, seed) -> Result<Self>
```

`from_file` reads the whole text into memory and tokenizes it on every run. For large
corpora, `ferrum-cli tokenize` runs `tokenize_file` once instead. It reads the text in
64 MB blocks and cuts each block at its last document separator, so documents are wrapped
exactly as `tokenize_documents` would wrap them, and memory stays bounded whatever the
corpus size. The token file is a 16-byte header (magic `FERRTOK1`, vocabulary size as a
little-endian `u32`, a reserved `u32`) followed by little-endian `u32` ids.

`from_token_file` memory-maps it. It checks the vocabulary size against the tokenizer and
checks every id once, then samples batches straight from the map. Only the pages that
batches touch are read, and the OS can evict them. `pretrain` and `eval` recognise a token
file by its magic, so `--data` takes either kind of file. On a 104 MB text corpus
(41.8M tokens), starting training from the token file takes 0.25 s at 181 MB peak RSS,
against 1.4 s and 543 MB from text.

### Validation

```rust
dataset.split_validation(fraction) -> Result<Vec<u32>>
evaluate(&model, tokens, seq_len, batch_size, max_windows) -> Result<EvalStats { loss, perplexity, tokens }>
```

`split_validation` moves the last `fraction` of the stream out of the training set. The cut
is moved forward to the next `<BOS>`, so the two sets share no document. `evaluate` cuts the
held-out stream into non-overlapping `T`-token windows and runs them under `no_grad`, so
it builds no graph and leaves gradients untouched. It reports the token-weighted mean
cross-entropy and its exponential, the perplexity. With `max_windows` it evaluates that many
evenly spaced windows.

On a GPU, `evaluate` copies the weights there once, and a batch then runs without leaving it (`GpuModel` in
`crates/train/src/gpu.rs`, see [docs/07](07-gpu-backend.md) §3). Only the loss of each token comes back. If the weights do not fit in GPU memory
in f32, it prints a note and runs the model operation by operation, as training does.

`pretrain` holds out `--val-fraction` (default 5%). Every `--eval-every` steps it evaluates
`--eval-windows` windows, and at the end it evaluates the whole held-out set. When the
validation loss rises while the training loss keeps falling, the model is overfitting.
`ferrum-cli eval` reports the same numbers for any checkpoint on any text file.

## 2. Cross-entropy with a stable log-softmax

```rust
cross_entropy_loss(logits: &Tensor /*[B,T,V] or [N,V]*/, targets: &[u32], ignore_index: u32) -> Tensor /*scalar*/
```

For row `n` with logits `z ∈ ℝ^V` and target `y`:

```text
m          = max_j z_j
log p_y    = z_y − m − log Σ_j exp(z_j − m)          (log-sum-exp trick)
loss       = −(1/N_valid) Σ_{n: y_n ≠ ignore} log p_{y_n}
```

The sum over `j` is in f64. Most of its terms are tiny, and an f32 sum loses part of them: with the 151,936 tokens
of Qwen2.5, it made the mean loss 0.0004 too low.

Subtracting `m` before `exp` keeps every exponent `≤ 0`, so it cannot overflow. The
largest term is `exp(0) = 1`, so `log` never receives 0.

The op is fused (forward and backward in one custom node). Its gradient is the softmax
minus the one-hot target:

```text
∂loss/∂z_{n,j} = (softmax(z_n)_j − 1[j = y_n]) / N_valid       (0 for ignored rows)
```

Rows are independent, so both directions run in parallel with Rayon. Targets equal to
`ignore_index` (normally `<PAD>` = 258) add nothing to the loss or the gradient. If every
target is ignored, the loss is `0` and the gradient is `0`.

## 3. AdamW (decoupled weight decay)

| Hyperparameter | Value  |
| -------------- | ------ |
| `β₁`           | 0.9    |
| `β₂`           | 0.95   |
| `ε`            | 1e-8   |
| weight decay λ | 0.1 (2-D tensors only) |

For each parameter `θ` with gradient `g`, at step `t` (1-based) with learning rate `η_t`:

```text
θ ← θ − η_t · λ · θ                     (decoupled decay; only if θ.ndim == 2)
m ← β₁ m + (1 − β₁) g
v ← β₂ v + (1 − β₂) g²
m̂ = m / (1 − β₁ᵗ)
v̂ = v / (1 − β₂ᵗ)
θ ← θ − η_t · m̂ / (√v̂ + ε)
```

Decoupled decay (Loshchilov & Hutter) shrinks weights directly, instead of adding `λθ` to
the gradient, where Adam's per-coordinate scaling would distort it. Decay applies only to
2-D matrices: linear weights, embeddings and `lm_head`. RMSNorm gains (1-D) are excluded,
because shrinking them toward 0 would fight the normalisation.

`β₂ = 0.95` (instead of the default 0.999) makes `v` adapt faster, which is standard for
LLM pre-training stability.

State per parameter: `m` and `v` (`Vec<f32>` of the same length), plus one shared step
counter `t`.

## 4. Learning-rate schedule: linear warmup + cosine decay

```rust
CosineScheduler::new(max_lr = 3e-4, min_lr = 3e-5, warmup_steps = ⌈0.05·total⌉, total_steps)
```

```text
          ⎧ max_lr · (s + 1) / warmup                                       s < warmup
lr(s) =   ⎨ min_lr + ½ (max_lr − min_lr)(1 + cos(π · (s − warmup)/(total − warmup)))   warmup ≤ s < total
          ⎩ min_lr                                                           s ≥ total
```

```text
lr
3e-4 ┤     ╭──╮
     │    ╱    ╲_
     │   ╱       ╲__
     │  ╱           ╲___
3e-5 ┤ ╱                 ╲________
     └─┴──────────────────────────▶ step
      5%                        100%
```

Warmup keeps the large, poorly calibrated early updates from blowing up the second-moment
estimates. The cosine tail anneals into a flatter minimum.

## 5. Global L2 gradient-norm clipping

```rust
clip_grad_norm(params: &[Tensor], max_norm: f32 /*1.0*/) -> f32  // returns pre-clip norm
```

```text
‖g‖ = sqrt( Σ_params Σ_i g_i² )
if ‖g‖ > max_norm:  g ← g · max_norm / (‖g‖ + 1e-6)
```

Clipping uses one global norm, not a per-tensor one, so the direction of the full update
vector is preserved. The returned norm is logged and is a useful early sign of divergence.

## 6. Checkpointing: `.safetensors` + `config.json`

```rust
save_checkpoint(dir: &Path, model: &FerrumForCausalLM) -> Result<()>
load_checkpoint(dir: &Path) -> Result<FerrumForCausalLM>
save_training_state(dir: &Path, model: &FerrumForCausalLM, opt: &AdamW, step: usize) -> Result<()>
load_training_state(dir: &Path, model: &FerrumForCausalLM, opt: &mut AdamW) -> Result<usize>
```

* `config.json`: pretty-printed `ModelConfig`.
* `model.safetensors`: every `(name, tensor)` from `model.named_parameters()`, dtype `F32`,
  little-endian, with names as listed in `docs/01-architecture.md §4`.

The SafeTensors layout is an 8-byte little-endian header length, then a JSON header
`{name: {dtype, shape, data_offsets}}`, then raw tensor bytes. It is safe to memory-map,
and loading it never runs code.

`load_checkpoint` reads the config, builds a zero-initialised model with that config
(`FerrumForCausalLM::zeros`, which skips random sampling), and then copies each named
tensor in. It checks every shape. A missing tensor, an unexpected tensor, or a shape
mismatch is a hard error, never a silent partial load.

**Atomic writes.** Each file is written to `<name>.<pid>.tmp`, flushed with `fsync`, and
renamed over the old file, and then the directory is synced. A crash during a periodic
save therefore never leaves a truncated file.

**Resuming.** Atomic files alone are not enough: weights, moments and step must change
together, or a crash between two renames resumes from newer weights with older moments.
`save_training_state` therefore commits a whole set at once:

```text
<out-dir>/
  config.json, model.safetensors        latest weights, for chat (written last)
  train-state/
    LATEST                              "step-200-<pid>", replaced atomically
    step-200-<pid>/
      model.safetensors                 weights
      optimizer.safetensors             AdamW moments: <param>.exp_avg, <param>.exp_avg_sq
      trainer_state.json                { "step": 200, "optimizer_steps": <AdamW t> }
```

The three files go into a new step directory and are synced. Only then is `LATEST`
switched to name it, which is the commit point, and superseded step directories are
deleted. A crash before the switch leaves `LATEST` on the previous complete save. A crash
after it leaves the new one. Either way, `--resume` continues without losing the run; at
worst it repeats one `--save-every` interval. The pid in the directory name keeps a new run
in an old output directory from clashing with that directory's saves.

`load_training_state` follows `LATEST` and restores the weights as well as the moments. As
a second check, both SafeTensors files record their step in metadata (`ferrum.step`), and a
set whose steps disagree is rejected as inconsistent. A corrupt `LATEST` or an
out-of-range `optimizer_steps` is a clean error.

`pretrain --resume` loads all of it from `--out-dir` and continues at the saved step.
`--steps` is the total for the whole run, so the learning-rate schedule continues where it
stopped. The resumed run draws a fresh batch stream, seeded with `seed + step`.

### Gradient accumulation

`train_step_accumulated(model, opt, micro_batches, ...)` runs forward and backward on each
micro-batch in turn. Each loss is scaled by `1/N` before `backward()`, and parameter
gradients add up across backward passes. The summed gradient therefore equals that of one
batch `N` times larger, and only one micro-batch's graph is alive at a time. Then come one
clip, one AdamW update and one zero-grad. `pretrain --grad-accum N` uses it. The effective
batch is `--batch-size × N` sequences, and the peak memory is that of `--batch-size`.
`train_step` is the `N = 1` case.

## 7. Tests

* **Gradient accumulation:** two micro-batches of 2 give the same loss, gradient norm and
  updated weights as one batch of 4 (to `1e-5`).
* **Token files:** streamed in blocks of 1, 7 and 64 bytes and 1 MB, for two separators,
  the file holds exactly the tokens of `tokenize_documents` on the whole text. The mapped
  dataset splits and samples like an in-memory one. A wrong vocabulary, a text file and a
  truncated file are rejected.
* **Validation:** the split starts at a `<BOS>`, loses no tokens, and refuses a corpus too
  small for a window on each side. `evaluate` equals the training loss on the same windows
  and leaves every gradient empty.
* **SafeTensors round trip:** save a randomly initialised tiny model, load it, and check
  that every parameter is bit-identical and the logits for a fixed input are identical.
* **Overfitting:** a tiny model trained on one fixed 16-token sequence for a few hundred
  AdamW steps drives the loss from ≈ `ln V` to `< 0.05`. This exercises forward, backward,
  the optimizer and the schedule end to end.
* **Cross-entropy:** the analytic value matches a hand computation. `ignore_index` rows add
  nothing. The gradient matches finite differences.
* **AdamW:** the first step moves each parameter by `≈ η` (bias correction). Weight decay
  touches only 2-D tensors.
* **Scheduler:** warmup is linear, the peak is `max_lr`, decay ends at `min_lr`, and the
  curve never increases after the peak.
* **Clipping:** the post-clip global norm equals `max_norm`.
* **Resume:** 4 steps, save, reload into fresh objects, then 4 more steps gives weights and
  a loss bit-identical to 8 uninterrupted steps. Repeated saves leave no temporary files.
  After a crash partway through a save, loading returns the previous save's step, weights
  and moments, and the next save cleans up the partial directory.
* **Documents:** each document is wrapped `<BOS> … <EOS>`, and a custom separator keeps
  blank lines inside documents.
