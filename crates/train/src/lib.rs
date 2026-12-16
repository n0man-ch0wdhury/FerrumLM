//! # ferrum-train
//!
//! Pre-training pipeline for `FerrumForCausalLM`:
//! * [`TextDataset`]: tokenized text stream yielding shifted `(inputs, targets)` batches.
//! * [`cross_entropy_loss`]: fused, numerically stable next-token loss.
//! * [`AdamW`], [`clip_grad_norm`], [`CosineScheduler`]: optimisation.
//! * [`save_checkpoint`] / [`load_checkpoint`]: `model.safetensors` + `config.json`.
//! * [`save_training_state`] / [`load_training_state`]: weights, AdamW moments and the step
//!   count, committed as a set under `train-state/`, so an interrupted run can resume.
//!
//! See `docs/05-training-pipeline.md`.

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use ferrum_model::{FerrumForCausalLM, ModelConfig};

mod gpu;
pub mod hf;
use ferrum_tensor::{device, kernels, Tensor};
use ferrum_tokenizer::{ByteLevelBpeTokenizer, BOS_ID};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use safetensors::{tensor::TensorView, Dtype, SafeTensors};

// ---------------------------------------------------------------------------------------------
// Dataset
// ---------------------------------------------------------------------------------------------

/// A contiguous `u32` token stream sampled as random `T + 1` windows.
pub struct TextDataset {
    tokens: TokenStore,
    seq_len: usize,
    batch_size: usize,
    rng: StdRng,
}

/// Where a dataset's tokens live: in memory, or memory-mapped from a token file written by
/// [`tokenize_file`] (only the pages that batches touch are read, and the OS can evict them).
enum TokenStore {
    Owned(Vec<u32>),
    Mapped { map: memmap2::Mmap, len: usize },
}

impl TokenStore {
    fn as_slice(&self) -> &[u32] {
        match self {
            TokenStore::Owned(v) => v,
            TokenStore::Mapped { map, len } => {
                // The map is page-aligned and the header is 16 bytes, so this cast is aligned;
                // `from_token_file` checked both.
                &bytemuck::cast_slice::<u8, u32>(&map[TOKEN_FILE_HEADER_BYTES..])[..*len]
            }
        }
    }

    fn len(&self) -> usize {
        self.as_slice().len()
    }
}

/// Magic bytes that start a token file.
pub const TOKEN_FILE_MAGIC: &[u8; 8] = b"FERRTOK1";
/// Token file header: magic, vocabulary size (`u32` LE), reserved `u32`.
const TOKEN_FILE_HEADER_BYTES: usize = 16;

/// Whether `path` starts with [`TOKEN_FILE_MAGIC`], i.e. is a token file rather than text.
pub fn is_token_file(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 8];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut magic)).is_ok() && &magic == TOKEN_FILE_MAGIC
}

/// Tokenizes the text file `input` into the token file `output` (see [`TOKEN_FILE_MAGIC`]),
/// streaming it in blocks so memory stays bounded whatever the corpus size. Documents are
/// split on `separator` and wrapped exactly as [`tokenize_documents`] does. The output is
/// written to a temporary file and renamed into place. Returns the number of tokens.
pub fn tokenize_file(input: &Path, tokenizer: &ByteLevelBpeTokenizer, separator: &str, output: &Path) -> Result<u64> {
    tokenize_file_in_blocks(input, tokenizer, separator, output, 64 << 20)
}

fn tokenize_file_in_blocks(
    input: &Path,
    tokenizer: &ByteLevelBpeTokenizer,
    separator: &str,
    output: &Path,
    block_bytes: usize,
) -> Result<u64> {
    use std::io::{BufWriter, Read, Write};
    ensure!(!separator.is_empty(), "document separator must not be empty");
    ensure!(cfg!(target_endian = "little"), "token files are little-endian; big-endian hosts are not supported");
    let mut reader = std::fs::File::open(input).with_context(|| format!("opening corpus {}", input.display()))?;
    let mut tmp_name = output.file_name().context("output path has no file name")?.to_os_string();
    tmp_name.push(format!(".{}.tmp", std::process::id()));
    let tmp = output.with_file_name(tmp_name);
    let file = std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    let mut out = BufWriter::new(file);
    out.write_all(TOKEN_FILE_MAGIC)?;
    out.write_all(&(tokenizer.vocab_size() as u32).to_le_bytes())?;
    out.write_all(&0u32.to_le_bytes())?;

    let sep = separator.as_bytes();
    let mut pending: Vec<u8> = Vec::new();
    let mut block = vec![0u8; block_bytes.max(1)];
    let mut total = 0u64;
    let mut emit = |text: &[u8], out: &mut BufWriter<std::fs::File>| -> Result<()> {
        let text = std::str::from_utf8(text).with_context(|| format!("{} is not valid UTF-8", input.display()))?;
        let tokens = tokenize_documents(text, tokenizer, separator);
        out.write_all(bytemuck::cast_slice(&tokens))?;
        total += tokens.len() as u64;
        Ok(())
    };
    loop {
        let n = reader.read(&mut block).with_context(|| format!("reading {}", input.display()))?;
        if n == 0 {
            break;
        }
        pending.extend_from_slice(&block[..n]);
        // Everything before the last separator is complete documents.
        if let Some(cut) = pending.windows(sep.len()).rposition(|w| w == sep) {
            emit(&pending[..cut], &mut out)?;
            pending.drain(..cut + sep.len());
        }
    }
    emit(&pending, &mut out)?;
    let file = out.into_inner().map_err(|e| e.into_error()).context("flushing token file")?;
    file.sync_all()?;
    drop(file);
    std::fs::rename(&tmp, output).with_context(|| format!("renaming {} to {}", tmp.display(), output.display()))?;
    Ok(total)
}

impl TextDataset {
    /// Tokenizes a UTF-8 text file whose documents are separated by blank lines
    /// ([`DEFAULT_DOC_SEPARATOR`]). See [`tokenize_documents`].
    pub fn from_file(
        path: &Path,
        tokenizer: &ByteLevelBpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
        Self::from_file_with_separator(path, tokenizer, DEFAULT_DOC_SEPARATOR, seq_len, batch_size, seed)
    }

    /// Tokenizes a UTF-8 text file whose documents are separated by `separator`. Use a
    /// separator that never occurs inside a document (e.g. `<|endoftext|>`) to keep blank
    /// lines, and so paragraph breaks, inside documents.
    pub fn from_file_with_separator(
        path: &Path,
        tokenizer: &ByteLevelBpeTokenizer,
        separator: &str,
        seq_len: usize,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
        ensure!(!separator.is_empty(), "document separator must not be empty");
        let text = std::fs::read_to_string(path).with_context(|| format!("reading corpus {}", path.display()))?;
        Self::from_tokens(tokenize_documents(&text, tokenizer, separator), seq_len, batch_size, seed)
    }

    /// Memory-maps a token file written by [`tokenize_file`]. `vocab_size` must match the
    /// tokenizer the file was written with; every id is checked against it once.
    pub fn from_token_file(
        path: &Path,
        vocab_size: usize,
        seq_len: usize,
        batch_size: usize,
        seed: u64,
    ) -> Result<Self> {
        ensure!(cfg!(target_endian = "little"), "token files are little-endian; big-endian hosts are not supported");
        let file = std::fs::File::open(path).with_context(|| format!("opening token file {}", path.display()))?;
        // SAFETY: the file is opened read-only, and the map is only ever read. As with any
        // mmap, truncating the file while training reads it is not supported.
        let map = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        ensure!(
            map.len() >= TOKEN_FILE_HEADER_BYTES && &map[..8] == TOKEN_FILE_MAGIC,
            "{} is not a token file (run `ferrum-cli tokenize`)",
            path.display()
        );
        ensure!((map.len() - TOKEN_FILE_HEADER_BYTES).is_multiple_of(4), "{} is truncated", path.display());
        let file_vocab = u32::from_le_bytes(map[8..12].try_into().expect("4 bytes")) as usize;
        ensure!(
            file_vocab == vocab_size,
            "{} was tokenized with a {file_vocab}-token vocabulary, but the tokenizer has {vocab_size}",
            path.display()
        );
        ensure!((map.as_ptr() as usize).is_multiple_of(4), "token file mapping is not 4-byte aligned");
        let len = (map.len() - TOKEN_FILE_HEADER_BYTES) / 4;
        let store = TokenStore::Mapped { map, len };
        if let Some(bad) = store.as_slice().par_iter().find_any(|&&t| t as usize >= vocab_size) {
            bail!("{} holds token id {bad}, outside the {vocab_size}-token vocabulary", path.display());
        }
        Self::from_store(store, seq_len, batch_size, seed)
    }

    /// Wraps an existing token stream.
    pub fn from_tokens(tokens: Vec<u32>, seq_len: usize, batch_size: usize, seed: u64) -> Result<Self> {
        Self::from_store(TokenStore::Owned(tokens), seq_len, batch_size, seed)
    }

    fn from_store(tokens: TokenStore, seq_len: usize, batch_size: usize, seed: u64) -> Result<Self> {
        ensure!(seq_len > 0 && batch_size > 0, "seq_len and batch_size must be positive");
        ensure!(
            tokens.len() > seq_len,
            "corpus has {} tokens; need at least seq_len + 1 = {}",
            tokens.len(),
            seq_len + 1
        );
        Ok(Self { tokens, seq_len, batch_size, rng: StdRng::seed_from_u64(seed) })
    }

    /// Number of tokens in the stream.
    pub fn num_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// The underlying token stream.
    pub fn tokens(&self) -> &[u32] {
        self.tokens.as_slice()
    }

    /// Next batch: `(inputs, targets)`, each row-major `[batch_size, seq_len]`, where
    /// `targets` is `inputs` shifted left by one token.
    pub fn next_batch(&mut self) -> (Vec<u32>, Vec<u32>) {
        let (b, t) = (self.batch_size, self.seq_len);
        let tokens = self.tokens.as_slice();
        let max_start = tokens.len() - t - 1;
        let mut inputs = Vec::with_capacity(b * t);
        let mut targets = Vec::with_capacity(b * t);
        for _ in 0..b {
            let o = self.rng.random_range(0..=max_start);
            inputs.extend_from_slice(&tokens[o..o + t]);
            targets.extend_from_slice(&tokens[o + 1..o + t + 1]);
        }
        (inputs, targets)
    }

    /// Moves the last `fraction` of the token stream out of the dataset and returns it as a
    /// held-out validation stream. The cut is moved forward to the next `<BOS>`, so no
    /// document is shared between the two sets (unless the tail has no document start).
    pub fn split_validation(&mut self, fraction: f64) -> Result<Vec<u32>> {
        ensure!(fraction > 0.0 && fraction < 1.0, "validation fraction must be in (0, 1), got {fraction}");
        let len = self.tokens.len();
        let mut cut = len - ((len as f64 * fraction).ceil() as usize).min(len);
        if let Some(i) = self.tokens.as_slice()[cut..].iter().position(|&t| t == BOS_ID) {
            cut += i;
        }
        let need = self.seq_len + 1;
        ensure!(
            len - cut >= need && cut >= need,
            "corpus of {len} tokens is too small to hold out {:.1}% for validation with seq_len {} \
             (each side needs at least {need} tokens)",
            fraction * 100.0,
            self.seq_len
        );
        Ok(match &mut self.tokens {
            TokenStore::Owned(v) => v.split_off(cut),
            TokenStore::Mapped { map, len } => {
                let val = bytemuck::cast_slice::<u8, u32>(&map[TOKEN_FILE_HEADER_BYTES..])[cut..*len].to_vec();
                *len = cut;
                val
            }
        })
    }
}

/// Mean next-token loss of a model on held-out tokens.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalStats {
    /// Mean cross-entropy in nats per token.
    pub loss: f32,
    /// `exp(loss)`.
    pub perplexity: f32,
    /// Number of predicted tokens the mean is over.
    pub tokens: usize,
}

/// Evaluates `model` on `tokens` without building a graph: the stream is cut into
/// non-overlapping `seq_len` windows, each predicting its next `seq_len` tokens, run in
/// batches of `batch_size`. With `max_windows`, that many windows are taken, evenly spaced
/// over the stream, so a periodic evaluation stays cheap but representative.
///
/// On a GPU the whole pass runs there, with a copy of the weights in its memory. If they do not fit,
/// or the GPU fails, [`FerrumForCausalLM::forward`] computes the logits instead.
pub fn evaluate(
    model: &FerrumForCausalLM,
    tokens: &[u32],
    seq_len: usize,
    batch_size: usize,
    max_windows: Option<usize>,
) -> Result<EvalStats> {
    ensure!(seq_len > 0 && batch_size > 0, "seq_len and batch_size must be positive");
    let available = tokens.len().saturating_sub(1) / seq_len;
    ensure!(available > 0, "evaluation needs at least seq_len + 1 = {} tokens, got {}", seq_len + 1, tokens.len());
    let n = max_windows.map_or(available, |m| m.clamp(1, available));
    let starts: Vec<usize> = (0..n).map(|i| i * available / n * seq_len).collect();

    let (total, count) = match evaluate_on_gpu(model, tokens, &starts, seq_len, batch_size) {
        Some(sums) => sums,
        None => evaluate_by_op(model, tokens, &starts, seq_len, batch_size),
    };
    let loss = if count == 0 { 0.0 } else { (total / count as f64) as f32 };
    Ok(EvalStats { loss, perplexity: loss.exp(), tokens: count })
}

/// The summed loss of the windows at `starts` and their number of tokens, computed on the GPU, or
/// `None` if this thread does not use one or it cannot hold the model.
fn evaluate_on_gpu(
    model: &FerrumForCausalLM,
    tokens: &[u32],
    starts: &[usize],
    seq_len: usize,
    batch_size: usize,
) -> Option<(f64, usize)> {
    if device::current() != device::Device::Gpu {
        return None;
    }
    let run = |ctx: &ferrum_gpu::GpuContext| {
        let batch = batch_size.min(starts.len()).min(gpu::max_sequences(&model.config, seq_len));
        let mut gpu = gpu::GpuModel::new(ctx, model, batch, seq_len)?;
        let (mut total, mut inputs, mut targets) = (0.0f64, Vec::new(), Vec::new());
        for chunk in starts.chunks(batch) {
            fill_windows(tokens, chunk, seq_len, &mut inputs, &mut targets);
            total += gpu.losses(&inputs, &targets)?.iter().map(|&l| l as f64).sum::<f64>();
        }
        Ok((total, starts.len() * seq_len))
    };
    let ctx = device::gpu()?;
    let sums: Result<_, ferrum_gpu::GpuError> = run(ctx);
    sums.inspect_err(|e| {
        eprintln!("ferrum: {e}; evaluating with the weights in main memory instead");
        // The operations that follow need the memory of the failed copy.
        ctx.reclaim();
    })
    .ok()
}

/// [`evaluate_on_gpu`] through the tensor operations, on any device.
fn evaluate_by_op(
    model: &FerrumForCausalLM,
    tokens: &[u32],
    starts: &[usize],
    seq_len: usize,
    batch_size: usize,
) -> (f64, usize) {
    let _no_grad = ferrum_tensor::no_grad();
    let (mut total, mut count) = (0.0f64, 0usize);
    let (mut inputs, mut targets) = (Vec::new(), Vec::new());
    for chunk in starts.chunks(batch_size) {
        fill_windows(tokens, chunk, seq_len, &mut inputs, &mut targets);
        let logits = model.forward(&inputs, chunk.len(), seq_len);
        let valid = targets.iter().filter(|&&t| t != NO_IGNORED_TARGET).count();
        let loss = cross_entropy_loss(&logits, &targets, NO_IGNORED_TARGET).item();
        total += loss as f64 * valid as f64;
        count += valid;
    }
    (total, count)
}

/// Replaces `inputs` by the `seq_len`-token windows at `starts`, and `targets` by the tokens that
/// follow each of theirs.
fn fill_windows(tokens: &[u32], starts: &[usize], seq_len: usize, inputs: &mut Vec<u32>, targets: &mut Vec<u32>) {
    inputs.clear();
    targets.clear();
    for &o in starts {
        inputs.extend_from_slice(&tokens[o..o + seq_len]);
        targets.extend_from_slice(&tokens[o + 1..o + seq_len + 1]);
    }
}

/// The loss's ignore index for training and evaluation: no token has this id, so every
/// target counts. Batches are contiguous windows of real tokens and never padded, and an
/// imported vocabulary (see [`hf`]) uses the native `PAD_ID` (258) for an ordinary token.
const NO_IGNORED_TARGET: u32 = u32::MAX;

/// Default document separator: a blank line.
pub const DEFAULT_DOC_SEPARATOR: &str = "\n\n";

/// Splits `text` on `separator`, trims each document and encodes them in parallel, wrapping
/// each as `<BOS> … <EOS>`. Text inside a document, including blank lines when the
/// separator is something else, is kept as is.
///
/// The leading `<BOS>` matches inference, where every prompt is encoded with `<BOS>`
/// first; without it the model would start generation from a token it never trained on.
pub fn tokenize_documents(text: &str, tokenizer: &ByteLevelBpeTokenizer, separator: &str) -> Vec<u32> {
    let docs: Vec<&str> = text.split(separator).map(str::trim).filter(|d| !d.is_empty()).collect();
    let encoded: Vec<Vec<u32>> = docs.par_iter().map(|d| tokenizer.encode(d, true, true)).collect();
    let mut out = Vec::with_capacity(encoded.iter().map(Vec::len).sum());
    for e in encoded {
        out.extend(e);
    }
    debug_assert!(out.last().is_none_or(|&t| t == tokenizer.eos_id()));
    out
}

// ---------------------------------------------------------------------------------------------
// Cross-entropy
// ---------------------------------------------------------------------------------------------

/// Mean token-level cross-entropy of `logits` (`[B, T, V]` or `[N, V]`) against `targets`
/// (`N = B·T` ids). Rows whose target equals `ignore_index` add nothing.
///
/// Forward uses a max-shifted log-sum-exp. Backward is fused:
/// `∂loss/∂z = (softmax(z) − onehot(y)) / N_valid`.
pub fn cross_entropy_loss(logits: &Tensor, targets: &[u32], ignore_index: u32) -> Tensor {
    let shape = logits.shape();
    let vocab = *shape.last().expect("logits must have a vocabulary dimension");
    let rows = logits.numel() / vocab;
    assert_eq!(targets.len(), rows, "expected {rows} targets, got {}", targets.len());
    for &t in targets {
        assert!(t == ignore_index || (t as usize) < vocab, "target {t} out of range for vocabulary {vocab}");
    }
    let valid = targets.iter().filter(|&&t| t != ignore_index).count();

    let total: f64 = {
        let z = logits.data();
        z.par_chunks(vocab)
            .zip(targets.par_iter())
            .filter(|(_, &t)| t != ignore_index)
            .map(|(row, &t)| (kernels::log_sum_exp(row) - row[t as usize]) as f64)
            .sum()
    };
    let loss = if valid == 0 { 0.0 } else { (total / valid as f64) as f32 };

    let targets = targets.to_vec();
    Tensor::from_op(vec![loss], &[], vec![logits.clone()], "cross_entropy", move |g, inputs| {
        let z = inputs[0].data();
        let mut gz = vec![0.0; z.len()];
        if valid > 0 {
            let scale = g[0] / valid as f32;
            gz.par_chunks_mut(vocab).zip(z.par_chunks(vocab)).zip(targets.par_iter()).for_each(|((grow, zrow), &t)| {
                if t == ignore_index {
                    return;
                }
                grow.copy_from_slice(zrow);
                kernels::softmax_inplace(grow);
                grow[t as usize] -= 1.0;
                grow.iter_mut().for_each(|v| *v *= scale);
            });
        }
        vec![Some(gz)]
    })
}

// ---------------------------------------------------------------------------------------------
// Optimisation
// ---------------------------------------------------------------------------------------------

/// AdamW hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    /// First-moment decay `β₁`.
    pub beta1: f32,
    /// Second-moment decay `β₂`.
    pub beta2: f32,
    /// Denominator stabiliser `ε`.
    pub eps: f32,
    /// Decoupled weight decay `λ` (applied to 2-D tensors only).
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1 }
    }
}

/// Adam with decoupled weight decay (Loshchilov & Hutter).
pub struct AdamW {
    params: Vec<Tensor>,
    decay: Vec<bool>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    t: u64,
    cfg: AdamWConfig,
}

impl AdamW {
    /// Tracks `params`; weight decay is enabled exactly for the 2-D ones.
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let decay = params.iter().map(|p| p.ndim() == 2).collect();
        let m = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        let v = params.iter().map(|p| vec![0.0; p.numel()]).collect();
        Self { params, decay, m, v, t: 0, cfg }
    }

    /// Number of steps taken.
    pub fn step_count(&self) -> u64 {
        self.t
    }

    /// First and second moment buffers, one per tracked parameter (same order).
    pub fn moments(&self) -> (&[Vec<f32>], &[Vec<f32>]) {
        (&self.m, &self.v)
    }

    /// Restores the step count and moment buffers saved from an optimizer that tracked
    /// parameters of the same shapes, in the same order.
    pub fn restore(&mut self, t: u64, m: Vec<Vec<f32>>, v: Vec<Vec<f32>>) -> Result<()> {
        ensure!(
            m.len() == self.params.len() && v.len() == self.params.len(),
            "optimizer state has wrong parameter count"
        );
        for (i, p) in self.params.iter().enumerate() {
            ensure!(
                m[i].len() == p.numel() && v[i].len() == p.numel(),
                "optimizer state for parameter {i} has wrong size"
            );
        }
        (self.t, self.m, self.v) = (t, m, v);
        Ok(())
    }

    /// One update with learning rate `lr`. Parameters without a gradient are left untouched.
    pub fn step(&mut self, lr: f32) {
        self.t += 1;
        let AdamWConfig { beta1, beta2, eps, weight_decay } = self.cfg;
        let bc1 = 1.0 - beta1.powi(self.t as i32);
        let bc2 = 1.0 - beta2.powi(self.t as i32);
        for (i, p) in self.params.iter().enumerate() {
            let (m, v, decay) = (&mut self.m[i], &mut self.v[i], self.decay[i]);
            p.with_data_and_grad_mut(|theta, grad| {
                let Some(g) = grad else { return };
                let parts = theta
                    .par_chunks_mut(PARALLEL_CHUNK)
                    .zip(g.par_chunks(PARALLEL_CHUNK))
                    .zip(m.par_chunks_mut(PARALLEL_CHUNK))
                    .zip(v.par_chunks_mut(PARALLEL_CHUNK));
                parts.for_each(|(((theta, g), m), v)| {
                    for (((theta, &g), m), v) in theta.iter_mut().zip(g).zip(m).zip(v) {
                        if decay {
                            *theta -= lr * weight_decay * *theta;
                        }
                        *m = beta1 * *m + (1.0 - beta1) * g;
                        *v = beta2 * *v + (1.0 - beta2) * g * g;
                        let m_hat = *m / bc1;
                        let v_hat = *v / bc2;
                        *theta -= lr * m_hat / (v_hat.sqrt() + eps);
                    }
                });
            });
        }
    }

    /// Clears the gradients of every tracked parameter.
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }
}

/// Elements of a parameter that a Rayon worker takes at once.
const PARALLEL_CHUNK: usize = 1 << 14;

/// Scales all gradients so their global L2 norm is at most `max_norm`.
/// Returns the norm measured before clipping.
pub fn clip_grad_norm(params: &[Tensor], max_norm: f32) -> f32 {
    let square = |part: &[f32]| part.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>();
    // The parts are summed in their order, so that the result is the same each time.
    let parts = |g: &[f32]| g.par_chunks(PARALLEL_CHUNK).map(square).collect::<Vec<f64>>();
    let sq: f64 =
        params.iter().map(|p| p.with_data_and_grad_mut(|_, g| g.map_or(0.0, |g| parts(g).iter().sum::<f64>()))).sum();
    let norm = sq.sqrt() as f32;
    if norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            p.with_data_and_grad_mut(|_, g| {
                if let Some(g) = g {
                    g.par_chunks_mut(PARALLEL_CHUNK).for_each(|g| g.iter_mut().for_each(|x| *x *= scale));
                }
            });
        }
    }
    norm
}

/// Linear warmup followed by cosine decay from `max_lr` to `min_lr`.
#[derive(Debug, Clone, Copy)]
pub struct CosineScheduler {
    /// Peak learning rate.
    pub max_lr: f32,
    /// Final learning rate.
    pub min_lr: f32,
    /// Warmup length in steps.
    pub warmup_steps: usize,
    /// Total schedule length in steps.
    pub total_steps: usize,
}

impl CosineScheduler {
    /// Explicit schedule.
    pub fn new(max_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self { max_lr, min_lr, warmup_steps, total_steps }
    }

    /// The documented default: `3e-4 → 3e-5` with 5% warmup.
    pub fn with_defaults(total_steps: usize) -> Self {
        let warmup = ((total_steps as f32) * 0.05).ceil() as usize;
        Self::new(3e-4, 3e-5, warmup, total_steps)
    }

    /// Learning rate at 0-based step `s`.
    pub fn lr(&self, s: usize) -> f32 {
        if s < self.warmup_steps {
            return self.max_lr * (s + 1) as f32 / self.warmup_steps as f32;
        }
        if s >= self.total_steps {
            return self.min_lr;
        }
        let decay_len = (self.total_steps - self.warmup_steps).max(1) as f32;
        let progress = (s - self.warmup_steps) as f32 / decay_len;
        self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
    }
}

// ---------------------------------------------------------------------------------------------
// Training step
// ---------------------------------------------------------------------------------------------

/// Statistics of one optimisation step.
#[derive(Debug, Clone, Copy)]
pub struct StepStats {
    /// Mean cross-entropy before the update.
    pub loss: f32,
    /// Global gradient norm before clipping.
    pub grad_norm: f32,
}

/// Forward, loss, backward, clip, AdamW update, zero-grad — for one `[batch, seq]` batch.
#[allow(clippy::too_many_arguments)]
pub fn train_step(
    model: &FerrumForCausalLM,
    opt: &mut AdamW,
    inputs: &[u32],
    targets: &[u32],
    batch: usize,
    seq: usize,
    lr: f32,
    max_grad_norm: f32,
) -> StepStats {
    train_step_accumulated(model, opt, &[(inputs, targets)], batch, seq, lr, max_grad_norm)
}

/// One optimisation step over several micro-batches (gradient accumulation): each
/// micro-batch's loss is scaled by `1 / micro_batches.len()` and back-propagated, so the
/// gradients add up to those of one batch `micro_batches.len()` times larger, while only one
/// micro-batch's activations are alive at a time. Then clip, AdamW update and zero-grad.
/// The returned loss is the mean over the micro-batches.
#[allow(clippy::too_many_arguments)]
pub fn train_step_accumulated(
    model: &FerrumForCausalLM,
    opt: &mut AdamW,
    micro_batches: &[(&[u32], &[u32])],
    batch: usize,
    seq: usize,
    lr: f32,
    max_grad_norm: f32,
) -> StepStats {
    assert!(!micro_batches.is_empty(), "need at least one micro-batch");
    let scale = 1.0 / micro_batches.len() as f32;
    let mut total = 0.0f64;
    for &(inputs, targets) in micro_batches {
        let logits = model.forward(inputs, batch, seq);
        let loss = cross_entropy_loss(&logits, targets, NO_IGNORED_TARGET);
        total += loss.item() as f64;
        if micro_batches.len() == 1 {
            loss.backward();
        } else {
            loss.scale(scale).backward();
        }
    }
    let grad_norm = clip_grad_norm(&model.parameters(), max_grad_norm);
    opt.step(lr);
    opt.zero_grad();
    StepStats { loss: (total * scale as f64) as f32, grad_norm }
}

// ---------------------------------------------------------------------------------------------
// Checkpointing
// ---------------------------------------------------------------------------------------------

/// File name of the weights inside a checkpoint directory.
pub const WEIGHTS_FILE: &str = "model.safetensors";
/// File name of the configuration inside a checkpoint directory.
pub const CONFIG_FILE: &str = "config.json";

/// File name of the AdamW moments inside a checkpoint directory.
pub const OPTIMIZER_FILE: &str = "optimizer.safetensors";
/// File name of the training progress (step counts) inside a checkpoint directory.
pub const TRAINER_STATE_FILE: &str = "trainer_state.json";

/// Writes `bytes` to `path` atomically: a temporary file in the same directory is written,
/// flushed to disk and renamed over `path`, and the directory is synced so the rename
/// survives a power loss. A crash never leaves a truncated file.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let mut tmp_name = path.file_name().context("checkpoint path has no file name")?.to_os_string();
    tmp_name.push(format!(".{}.tmp", std::process::id())); // unique per writer process
    let tmp = path.with_file_name(tmp_name);
    let mut file = std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?;
    file.write_all(bytes).with_context(|| format!("writing {}", tmp.display()))?;
    file.sync_all().with_context(|| format!("syncing {}", tmp.display()))?;
    drop(file);
    std::fs::rename(&tmp, path).with_context(|| format!("renaming {} to {}", tmp.display(), path.display()))?;
    #[cfg(unix)]
    if let Some(dir) = path.parent() {
        let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
        std::fs::File::open(dir).and_then(|d| d.sync_all()).with_context(|| format!("syncing {}", dir.display()))?;
    }
    Ok(())
}

/// SafeTensors metadata key recording the training step a weights or optimizer file
/// belongs to, so [`load_training_state`] can detect files from different saves.
const STEP_METADATA_KEY: &str = "ferrum.step";

/// Serializes named `f32` tensors (little-endian) as a SafeTensors file image, recording
/// `step` in its metadata when given.
fn serialize_f32_with_step(tensors: &[(String, Vec<usize>, &[f32])], step: Option<usize>) -> Result<Vec<u8>> {
    let buffers: Vec<Vec<u8>> =
        tensors.iter().map(|(_, _, d)| d.iter().flat_map(|v| v.to_le_bytes()).collect()).collect();
    let views = tensors
        .iter()
        .zip(&buffers)
        .map(|((name, shape, _), bytes)| Ok((name.as_str(), TensorView::new(Dtype::F32, shape.clone(), bytes)?)))
        .collect::<Result<Vec<_>>>()?;
    let metadata = step.map(|s| std::collections::HashMap::from([(STEP_METADATA_KEY.to_string(), s.to_string())]));
    Ok(safetensors::serialize(views, metadata)?)
}

/// The training step recorded in a SafeTensors image's metadata, if any.
fn recorded_step(bytes: &[u8]) -> Result<Option<usize>> {
    let (_, meta) = SafeTensors::read_metadata(bytes).context("parsing safetensors header")?;
    match meta.metadata().as_ref().and_then(|m| m.get(STEP_METADATA_KEY)) {
        None => Ok(None),
        Some(v) => Ok(Some(v.parse().with_context(|| format!("bad {STEP_METADATA_KEY} metadata `{v}`"))?)),
    }
}

/// Reads exactly the tensors in `expected` (name, shape) from a SafeTensors image, rejecting
/// missing, extra, mis-shaped or non-F32 tensors.
fn deserialize_f32(bytes: &[u8], expected: &[(String, Vec<usize>)]) -> Result<Vec<Vec<f32>>> {
    let st = SafeTensors::deserialize(bytes).context("parsing safetensors")?;
    ensure!(st.names().len() == expected.len(), "file has {} tensors, expected {}", st.names().len(), expected.len());
    expected
        .iter()
        .map(|(name, shape)| {
            let view = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
            if view.dtype() != Dtype::F32 {
                bail!("tensor {name} has dtype {:?}, expected F32", view.dtype());
            }
            ensure!(view.shape() == shape.as_slice(), "tensor {name}: shape {:?} != {:?}", view.shape(), shape);
            Ok(view.data().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
        })
        .collect()
}

/// Writes `config.json` and `model.safetensors` (all named parameters, F32 LE) into `dir`.
/// Each file is replaced atomically, so an interrupted save leaves the previous file intact.
pub fn save_checkpoint(dir: &Path, model: &FerrumForCausalLM) -> Result<()> {
    save_checkpoint_at(dir, model, None)
}

/// [`save_checkpoint`] that records the training `step` in the weights' metadata.
fn save_checkpoint_at(dir: &Path, model: &FerrumForCausalLM, step: Option<usize>) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let config = serde_json::to_string_pretty(&model.config)?;
    write_atomic(&dir.join(CONFIG_FILE), config.as_bytes())?;

    let named = model.named_parameters();
    let guards: Vec<_> = named.iter().map(|(_, t)| t.data()).collect();
    let tensors: Vec<(String, Vec<usize>, &[f32])> =
        named.iter().zip(&guards).map(|((name, t), d)| (name.clone(), t.shape(), &d[..])).collect();
    write_atomic(&dir.join(WEIGHTS_FILE), &serialize_f32_with_step(&tensors, step)?)
}

/// Loads a checkpoint written by [`save_checkpoint`]. Every parameter must be present with
/// the exact shape and dtype; extra tensors are rejected.
pub fn load_checkpoint(dir: &Path) -> Result<FerrumForCausalLM> {
    let config_json = std::fs::read_to_string(dir.join(CONFIG_FILE))
        .with_context(|| format!("reading {}", dir.join(CONFIG_FILE).display()))?;
    let config: ModelConfig = serde_json::from_str(&config_json).context("parsing config.json")?;
    // The weights are overwritten below, so skip the random initialisation.
    let model = FerrumForCausalLM::zeros(config)?;

    let bytes = std::fs::read(dir.join(WEIGHTS_FILE))
        .with_context(|| format!("reading {}", dir.join(WEIGHTS_FILE).display()))?;
    let named = model.named_parameters();
    let expected: Vec<(String, Vec<usize>)> = named.iter().map(|(n, t)| (n.clone(), t.shape())).collect();
    let values = deserialize_f32(&bytes, &expected).context("loading model weights")?;
    for ((_, param), v) in named.iter().zip(values) {
        param.copy_from_slice(&v);
    }
    Ok(model)
}

/// Directory (inside a checkpoint directory) holding the resumable training state.
pub const TRAIN_STATE_DIR: &str = "train-state";
/// File inside [`TRAIN_STATE_DIR`] naming the newest complete save, e.g. `step-200`.
pub const LATEST_FILE: &str = "LATEST";

/// Saves everything needed to resume training into `dir`.
///
/// The resumable set (weights, AdamW moments and `trainer_state.json`) goes into a fresh
/// `train-state/step-<step>-<pid>/` directory. Only once all three files are on disk is
/// `train-state/LATEST` atomically switched to name it, and older step directories are
/// removed. A crash at any point therefore leaves `LATEST` naming a complete save: the
/// new one or the previous one. Afterwards the weights are also written to `dir` itself
/// (as [`save_checkpoint`]) for `chat` and [`load_checkpoint`].
pub fn save_training_state(dir: &Path, model: &FerrumForCausalLM, opt: &AdamW, step: usize) -> Result<()> {
    let state_root = dir.join(TRAIN_STATE_DIR);
    // The pid keeps the name unique even when a new run reuses an old output directory.
    let name = format!("step-{step}-{}", std::process::id());
    let step_dir = state_root.join(&name);
    if step_dir.exists() {
        // Left over from an interrupted save of the same step; LATEST never names it
        // (if it did, the step would be complete and training would not redo it).
        let latest = std::fs::read_to_string(state_root.join(LATEST_FILE)).unwrap_or_default();
        ensure!(latest.trim() != name, "refusing to overwrite the current training state {}", step_dir.display());
        std::fs::remove_dir_all(&step_dir).with_context(|| format!("removing {}", step_dir.display()))?;
    }
    std::fs::create_dir_all(&step_dir).with_context(|| format!("creating {}", step_dir.display()))?;

    save_checkpoint_at(&step_dir, model, Some(step))?;
    let named = model.named_parameters();
    let (m, v) = opt.moments();
    ensure!(m.len() == named.len(), "optimizer tracks {} tensors, model has {}", m.len(), named.len());
    let mut tensors = Vec::with_capacity(2 * named.len());
    for ((name, t), (mi, vi)) in named.iter().zip(m.iter().zip(v)) {
        tensors.push((format!("{name}.exp_avg"), t.shape(), mi.as_slice()));
        tensors.push((format!("{name}.exp_avg_sq"), t.shape(), vi.as_slice()));
    }
    write_atomic(&step_dir.join(OPTIMIZER_FILE), &serialize_f32_with_step(&tensors, Some(step))?)?;
    let state = serde_json::json!({ "step": step, "optimizer_steps": opt.step_count() });
    write_atomic(&step_dir.join(TRAINER_STATE_FILE), serde_json::to_string_pretty(&state)?.as_bytes())?;

    // Commit point: every file of the new set is synced, so switch LATEST to it.
    write_atomic(&state_root.join(LATEST_FILE), name.as_bytes())?;

    // Best-effort cleanup of superseded saves and interrupted ones.
    for entry in std::fs::read_dir(&state_root)?.flatten() {
        let file_name = entry.file_name();
        let other = file_name.to_string_lossy();
        if other != name && other.starts_with("step-") {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
    save_checkpoint_at(dir, model, Some(step))
}

/// Restores the training state saved by [`save_training_state`] into `model` (weights)
/// and `opt` (AdamW moments, which must track `model.parameters()`), and returns the
/// number of completed steps. `model` must have the checkpoint's configuration, e.g. from
/// [`load_checkpoint`] on the same `dir`; its weights are replaced by the saved set's.
pub fn load_training_state(dir: &Path, model: &FerrumForCausalLM, opt: &mut AdamW) -> Result<usize> {
    let state_root = dir.join(TRAIN_STATE_DIR);
    let latest_path = state_root.join(LATEST_FILE);
    let latest = std::fs::read_to_string(&latest_path).with_context(|| {
        format!("reading {} (no resumable training state in {})", latest_path.display(), dir.display())
    })?;
    let name = latest.trim();
    ensure!(
        name.strip_prefix("step-").is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit() || b == b'-')),
        "{}: `{name}` is not a step directory (corrupt file?)",
        latest_path.display()
    );
    let step_dir = state_root.join(name);

    let path = step_dir.join(TRAINER_STATE_FILE);
    let json = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let state: serde_json::Value = serde_json::from_str(&json).context("parsing trainer_state.json")?;
    let field = |k: &str| {
        state.get(k).and_then(serde_json::Value::as_u64).with_context(|| format!("trainer_state.json: missing `{k}`"))
    };
    let (step, opt_steps) = (field("step")? as usize, field("optimizer_steps")?);
    // AdamW's bias correction computes β^t with an i32 exponent; larger counts are corrupt.
    ensure!(
        opt_steps <= i32::MAX as u64,
        "trainer_state.json: optimizer_steps {opt_steps} is out of range (corrupt file?)"
    );

    let read = |file: &str| {
        let p = step_dir.join(file);
        std::fs::read(&p).with_context(|| format!("reading {}", p.display()))
    };
    let (weights, moments) = (read(WEIGHTS_FILE)?, read(OPTIMIZER_FILE)?);
    // Defence in depth: the three files must come from the same save.
    let (weights_step, opt_step) = (recorded_step(&weights)?, recorded_step(&moments)?);
    ensure!(
        weights_step == Some(step) && opt_step == Some(step),
        "training state in {} is inconsistent: trainer_state.json is at step {step}, {WEIGHTS_FILE} at {}, \
         {OPTIMIZER_FILE} at {}",
        step_dir.display(),
        weights_step.map_or("no recorded step".into(), |s| s.to_string()),
        opt_step.map_or("no recorded step".into(), |s| s.to_string()),
    );

    let named = model.named_parameters();
    let param_shapes: Vec<(String, Vec<usize>)> = named.iter().map(|(n, t)| (n.clone(), t.shape())).collect();
    let params = deserialize_f32(&weights, &param_shapes).context("loading model weights")?;
    let mut expected = Vec::with_capacity(2 * named.len());
    for (name, shape) in &param_shapes {
        expected.push((format!("{name}.exp_avg"), shape.clone()));
        expected.push((format!("{name}.exp_avg_sq"), shape.clone()));
    }
    let mut values = deserialize_f32(&moments, &expected).context("loading optimizer state")?.into_iter();
    let (mut m, mut v) = (Vec::with_capacity(named.len()), Vec::with_capacity(named.len()));
    while let (Some(mi), Some(vi)) = (values.next(), values.next()) {
        m.push(mi);
        v.push(vi);
    }
    opt.restore(opt_steps, m, v)?;
    for ((_, param), values) in named.iter().zip(params) {
        param.copy_from_slice(&values);
    }
    Ok(step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ferrum_tokenizer::EOS_ID;

    #[test]
    fn dataset_batches_are_shifted_windows() {
        let tokens: Vec<u32> = (0..100).collect();
        let mut ds = TextDataset::from_tokens(tokens, 8, 4, 0).unwrap();
        for _ in 0..20 {
            let (x, y) = ds.next_batch();
            assert_eq!((x.len(), y.len()), (32, 32));
            for r in 0..4 {
                let row = &x[r * 8..(r + 1) * 8];
                for i in 0..8 {
                    assert_eq!(y[r * 8 + i], row[i] + 1, "targets are inputs shifted by one");
                }
                assert!(row.windows(2).all(|w| w[1] == w[0] + 1), "windows are contiguous");
            }
        }
    }

    #[test]
    fn dataset_is_seeded_and_validates_length() {
        let tokens: Vec<u32> = (0..50).collect();
        let a = TextDataset::from_tokens(tokens.clone(), 5, 3, 9).unwrap().next_batch();
        let b = TextDataset::from_tokens(tokens, 5, 3, 9).unwrap().next_batch();
        assert_eq!(a, b);
        assert!(TextDataset::from_tokens(vec![1, 2, 3], 3, 1, 0).is_err());
        // Exactly seq_len + 1 tokens is enough for one window.
        let mut tight = TextDataset::from_tokens(vec![1, 2, 3, 4], 3, 2, 0).unwrap();
        assert_eq!(tight.next_batch(), (vec![1, 2, 3, 1, 2, 3], vec![2, 3, 4, 2, 3, 4]));
    }

    #[test]
    fn dataset_from_file_wraps_documents_in_bos_eos() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.txt");
        std::fs::write(&path, "first doc line\nstill first\n\nsecond doc\n\n\n").unwrap();
        let tok = ByteLevelBpeTokenizer::new();
        let ds = TextDataset::from_file(&path, &tok, 4, 1, 0).unwrap();
        let positions = |id: u32| -> Vec<usize> {
            ds.tokens().iter().enumerate().filter(|(_, &t)| t == id).map(|(i, _)| i).collect()
        };
        let (bos, eos) = (positions(BOS_ID), positions(EOS_ID));
        assert_eq!((bos.len(), eos.len()), (2, 2));
        // The stream starts with <BOS>, ends with <EOS>, and each <EOS> is followed by <BOS>.
        assert_eq!(bos[0], 0);
        assert_eq!(*eos.last().unwrap(), ds.num_tokens() - 1);
        assert_eq!(bos[1], eos[0] + 1);
        // Inference encodes prompts the same way, so a prompt matches a document's prefix.
        let prompt = tok.encode("second doc", true, false);
        assert_eq!(&ds.tokens()[bos[1]..bos[1] + prompt.len()], prompt.as_slice());
        assert_eq!(tok.decode(ds.tokens()), "first doc line\nstill firstsecond doc");
    }

    #[test]
    fn custom_separator_keeps_paragraph_breaks_inside_documents() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("corpus.txt");
        std::fs::write(&path, "para one\n\npara two\n<|endoftext|>\nnext doc\n").unwrap();
        let tok = ByteLevelBpeTokenizer::new();
        let ds = TextDataset::from_file_with_separator(&path, &tok, "<|endoftext|>", 4, 1, 0).unwrap();
        let mut want = tok.encode("para one\n\npara two", true, true);
        want.extend(tok.encode("next doc", true, true));
        assert_eq!(ds.tokens(), want.as_slice());
        assert!(TextDataset::from_file_with_separator(&path, &tok, "", 4, 1, 0).is_err());
    }

    #[test]
    fn cross_entropy_matches_hand_computation() {
        // Row 0: logits [0, ln 3] -> p(1) = 3/4. Row 1: uniform over 2 -> p = 1/2.
        let logits = Tensor::new(vec![0.0, 3f32.ln(), 1.0, 1.0], &[1, 2, 2]);
        let loss = cross_entropy_loss(&logits, &[1, 0], u32::MAX).item();
        let expect = (-(0.75f32).ln() - (0.5f32).ln()) / 2.0;
        assert!((loss - expect).abs() < 1e-6, "{loss} vs {expect}");
    }

    #[test]
    fn cross_entropy_is_stable_for_huge_logits() {
        let logits = Tensor::new(vec![1e4, 0.0, -1e4], &[1, 3]);
        let loss = cross_entropy_loss(&logits, &[0], u32::MAX).item();
        assert!(loss.is_finite() && loss.abs() < 1e-3);
        let loss = cross_entropy_loss(&logits, &[2], u32::MAX).item();
        assert!(loss.is_finite() && (loss - 2e4).abs() < 1.0);
    }

    #[test]
    fn ignore_index_rows_contribute_nothing() {
        let logits = Tensor::new(vec![0.3, -1.2, 2.0, 5.0, 1.0, 0.0], &[2, 3]).requires_grad(true);
        let a = cross_entropy_loss(&logits, &[2, 258], 258);
        let b = cross_entropy_loss(&Tensor::new(vec![0.3, -1.2, 2.0], &[1, 3]), &[2], 258);
        assert!((a.item() - b.item()).abs() < 1e-6);
        a.backward();
        let g = logits.grad().unwrap();
        assert_eq!(&g[3..], &[0.0, 0.0, 0.0]);
        // All rows ignored: zero loss, zero gradient.
        logits.zero_grad();
        let none = cross_entropy_loss(&logits, &[258, 258], 258);
        assert_eq!(none.item(), 0.0);
        none.backward();
        assert!(logits.grad().unwrap().iter().all(|&v| v == 0.0));
    }

    /// Parameters of several parallel chunks get what each of their elements would get alone.
    #[test]
    fn large_parameters_are_clipped_and_updated_like_small_ones() {
        let n = 2 * PARALLEL_CHUNK + 123;
        let values = |seed: usize| (0..n).map(|i| ((i * 37 + seed) % 101) as f32 / 50.0 - 1.0).collect::<Vec<f32>>();
        let run = |start: &[f32], grads: &[Vec<f32>], clip: Option<f32>| {
            let p = Tensor::new(start.to_vec(), &[1, start.len()]).requires_grad(true);
            let mut opt = AdamW::new(vec![p.clone()], AdamWConfig::default());
            let mut norms = Vec::new();
            for g in grads {
                p.mul(&Tensor::new(g.clone(), &[1, g.len()])).sum().backward();
                norms.extend(clip.map(|c| clip_grad_norm(std::slice::from_ref(&p), c)));
                opt.step(0.01);
                opt.zero_grad();
            }
            (p.to_vec(), norms)
        };
        let (start, grads) = (values(1), vec![values(5), values(9)]);
        let (got, _) = run(&start, &grads, None);
        for i in [0, 1, PARALLEL_CHUNK - 1, PARALLEL_CHUNK, 2 * PARALLEL_CHUNK, n - 1] {
            let alone = run(&start[i..=i], &grads.iter().map(|g| vec![g[i]]).collect::<Vec<_>>(), None).0;
            assert_eq!(got[i], alone[0], "element {i}");
        }
        // Clipped to a norm of 1, the gradient is the scaled one.
        let norm = |g: &[f32]| g.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32;
        let (clipped, norms) = run(&start, &grads, Some(1.0));
        let scaled: Vec<Vec<f32>> =
            grads.iter().map(|g| g.iter().map(|x| x * (1.0 / (norm(g) + 1e-6))).collect()).collect();
        for (got, g) in norms.iter().zip(&grads) {
            assert!((got - norm(g)).abs() < 1e-3, "{got} vs {}", norm(g));
        }
        let want = run(&start, &scaled, None).0;
        assert!(clipped.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-6));
    }

    #[test]
    fn adamw_first_step_moves_by_lr_and_decays_only_matrices() {
        let w = Tensor::new(vec![1.0, -1.0, 2.0, 0.5], &[2, 2]).requires_grad(true);
        let gain = Tensor::new(vec![1.0, 1.0], &[2]).requires_grad(true);
        let frozen = Tensor::new(vec![3.0], &[1]).requires_grad(true);
        w.mul(&Tensor::new(vec![1.0, -2.0, 0.5, 4.0], &[2, 2])).sum().backward();
        gain.mul(&Tensor::new(vec![0.1, -0.1], &[2])).sum().backward();
        let cfg = AdamWConfig { weight_decay: 0.0, ..Default::default() };
        let mut opt = AdamW::new(vec![w.clone(), gain.clone(), frozen.clone()], cfg);
        opt.step(0.01);
        // Bias correction makes the first step ≈ lr · sign(g).
        let expect = [1.0 - 0.01, -1.0 + 0.01, 2.0 - 0.01, 0.5 - 0.01];
        for (a, b) in w.to_vec().iter().zip(expect) {
            assert!((a - b).abs() < 1e-5);
        }
        assert_eq!(frozen.to_vec(), vec![3.0], "no grad, no update");
        assert_eq!(opt.step_count(), 1);

        // Pure weight decay: zero gradients, decay 0.5, lr 0.1 -> 2-D shrinks by 5%, 1-D untouched.
        let w2 = Tensor::new(vec![2.0; 4], &[2, 2]).requires_grad(true);
        let b2 = Tensor::new(vec![2.0; 2], &[2]).requires_grad(true);
        w2.mul(&Tensor::zeros(&[2, 2])).sum().backward();
        b2.mul(&Tensor::zeros(&[2])).sum().backward();
        let mut opt = AdamW::new(vec![w2.clone(), b2.clone()], AdamWConfig { weight_decay: 0.5, ..Default::default() });
        opt.step(0.1);
        assert!(w2.to_vec().iter().all(|&x| (x - 1.9).abs() < 1e-6));
        assert_eq!(b2.to_vec(), vec![2.0, 2.0]);
        opt.zero_grad();
        assert!(w2.grad().is_none());
    }

    #[test]
    fn clip_grad_norm_rescales_to_max_norm() {
        let a = Tensor::new(vec![0.0, 0.0], &[2]).requires_grad(true);
        let b = Tensor::new(vec![0.0], &[1]).requires_grad(true);
        a.mul(&Tensor::new(vec![3.0, 4.0], &[2])).sum().backward();
        b.mul(&Tensor::new(vec![12.0], &[1])).sum().backward();
        let params = [a.clone(), b.clone()];
        let norm = clip_grad_norm(&params, 1.0);
        assert!((norm - 13.0).abs() < 1e-5);
        let after: f32 = a.grad().unwrap().iter().chain(&b.grad().unwrap()).map(|x| x * x).sum::<f32>().sqrt();
        assert!((after - 1.0).abs() < 1e-4);
        // Below the threshold nothing changes.
        assert!((clip_grad_norm(&params, 5.0) - after).abs() < 1e-5);
        assert!((a.grad().unwrap()[0] - 3.0 / 13.0).abs() < 1e-4);
    }

    #[test]
    fn cosine_schedule_shape() {
        let s = CosineScheduler::with_defaults(100);
        assert_eq!(s.warmup_steps, 5);
        assert!((s.lr(0) - 3e-4 / 5.0).abs() < 1e-9);
        assert!((s.lr(4) - 3e-4).abs() < 1e-9);
        assert!((s.lr(5) - 3e-4).abs() < 1e-9);
        assert!((s.lr(100) - 3e-5).abs() < 1e-9);
        assert!((s.lr(1000) - 3e-5).abs() < 1e-9);
        for step in 5..100 {
            assert!(s.lr(step + 1) <= s.lr(step) + 1e-12, "non-increasing after warmup");
        }
        for step in 0..4 {
            assert!(s.lr(step + 1) > s.lr(step), "increasing during warmup");
        }
    }

    #[test]
    fn safetensors_round_trip_is_bit_exact() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 11).unwrap();
        let dir = tempfile::tempdir().unwrap();
        save_checkpoint(dir.path(), &model).unwrap();
        assert!(dir.path().join(WEIGHTS_FILE).exists() && dir.path().join(CONFIG_FILE).exists());
        let loaded = load_checkpoint(dir.path()).unwrap();
        assert_eq!(loaded.config, model.config);
        for ((n1, a), (n2, b)) in model.named_parameters().iter().zip(loaded.named_parameters()) {
            assert_eq!(n1, &n2);
            assert_eq!(a.to_vec(), b.to_vec(), "{n1} differs");
        }
        let ids = [4u32, 8, 15, 16, 23, 42];
        let _g = ferrum_tensor::no_grad();
        assert_eq!(model.forward(&ids, 1, 6).to_vec(), loaded.forward(&ids, 1, 6).to_vec());
    }

    #[test]
    fn checkpoint_saves_replace_files_atomically() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 3).unwrap();
        let dir = tempfile::tempdir().unwrap();
        save_checkpoint(dir.path(), &model).unwrap();
        save_checkpoint(dir.path(), &model).unwrap(); // overwrite in place
        let mut names: Vec<String> =
            std::fs::read_dir(dir.path()).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, vec![CONFIG_FILE, WEIGHTS_FILE], "no temporary files are left behind");
        load_checkpoint(dir.path()).unwrap();
    }

    #[test]
    fn resumed_training_matches_uninterrupted_training() {
        let cfg = ModelConfig::tiny_test();
        let seq: Vec<u32> = (0..17).map(|i| ((i * 13 + 2) % 300) as u32).collect();
        let (inputs, targets) = (&seq[..16], &seq[1..]);
        let sched = CosineScheduler::new(3e-3, 3e-4, 2, 8);
        let adam = AdamWConfig::default();
        let run = |model: &FerrumForCausalLM, opt: &mut AdamW, steps: std::ops::Range<usize>| {
            steps.map(|s| train_step(model, opt, inputs, targets, 1, 16, sched.lr(s), 1.0).loss).last().unwrap()
        };

        // Uninterrupted: 8 steps.
        let full = FerrumForCausalLM::new(cfg.clone(), 5).unwrap();
        let mut full_opt = AdamW::new(full.parameters(), adam);
        let full_loss = run(&full, &mut full_opt, 0..8);

        // Interrupted after 4 steps, saved, reloaded into fresh objects, then 4 more steps.
        let dir = tempfile::tempdir().unwrap();
        let first = FerrumForCausalLM::new(cfg, 5).unwrap();
        let mut first_opt = AdamW::new(first.parameters(), adam);
        run(&first, &mut first_opt, 0..4);
        save_training_state(dir.path(), &first, &first_opt, 4).unwrap();
        let resumed = load_checkpoint(dir.path()).unwrap();
        let mut resumed_opt = AdamW::new(resumed.parameters(), adam);
        let step = load_training_state(dir.path(), &resumed, &mut resumed_opt).unwrap();
        assert_eq!((step, resumed_opt.step_count()), (4, 4));
        let resumed_loss = run(&resumed, &mut resumed_opt, step..8);

        assert_eq!(resumed_loss, full_loss, "resumed run must be bit-identical");
        for ((name, a), (_, b)) in full.named_parameters().iter().zip(resumed.named_parameters()) {
            assert_eq!(a.to_vec(), b.to_vec(), "{name} differs after resume");
        }
    }

    #[test]
    fn interrupted_save_resumes_from_the_previous_complete_one() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg, 6).unwrap();
        let mut opt = AdamW::new(model.parameters(), AdamWConfig::default());
        let (inputs, targets) = ([1u32, 2, 3, 4], [2u32, 3, 4, 5]);
        train_step(&model, &mut opt, &inputs, &targets, 1, 4, 1e-3, 1.0);
        let dir = tempfile::tempdir().unwrap();
        save_training_state(dir.path(), &model, &opt, 1).unwrap();
        let saved_at_1: Vec<Vec<f32>> = model.parameters().iter().map(|p| p.to_vec()).collect();
        let fresh = |m: &FerrumForCausalLM| AdamW::new(m.parameters(), AdamWConfig::default());
        let state = dir.path().join(TRAIN_STATE_DIR);

        let step_dir = |step: usize| state.join(format!("step-{step}-{}", std::process::id()));
        // Crash during the step-2 save: its weights (and newer top-level weights) are on
        // disk, but LATEST was never switched.
        train_step(&model, &mut opt, &inputs, &targets, 1, 4, 1e-3, 1.0);
        std::fs::create_dir_all(step_dir(2)).unwrap();
        save_checkpoint_at(&step_dir(2), &model, Some(2)).unwrap();
        save_checkpoint(dir.path(), &model).unwrap();
        let resumed = load_checkpoint(dir.path()).unwrap();
        let mut resumed_opt = fresh(&resumed);
        assert_eq!(load_training_state(dir.path(), &resumed, &mut resumed_opt).unwrap(), 1);
        assert_eq!(resumed_opt.step_count(), 1);
        let got: Vec<Vec<f32>> = resumed.parameters().iter().map(|p| p.to_vec()).collect();
        assert_eq!(got, saved_at_1, "weights must come from the step-1 save, not the torn one");

        // Redoing step 2 replaces the partial directory and cleans up step 1.
        save_training_state(dir.path(), &model, &opt, 2).unwrap();
        assert_eq!(load_training_state(dir.path(), &model, &mut fresh(&model)).unwrap(), 2);
        let mut entries: Vec<String> =
            std::fs::read_dir(&state).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        entries.sort();
        assert_eq!(entries, vec![LATEST_FILE.to_string(), format!("step-2-{}", std::process::id())]);

        // Files from different saves inside one set are still rejected.
        save_checkpoint_at(&step_dir(2), &model, Some(3)).unwrap();
        let err = load_training_state(dir.path(), &model, &mut fresh(&model)).unwrap_err();
        assert!(format!("{err:#}").contains("inconsistent"), "{err:#}");
        save_training_state(dir.path(), &model, &opt, 3).unwrap();
        // A corrupt optimizer step count or LATEST pointer is rejected up front.
        std::fs::write(step_dir(3).join(TRAINER_STATE_FILE), r#"{"step": 3, "optimizer_steps": 18446744073709551615}"#)
            .unwrap();
        let err = load_training_state(dir.path(), &model, &mut fresh(&model)).unwrap_err();
        assert!(format!("{err:#}").contains("out of range"), "{err:#}");
        std::fs::write(state.join(LATEST_FILE), "../../etc").unwrap();
        assert!(load_training_state(dir.path(), &model, &mut fresh(&model)).is_err());
        // A plain checkpoint (no training state) is not resumable.
        let plain = tempfile::tempdir().unwrap();
        save_checkpoint(plain.path(), &model).unwrap();
        let err = load_training_state(plain.path(), &model, &mut fresh(&model)).unwrap_err();
        assert!(format!("{err:#}").contains("no resumable training state"), "{err:#}");
    }

    #[test]
    fn token_file_streams_the_same_tokens_and_maps_them() {
        let dir = tempfile::tempdir().unwrap();
        let corpus = "The quick brown fox.\n\nJumps over\nthe lazy dog. Ünïcödé ✓\n\n\n\nA third <|x|> doc.\n\n";
        let text = dir.path().join("c.txt");
        std::fs::write(&text, corpus.repeat(20)).unwrap();
        let tok = ByteLevelBpeTokenizer::train(&corpus.repeat(3), 300);
        for sep in [DEFAULT_DOC_SEPARATOR, "<|x|>"] {
            let expected = tokenize_documents(&corpus.repeat(20), &tok, sep);
            // Tiny blocks force documents, separators and UTF-8 sequences across block edges.
            for block in [1, 7, 64, 1 << 20] {
                let bin = dir.path().join(format!("c{block}.bin"));
                let n = tokenize_file_in_blocks(&text, &tok, sep, &bin, block).unwrap();
                assert_eq!(n as usize, expected.len());
                assert!(is_token_file(&bin) && !is_token_file(&text));
                let mut data = TextDataset::from_token_file(&bin, tok.vocab_size(), 8, 2, 0).unwrap();
                assert_eq!(data.tokens(), &expected[..], "separator {sep:?}, block {block}");
                let val = data.split_validation(0.2).unwrap();
                assert_eq!([data.tokens(), &val[..]].concat(), expected);
                let (inputs, targets) = data.next_batch();
                assert_eq!((inputs.len(), targets.len()), (16, 16));
            }
        }
        let bin = dir.path().join("c1.bin");
        let err = TextDataset::from_token_file(&bin, tok.vocab_size() + 1, 8, 2, 0).err().unwrap();
        assert!(format!("{err:#}").contains("vocabulary"), "{err:#}");
        assert!(TextDataset::from_token_file(&text, tok.vocab_size(), 8, 2, 0).is_err());
        let mut bytes = std::fs::read(&bin).unwrap();
        bytes.truncate(bytes.len() - 2);
        std::fs::write(&bin, &bytes).unwrap();
        assert!(TextDataset::from_token_file(&bin, tok.vocab_size(), 8, 2, 0).is_err(), "truncated file");
    }

    #[test]
    fn gradient_accumulation_matches_one_large_batch() {
        let cfg = ModelConfig::tiny_test();
        let seq: Vec<u32> = (0..64).map(|i| ((i * 11 + 5) % 250) as u32).collect();
        let (rows_in, rows_tg): (Vec<&[u32]>, Vec<&[u32]>) =
            (0..4).map(|r| (&seq[r * 15..r * 15 + 8], &seq[r * 15 + 1..r * 15 + 9])).unzip();

        let big = FerrumForCausalLM::new(cfg.clone(), 4).unwrap();
        let mut big_opt = AdamW::new(big.parameters(), AdamWConfig::default());
        let (inputs, targets) = (rows_in.concat(), rows_tg.concat());
        let big_stats = train_step(&big, &mut big_opt, &inputs, &targets, 4, 8, 1e-2, 1.0);

        let acc = FerrumForCausalLM::new(cfg, 4).unwrap();
        let mut acc_opt = AdamW::new(acc.parameters(), AdamWConfig::default());
        let (i01, t01, i23, t23) =
            (rows_in[..2].concat(), rows_tg[..2].concat(), rows_in[2..].concat(), rows_tg[2..].concat());
        let acc_stats = train_step_accumulated(&acc, &mut acc_opt, &[(&i01, &t01), (&i23, &t23)], 2, 8, 1e-2, 1.0);

        assert!((big_stats.loss - acc_stats.loss).abs() < 1e-5, "{big_stats:?} vs {acc_stats:?}");
        assert!((big_stats.grad_norm - acc_stats.grad_norm).abs() < 1e-4, "{big_stats:?} vs {acc_stats:?}");
        for ((name, a), (_, b)) in big.named_parameters().iter().zip(acc.named_parameters()) {
            let diff = a.to_vec().iter().zip(b.to_vec()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max);
            assert!(diff < 1e-5, "{name} differs by {diff}");
        }
    }

    #[test]
    fn validation_split_starts_at_a_document_and_shares_nothing() {
        let doc = |id: u32, len: usize| -> Vec<u32> {
            let mut d = vec![BOS_ID];
            d.extend((0..len).map(|i| 300 + id * 50 + i as u32));
            d.push(EOS_ID);
            d
        };
        let tokens: Vec<u32> = (0..10).flat_map(|i| doc(i, 18)).collect(); // 10 docs × 20 tokens
        let mut data = TextDataset::from_tokens(tokens.clone(), 8, 2, 0).unwrap();
        let val = data.split_validation(0.25).unwrap();
        // 25% of 200 = 50 tokens → cut at 150, which is mid-document 7; moved to doc 8's <BOS>.
        assert_eq!(val.len(), 40);
        assert_eq!(val[0], BOS_ID);
        assert_eq!(data.num_tokens() + val.len(), tokens.len());
        assert_eq!([data.tokens(), &val[..]].concat(), tokens);
        assert!(data.split_validation(0.0).is_err());
        let mut tiny = TextDataset::from_tokens(tokens[..12].to_vec(), 8, 1, 0).unwrap();
        assert!(tiny.split_validation(0.5).is_err(), "both halves must fit a window");
    }

    #[test]
    fn evaluate_matches_the_training_loss_and_builds_no_graph() {
        let model = FerrumForCausalLM::new(ModelConfig::tiny_test(), 9).unwrap();
        let tokens: Vec<u32> = (0..65).map(|i| ((i * 7 + 3) % 250) as u32).collect();
        // Four non-overlapping 16-token windows, so one batch of 4 is the same computation.
        let stats = evaluate(&model, &tokens, 16, 3, None).unwrap();
        assert_eq!(stats.tokens, 64);
        let (inputs, targets): (Vec<u32>, Vec<u32>) =
            ((0..4).flat_map(|w| tokens[w * 16..w * 16 + 16].to_vec()).collect(), tokens[1..65].to_vec());
        let reference = cross_entropy_loss(&model.forward(&inputs, 4, 16), &targets, ferrum_tokenizer::PAD_ID).item();
        assert!((stats.loss - reference).abs() < 1e-5, "{} vs {reference}", stats.loss);
        assert!((stats.perplexity - reference.exp()).abs() < 1e-3);
        assert!(model.parameters().iter().all(|p| p.grad().is_none()), "evaluation must not touch gradients");
        // Subsampling picks evenly spaced windows.
        assert_eq!(evaluate(&model, &tokens, 16, 3, Some(2)).unwrap().tokens, 32);
        assert!(evaluate(&model, &tokens[..16], 16, 3, None).is_err());
    }

    #[test]
    fn load_rejects_mismatched_checkpoints() {
        let dir = tempfile::tempdir().unwrap();
        save_checkpoint(dir.path(), &FerrumForCausalLM::new(ModelConfig::tiny_test(), 1).unwrap()).unwrap();
        // Config claims a different vocabulary than the stored weights.
        let mut cfg = ModelConfig::tiny_test();
        cfg.vocab_size = 300;
        std::fs::write(dir.path().join(CONFIG_FILE), serde_json::to_string(&cfg).unwrap()).unwrap();
        assert!(load_checkpoint(dir.path()).is_err());
        assert!(load_checkpoint(&dir.path().join("missing")).is_err());
    }

    #[test]
    fn tiny_model_overfits_a_single_sequence() {
        let cfg = ModelConfig::tiny_test();
        let model = FerrumForCausalLM::new(cfg.clone(), 42).unwrap();
        let seq: Vec<u32> = (0..17).map(|i| ((i * 31 + 7) % 300) as u32).collect();
        let (inputs, targets) = (&seq[..16], &seq[1..]);
        let mut opt = AdamW::new(model.parameters(), AdamWConfig { weight_decay: 0.0, ..Default::default() });
        let steps = 300;
        let sched = CosineScheduler::new(1e-2, 1e-3, 10, steps);
        let first = train_step(&model, &mut opt, inputs, targets, 1, 16, sched.lr(0), 1.0).loss;
        assert!((first - (cfg.vocab_size as f32).ln()).abs() < 0.5, "initial loss {first} should be ≈ ln V");
        let mut last = first;
        for s in 1..steps {
            last = train_step(&model, &mut opt, inputs, targets, 1, 16, sched.lr(s), 1.0).loss;
        }
        assert!(last < 0.05, "loss after {steps} steps: {last} (start {first})");
    }

    #[test]
    fn cross_entropy_gradient_matches_finite_differences() {
        let z = Tensor::new(ferrum_tensor::gradcheck::pseudo_random(4 * 5, 3), &[2, 2, 5]).requires_grad(true);
        let targets = [4, 0, 258, 2];
        ferrum_tensor::gradcheck::check_gradients(&[z], |t| cross_entropy_loss(&t[0], &targets, 258), 1e-3, 1e-2)
            .unwrap();
    }
}
