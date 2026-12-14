//! `ferrum-cli`: unified command-line interface for FerrumLM.
//!
//! * `train-tok`: train a byte-level BPE tokenizer on a text corpus.
//! * `tokenize`: pre-tokenize a corpus into a memory-mappable token file.
//! * `pretrain`: pre-train a model from scratch and write a SafeTensors checkpoint.
//! * `eval`: report the loss and perplexity of a model on a text file.
//! * `chat`: stream a KV-cached completion from a model.
//! * `serve`: answer OpenAI-compatible HTTP requests with a model.
//! * `bench`: measure prefill latency, decode throughput and KV-cache footprint.
//!
//! `eval`, `chat` and `serve` take a FerrumLM checkpoint (with `--tokenizer`) or a Hugging Face
//! Llama-family model directory (`config.json`, `tokenizer.json`, `*.safetensors`).

use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use ferrum_infer::chat::{ChatTemplate, Message, Role};
use ferrum_infer::speculative::{SpeculativeDecoder, Speculator};
use ferrum_infer::{CpuWeights, GpuWeights, InferenceEngine, KvFormat, Sampler};
use ferrum_model::{FerrumForCausalLM, ModelConfig, WeightSource};
use ferrum_serve::{Engines, SamplingDefaults, ServeConfig, Server};
use ferrum_tensor::device::{self, DevicePreference};
use ferrum_tokenizer::ByteLevelBpeTokenizer;
use ferrum_train::{
    evaluate, load_checkpoint, load_training_state, save_training_state, train_step_accumulated, AdamW, AdamWConfig,
    CosineScheduler, TextDataset,
};
use rand::{RngExt, SeedableRng};

#[derive(Parser)]
#[command(name = "ferrum-cli", version, about = "FerrumLM: a decoder-only LLM engine in Rust")]
struct Cli {
    /// Compute device: auto (GPU if usable, else CPU), gpu (required) or cpu.
    /// Defaults to $FERRUM_DEVICE, or auto.
    #[arg(long, global = true)]
    device: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train a byte-level BPE tokenizer.
    TrainTok {
        /// UTF-8 text corpus.
        #[arg(long)]
        input: PathBuf,
        /// Target vocabulary size (>= 259).
        #[arg(long)]
        vocab_size: usize,
        /// Output tokenizer JSON.
        #[arg(long)]
        out: PathBuf,
    },
    /// Pre-tokenize a text corpus into a token file that pretrain and eval memory-map.
    Tokenize {
        /// UTF-8 text corpus.
        #[arg(long)]
        input: PathBuf,
        /// Tokenizer JSON produced by `train-tok`.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Output token file (e.g. corpus.bin).
        #[arg(long)]
        out: PathBuf,
        /// String that separates documents (see `pretrain --doc-separator`).
        #[arg(long, default_value = ferrum_train::DEFAULT_DOC_SEPARATOR)]
        doc_separator: String,
    },
    /// Pre-train a model from scratch.
    Pretrain(PretrainArgs),
    /// Report a checkpoint's loss and perplexity on a text file.
    Eval(EvalArgs),
    /// Generate a streamed completion from a checkpoint.
    Chat(ChatArgs),
    /// Serve a model over HTTP, with OpenAI-compatible /v1/chat/completions and
    /// /v1/completions.
    Serve(ServeArgs),
    /// Benchmark prefill and decode on a randomly initialised model.
    Bench(BenchArgs),
}

/// Number formats of the weights and the KV-cache.
#[derive(Args)]
struct PrecisionArgs {
    /// Format of the weights on the GPU: f32 (exact), f16 (half the memory and weight
    /// traffic), q8 (8-bit, about a quarter), q4 (4-bit, about an eighth; fastest, least
    /// accurate) or q4g16 (4-bit with twice the scales: a little larger, more accurate).
    /// Ignored on the CPU.
    #[arg(long, default_value = "f16", value_parser = ["f32", "f16", "q8", "q4", "q4g16"])]
    gpu_weights: String,
    /// Format of the weights on the CPU: f32 (exact), q8_0 (8-bit blocks of 32 sharing an
    /// f16 scale, about a quarter of the memory) or q4_0 (4-bit, about an eighth). The
    /// quantized formats multiply integers (AVX2 when available) and keep the embeddings and
    /// output head in q8_0. Ignored on the GPU.
    #[arg(long, default_value = "f32", value_parser = ["f32", "q8_0", "q4_0"])]
    cpu_weights: String,
    /// Format of the KV-cache: f32 (exact), f16 (half the memory; GPU only, the CPU keeps
    /// f32) or q8 (8-bit blocks of 32, about a quarter; paged on the CPU). q8 is close to
    /// lossless for Llama and SmolLM2 but not for Qwen2.5, whose keys have large outliers:
    /// use f16 there.
    #[arg(long, default_value = "f32", value_parser = ["f32", "f16", "q8"])]
    kv_cache: String,
}

impl PrecisionArgs {
    fn gpu(&self) -> GpuWeights {
        GpuWeights::ALL.into_iter().find(|f| f.name() == self.gpu_weights).expect("clap restricts --gpu-weights")
    }

    /// The quantized CPU format, or `None` for f32.
    fn cpu(&self) -> Option<CpuWeights> {
        match self.cpu_weights.as_str() {
            "q8_0" => Some(CpuWeights::Q8_0),
            "q4_0" => Some(CpuWeights::Q4_0),
            _ => None,
        }
    }

    fn kv(&self) -> KvFormat {
        KvFormat::ALL.into_iter().find(|f| f.name() == self.kv_cache).expect("clap restricts --kv-cache")
    }

    /// An engine for an in-memory model on `device`, in these formats.
    fn engine(
        &self,
        model: FerrumForCausalLM,
        tok: ByteLevelBpeTokenizer,
        sampler: Sampler,
        device: device::Device,
    ) -> Result<InferenceEngine> {
        let engine = match (device, self.cpu()) {
            (device::Device::Cpu, Some(q)) => InferenceEngine::on_cpu_from(&model, tok, sampler, q)?,
            _ => InferenceEngine::on_device_with(model, tok, sampler, device, self.gpu()),
        };
        engine.with_kv_format(self.kv())
    }
}

#[derive(Args)]
struct BenchArgs {
    /// Architecture preset: tiny, nano or small.
    #[arg(long, default_value = "nano")]
    preset: String,
    /// Prompt length in tokens.
    #[arg(long, default_value_t = 128)]
    prompt_len: usize,
    /// Tokens to generate.
    #[arg(long, default_value_t = 128)]
    gen_tokens: usize,
    /// Seed for weights and the synthetic prompt.
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[command(flatten)]
    precision: PrecisionArgs,
}

#[derive(Args)]
struct ChatArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    precision: PrecisionArgs,
    /// Prompt text.
    #[arg(long)]
    prompt: String,
    /// How the prompt is presented: chatml (SmolLM2-Instruct, Qwen) or llama3 (Llama 3)
    /// wrap it as a user turn of a conversation; none continues the raw text; auto picks
    /// the template whose special tokens the tokenizer has, else none.
    #[arg(long, default_value = "auto", value_parser = ["auto", "chatml", "llama3", "none"])]
    chat_template: String,
    /// System message for the chat template.
    #[arg(long)]
    system: Option<String>,
    /// Smaller model with the same vocabulary, for speculative decoding: it proposes tokens
    /// that --model checks several at a time. The output stays --model's.
    #[arg(long)]
    draft_model: Option<PathBuf>,
    /// Tokens the draft model proposes per round (1 to 16). Default: chosen while generating,
    /// down to none where plain decoding is faster. This depends on measured times, so with a
    /// temperature above 0 the same --seed can give another text each time; with a fixed number
    /// it does not.
    #[arg(long, requires = "draft_model", value_name = "N")]
    draft_tokens: Option<usize>,
    /// Maximum number of new tokens.
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    /// Sampling temperature (0 = greedy).
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    /// Top-k cutoff (0 = disabled).
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus cutoff (1.0 = disabled).
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Sampling seed.
    #[arg(long, default_value_t = 0)]
    seed: u64,
}

#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    precision: PrecisionArgs,
    /// Address to listen on. The default accepts connections from this machine only; with
    /// another one (0.0.0.0 for all interfaces), set an API key.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Port to listen on.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Require `Authorization: Bearer <key>` with the key in this environment variable.
    /// (The key itself is not an option, since other users can see a process's arguments.)
    #[arg(long, value_name = "VAR")]
    api_key_env: Option<String>,
    /// Name the model is served under (default: the model directory's name).
    #[arg(long)]
    model_name: Option<String>,
    /// Requests that run at once, sharing each decode step. Default: 4 on a GPU, and 1 on the
    /// CPU, where running several gains no speed.
    #[arg(long, value_name = "N")]
    parallel: Option<usize>,
    /// Size of the KV-cache that these requests share on a GPU, in tokens: at least the
    /// context. It also keeps finished conversations for their next turn. When it is full, the
    /// newest requests wait. Default: the whole context for each request, or as many contexts
    /// as fit in the GPU's memory.
    #[arg(long, value_name = "TOKENS")]
    kv_tokens: Option<usize>,
    /// Smaller model with the same vocabulary, for speculative decoding while only one request
    /// runs: it proposes tokens that --model checks several at a time. The output stays
    /// --model's. Requests with a seed and a temperature above 0 do not use it.
    #[arg(long)]
    draft_model: Option<PathBuf>,
    /// Tokens the draft model proposes per round (1 to 16). Default: chosen while generating,
    /// down to none where plain decoding is faster.
    #[arg(long, requires = "draft_model", value_name = "N")]
    draft_tokens: Option<usize>,
    /// Requests that may wait while others run; more are refused with status 503.
    #[arg(long, default_value_t = 16)]
    max_queue: usize,
    /// Chat template: auto (the one whose special tokens the tokenizer has), chatml, llama3,
    /// or none (which leaves only /v1/completions).
    #[arg(long, default_value = "auto", value_parser = ["auto", "chatml", "llama3", "none"])]
    chat_template: String,
    /// Sampling temperature for requests without one (0 = greedy).
    #[arg(long, default_value_t = 0.8)]
    temp: f32,
    /// Top-k cutoff for requests without one (0 = disabled).
    #[arg(long, default_value_t = 40)]
    top_k: usize,
    /// Nucleus cutoff for requests without one (1.0 = disabled).
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(d) = &cli.device {
        device::set_preference(d.parse::<DevicePreference>().map_err(anyhow::Error::msg)?);
    }
    if !matches!(cli.command, Command::TrainTok { .. } | Command::Tokenize { .. }) {
        if device::preference() == DevicePreference::Gpu && device::gpu().is_none() {
            bail!("--device gpu requested but {}", device::gpu_unavailable_reason().unwrap_or_default());
        }
        eprintln!("device: {}", device::describe());
    }
    match cli.command {
        Command::TrainTok { input, vocab_size, out } => train_tok(input, vocab_size, out),
        Command::Tokenize { input, tokenizer, out, doc_separator } => tokenize(input, tokenizer, out, doc_separator),
        Command::Pretrain(args) => pretrain(args),
        Command::Eval(args) => eval(args),
        Command::Chat(args) => chat(args),
        Command::Serve(args) => serve(args),
        Command::Bench(args) => bench(args),
    }
}

fn preset_config(name: &str) -> Result<ModelConfig> {
    match ModelConfig::preset(name) {
        Some(cfg) => Ok(cfg),
        None => bail!("unknown preset `{name}` (expected tiny, nano or small)"),
    }
}

fn tokenize(input: PathBuf, tokenizer: PathBuf, out: PathBuf, separator: String) -> Result<()> {
    let tok = ByteLevelBpeTokenizer::load(&tokenizer)?;
    let start = Instant::now();
    let n = ferrum_train::tokenize_file(&input, &tok, &separator.replace("\\n", "\n"), &out)?;
    println!("{n} tokens written to {} in {:.1}s", out.display(), start.elapsed().as_secs_f64());
    Ok(())
}

/// Loads `--data`: a token file from `tokenize` (memory-mapped) or UTF-8 text.
/// Which model a command runs: a FerrumLM checkpoint or a Hugging Face model directory.
#[derive(Args, Clone)]
struct ModelArgs {
    /// Model directory: a FerrumLM checkpoint (needs --tokenizer), or a Hugging Face
    /// Llama-family model (config.json, tokenizer.json and *.safetensors, e.g. SmolLM2).
    #[arg(long, alias = "checkpoint")]
    model: PathBuf,
    /// Tokenizer JSON the FerrumLM checkpoint was trained with. Hugging Face models use
    /// their own tokenizer.json.
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Context length for a Hugging Face model, capped at the model's own. The KV-cache is
    /// allocated for all of it up front.
    #[arg(long, default_value_t = ferrum_train::hf::DEFAULT_MAX_SEQ_LEN)]
    max_seq_len: usize,
}

impl ModelArgs {
    /// The tokenizer of a Hugging Face model directory, checked against its vocabulary.
    fn hf_tokenizer(&self, vocab_size: usize) -> Result<ByteLevelBpeTokenizer> {
        ensure!(
            self.tokenizer.is_none(),
            "--tokenizer is for FerrumLM checkpoints; this model uses its tokenizer.json"
        );
        let tok = ByteLevelBpeTokenizer::from_hf_dir(&self.model)?;
        // Embedding tables are often padded beyond the tokenizer's vocabulary.
        ensure!(
            tok.vocab_size() <= vocab_size,
            "tokenizer vocab {} exceeds the model's {vocab_size}",
            tok.vocab_size()
        );
        Ok(tok)
    }

    /// An inference engine on the current device. A Hugging Face model bound for the GPU, or
    /// for the CPU with quantized weights, is encoded straight from its files, one tensor at
    /// a time, so the host never holds it in f32 (a 1B-parameter model would need 4 GB). If
    /// the GPU cannot take it, the model goes to the CPU instead.
    fn engine(&self, sampler: impl Fn() -> Sampler, p: &PrecisionArgs) -> Result<InferenceEngine> {
        if ferrum_train::hf::is_hf_model_dir(&self.model) {
            let checkpoint = ferrum_train::hf::HfCheckpoint::open(&self.model, self.max_seq_len)?;
            let tok = || self.hf_tokenizer(checkpoint.config().vocab_size);
            if device::current() == device::Device::Gpu {
                match InferenceEngine::on_gpu_from(&checkpoint, tok()?, sampler(), p.gpu(), p.kv()) {
                    Ok(engine) => return Ok(engine),
                    // The GPU has been tried; do not try it again with the host model.
                    Err(e) => eprintln!(
                        "ferrum: {e:#}; running the model on the CPU instead (a smaller --gpu-weights or \
                         --kv-cache format, or a shorter --max-seq-len, may fit on the GPU)"
                    ),
                }
            }
            if let Some(q) = p.cpu() {
                return InferenceEngine::on_cpu_from(&checkpoint, tok()?, sampler(), q)?.with_kv_format(p.kv());
            }
            let (model, tok) = self.load()?;
            return p.engine(model, tok, sampler(), device::Device::Cpu);
        }
        let (model, tok) = self.load()?;
        p.engine(model, tok, sampler(), device::current())
    }

    fn load(&self) -> Result<(FerrumForCausalLM, ByteLevelBpeTokenizer)> {
        if ferrum_train::hf::is_hf_model_dir(&self.model) {
            let model = ferrum_train::hf::load_hf_model(&self.model, self.max_seq_len)?;
            let tok = self.hf_tokenizer(model.config.vocab_size)?;
            return Ok((model, tok));
        }
        let tokenizer = self.tokenizer.as_ref().context("--tokenizer is required for a FerrumLM checkpoint")?;
        let model = load_checkpoint(&self.model)?;
        let tok = ByteLevelBpeTokenizer::load(tokenizer)?;
        ensure!(
            tok.vocab_size() == model.config.vocab_size,
            "tokenizer vocab {} does not match checkpoint vocab {}",
            tok.vocab_size(),
            model.config.vocab_size
        );
        Ok((model, tok))
    }
}

fn load_dataset(
    path: &std::path::Path,
    tok: &ByteLevelBpeTokenizer,
    separator: &str,
    seq_len: usize,
    batch_size: usize,
    seed: u64,
) -> Result<TextDataset> {
    if ferrum_train::is_token_file(path) {
        TextDataset::from_token_file(path, tok.vocab_size(), seq_len, batch_size, seed)
    } else {
        let separator = separator.replace("\\n", "\n");
        TextDataset::from_file_with_separator(path, tok, &separator, seq_len, batch_size, seed)
    }
}

#[derive(Args)]
struct PretrainArgs {
    /// Training corpus: UTF-8 text, or a token file written by `tokenize`.
    #[arg(long)]
    data: PathBuf,
    /// Tokenizer JSON produced by `train-tok`.
    #[arg(long)]
    tokenizer: PathBuf,
    /// Architecture preset: tiny, nano or small.
    #[arg(long, default_value = "tiny")]
    preset: String,
    /// Number of optimisation steps.
    #[arg(long)]
    steps: usize,
    /// Sequences per micro-batch.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Tokens per sequence.
    #[arg(long, default_value_t = 128)]
    seq_len: usize,
    /// Micro-batches per optimisation step (gradient accumulation). The effective batch is
    /// --batch-size × --grad-accum sequences, with the memory of one micro-batch.
    #[arg(long, default_value_t = 1)]
    grad_accum: usize,
    /// Checkpoint directory.
    #[arg(long)]
    out_dir: PathBuf,
    /// Peak learning rate.
    #[arg(long, default_value_t = 3e-4)]
    lr: f32,
    /// Final learning rate.
    #[arg(long, default_value_t = 3e-5)]
    min_lr: f32,
    /// Global gradient-norm clip.
    #[arg(long, default_value_t = 1.0)]
    clip: f32,
    /// Log every N steps.
    #[arg(long, default_value_t = 10)]
    log_every: usize,
    /// Also checkpoint every N steps (0 = only at the end).
    #[arg(long, default_value_t = 0)]
    save_every: usize,
    /// Seed for initialisation and batch sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// String that separates documents in --data (default: a blank line). Use one that never
    /// appears inside a document, such as `<|endoftext|>`, to train on paragraph breaks.
    /// A literal `\n` in the value stands for a newline.
    #[arg(long, default_value = ferrum_train::DEFAULT_DOC_SEPARATOR)]
    doc_separator: String,
    /// Fraction of the corpus (its last documents) held out for validation; 0 disables.
    #[arg(long, default_value_t = 0.05)]
    val_fraction: f64,
    /// Report the validation loss every N steps (0 = only at the end).
    #[arg(long, default_value_t = 100)]
    eval_every: usize,
    /// Windows of --seq-len tokens per periodic evaluation, evenly spaced over the held-out
    /// set (the final evaluation uses all of them).
    #[arg(long, default_value_t = 64)]
    eval_windows: usize,
    /// Continue from the weights, optimizer state and step saved in --out-dir.
    /// --steps is the total for the whole run, including the steps already done.
    #[arg(long)]
    resume: bool,
}

fn pretrain(a: PretrainArgs) -> Result<()> {
    ensure!(a.steps > 0, "--steps must be positive");
    ensure!(a.grad_accum > 0, "--grad-accum must be positive");
    let tok = ByteLevelBpeTokenizer::load(&a.tokenizer)?;
    let mut cfg = preset_config(&a.preset)?;
    cfg.vocab_size = tok.vocab_size();
    ensure!(
        a.seq_len <= cfg.max_seq_len,
        "--seq-len {} exceeds the {} context of {}",
        a.seq_len,
        cfg.max_seq_len,
        a.preset
    );

    let (model, mut opt, start_step) = if a.resume {
        let model = load_checkpoint(&a.out_dir).with_context(|| format!("resuming from {}", a.out_dir.display()))?;
        ensure!(
            model.config == cfg,
            "checkpoint in {} does not match preset {} with this tokenizer",
            a.out_dir.display(),
            a.preset
        );
        let mut opt = AdamW::new(model.parameters(), AdamWConfig::default());
        let step = load_training_state(&a.out_dir, &model, &mut opt)?;
        ensure!(step < a.steps, "checkpoint already completed {step} of --steps {}", a.steps);
        eprintln!("resuming from step {step} of {}", a.steps);
        (model, opt, step)
    } else {
        let model = FerrumForCausalLM::new(cfg.clone(), a.seed)?;
        let opt = AdamW::new(model.parameters(), AdamWConfig::default());
        (model, opt, 0)
    };
    // A resumed run draws a fresh batch stream (seeded by the start step) rather than
    // replaying the batches the interrupted run would have seen.
    let data_seed = a.seed.wrapping_add(start_step as u64);
    let mut data = load_dataset(&a.data, &tok, &a.doc_separator, a.seq_len, a.batch_size, data_seed)?;
    let val = if a.val_fraction > 0.0 {
        Some(data.split_validation(a.val_fraction).context("holding out validation data (--val-fraction 0 disables)")?)
    } else {
        None
    };
    eprintln!(
        "preset {} | {:.2}M params | vocab {} | {} train + {} validation tokens | batch {}x{}{}",
        a.preset,
        model.num_parameters() as f64 / 1e6,
        cfg.vocab_size,
        data.num_tokens(),
        val.as_ref().map_or(0, Vec::len),
        a.batch_size,
        a.seq_len,
        if a.grad_accum > 1 { format!(" x {} accumulated", a.grad_accum) } else { String::new() }
    );
    let run_eval = |step: usize, windows: Option<usize>| -> Result<()> {
        if let Some(val) = &val {
            let s = evaluate(&model, val, a.seq_len, a.batch_size, windows)?;
            println!(
                "eval {step:>6}/{} | val loss {:.4} | val ppl {:.2} | {} tokens",
                a.steps, s.loss, s.perplexity, s.tokens
            );
        }
        Ok(())
    };

    let warmup = ((a.steps as f32) * 0.05).ceil() as usize;
    let sched = CosineScheduler::new(a.lr, a.min_lr, warmup, a.steps);
    let tokens_per_step = (a.batch_size * a.seq_len * a.grad_accum) as f64;
    let start = Instant::now();
    let mut window = Instant::now();
    let mut last_logged = start_step;
    for step in start_step..a.steps {
        let batches: Vec<(Vec<u32>, Vec<u32>)> = (0..a.grad_accum).map(|_| data.next_batch()).collect();
        let micro: Vec<(&[u32], &[u32])> = batches.iter().map(|(i, t)| (&i[..], &t[..])).collect();
        let lr = sched.lr(step);
        let stats = train_step_accumulated(&model, &mut opt, &micro, a.batch_size, a.seq_len, lr, a.clip);
        ensure!(stats.loss.is_finite(), "loss diverged at step {step}");
        let done = step + 1;
        if done % a.log_every.max(1) == 0 || done == a.steps || step == start_step {
            let tok_s = tokens_per_step * (done - last_logged) as f64 / window.elapsed().as_secs_f64();
            last_logged = done;
            println!(
                "step {done:>6}/{} | loss {:.4} | grad-norm {:.3} | lr {:.2e} | {:.0} tok/s",
                a.steps, stats.loss, stats.grad_norm, lr, tok_s
            );
            window = Instant::now();
        }
        if a.eval_every > 0 && done % a.eval_every == 0 && done != a.steps {
            run_eval(done, Some(a.eval_windows))?;
        }
        if a.save_every > 0 && done % a.save_every == 0 && done != a.steps {
            save_training_state(&a.out_dir, &model, &opt, done)?;
            eprintln!("checkpoint saved to {} at step {done}", a.out_dir.display());
        }
    }
    save_training_state(&a.out_dir, &model, &opt, a.steps)?;
    run_eval(a.steps, None)?;
    println!(
        "trained steps {}..{} in {:.1}s; checkpoint written to {}",
        start_step + 1,
        a.steps,
        start.elapsed().as_secs_f64(),
        a.out_dir.display()
    );
    Ok(())
}

#[derive(Args)]
struct EvalArgs {
    #[command(flatten)]
    model: ModelArgs,
    /// Text to evaluate on, or a token file (ideally data the model did not train on).
    #[arg(long)]
    data: PathBuf,
    /// Tokens per window.
    #[arg(long, default_value_t = 128)]
    seq_len: usize,
    /// Windows per forward pass.
    #[arg(long, default_value_t = 8)]
    batch_size: usize,
    /// Evaluate at most this many evenly spaced windows (default: all).
    #[arg(long)]
    max_windows: Option<usize>,
    /// String that separates documents in --data (see `pretrain --doc-separator`).
    #[arg(long, default_value = ferrum_train::DEFAULT_DOC_SEPARATOR)]
    doc_separator: String,
}

fn eval(a: EvalArgs) -> Result<()> {
    let (model, tok) = a.model.load()?;
    ensure!(
        a.seq_len <= model.config.max_seq_len,
        "--seq-len {} exceeds the model's {} context",
        a.seq_len,
        model.config.max_seq_len
    );
    ensure!(!a.doc_separator.is_empty(), "--doc-separator must not be empty");
    let data = load_dataset(&a.data, &tok, &a.doc_separator, a.seq_len, a.batch_size, 0)?;
    let start = Instant::now();
    let s = evaluate(&model, data.tokens(), a.seq_len, a.batch_size, a.max_windows)?;
    println!(
        "loss {:.4} | perplexity {:.2} | {} tokens in {:.1}s",
        s.loss,
        s.perplexity,
        s.tokens,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

/// How `chat` generates.
#[allow(clippy::large_enum_variant)] // there is one, on the stack
enum Decoder {
    Plain(InferenceEngine),
    Speculative(SpeculativeDecoder),
}

fn chat(a: ChatArgs) -> Result<()> {
    let sampler = || Sampler::new(a.temp, a.top_k, a.top_p, a.seed);
    let engine = a.model.engine(sampler, &a.precision)?;
    let tok = engine.tokenizer();
    let template = ChatTemplate::select(&a.chat_template, tok).map_err(anyhow::Error::msg)?;
    ensure!(a.system.is_none() || template.is_some(), "--system needs a chat template");
    let prompt = match template {
        Some(t) => {
            let mut messages: Vec<Message> = a.system.iter().map(|s| Message::new(Role::System, s.as_str())).collect();
            messages.push(Message::new(Role::User, a.prompt.as_str()));
            t.render(&messages)
        }
        None => a.prompt.clone(),
    };
    let is_chat = template.is_some();
    // Where the engine actually runs, with the weight format (or the CPU after a fallback).
    eprintln!("inference: {}", engine.device_description());
    let mut decoder = match &a.draft_model {
        None => Decoder::Plain(engine),
        Some(dir) => {
            let draft = ModelArgs { model: dir.clone(), ..a.model.clone() }.engine(sampler, &a.precision);
            let draft = draft.with_context(|| format!("loading the draft model {}", dir.display()))?;
            eprintln!("draft model: {}", draft.device_description());
            Decoder::Speculative(SpeculativeDecoder::new(engine, draft, sampler(), a.draft_tokens)?)
        }
    };
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    // A raw completion is shown after its prompt; a chat answer on its own.
    if !is_chat {
        write!(out, "{}", a.prompt)?;
        out.flush()?;
    }
    let mut io_error = None;
    let mut write_text = |text: &str| {
        if io_error.is_none() {
            if let Err(e) = out.write_all(text.as_bytes()).and_then(|_| out.flush()) {
                io_error = Some(e);
            }
        }
    };
    let stats = match &mut decoder {
        Decoder::Plain(e) => e.generate_stream(&prompt, a.max_tokens, &mut write_text),
        Decoder::Speculative(s) => s.generate_stream(&prompt, a.max_tokens, &mut write_text),
    };
    if let Some(e) = io_error {
        return Err(e).context("writing generated text");
    }
    writeln!(out)?;
    eprintln!(
        "[{} prompt tokens | prefill {:.1} ms | {} new tokens at {:.1} tok/s{}]",
        stats.prompt_tokens,
        stats.prefill_ms,
        stats.generated_tokens,
        stats.decode_tokens_per_sec(),
        if stats.stopped_on_eos { " | stopped on end-of-sequence" } else { "" }
    );
    if let Decoder::Speculative(s) = &decoder {
        let s = s.stats();
        eprintln!(
            "[speculation: {} of {} drafted tokens accepted ({:.0}%) in {} rounds, {} of them without the draft]",
            s.accepted,
            s.drafted,
            100.0 * s.acceptance(),
            s.rounds,
            s.plain_rounds
        );
    }
    Ok(())
}

fn serve(a: ServeArgs) -> Result<()> {
    let api_key = match &a.api_key_env {
        Some(var) => {
            let key = std::env::var(var).with_context(|| format!("--api-key-env: reading ${var}"))?;
            ensure!(!key.is_empty(), "--api-key-env: ${var} is empty");
            Some(key)
        }
        None => None,
    };
    let model_name = match &a.model_name {
        Some(name) => name.clone(),
        // Canonical, so that `--model .` has a name too.
        None => a.model.model.canonicalize()?.file_name().map_or("model".into(), |n| n.to_string_lossy().into()),
    };
    let config = ServeConfig {
        model_name: model_name.clone(),
        api_key,
        parallel: a.parallel,
        kv_tokens: a.kv_tokens,
        max_queue: a.max_queue,
        chat_template: a.chat_template.clone(),
        defaults: SamplingDefaults { temperature: a.temp, top_k: a.top_k, top_p: a.top_p },
    };
    let open = config.api_key.is_none();
    // An IPv6 address needs brackets before a port.
    let host = if a.host.contains(':') { format!("[{}]", a.host) } else { a.host.clone() };
    let server = Server::bind(&format!("{host}:{}", a.port), config)?;
    let addr = server.addr();
    if open && !addr.ip().is_loopback() {
        eprintln!("ferrum: warning: anyone who can reach {addr} can use the model; consider --api-key-env");
    }
    // Requests bring their own sampling settings, so the engine's sampler is not used.
    server.run(
        || {
            let target = a.model.engine(Sampler::greedy, &a.precision)?;
            let Some(dir) = &a.draft_model else { return Ok(Engines::from(target)) };
            let draft = ModelArgs { model: dir.clone(), ..a.model.clone() }.engine(Sampler::greedy, &a.precision);
            let draft = draft.with_context(|| format!("loading the draft model {}", dir.display()))?;
            if draft.device() != target.device() {
                eprintln!("ferrum: the draft model has no room on the GPU, so it would not help; going on without it");
                return Ok(Engines::from(target));
            }
            let draft = Some(Speculator::new(draft, &target, a.draft_tokens)?);
            Ok(Engines { target, draft })
        },
        |engine, draft| {
            eprintln!("inference: {}", engine.device_description());
            if let Some(draft) = draft {
                eprintln!("draft model, for single requests: {}", draft.device_description());
            }
            eprintln!(
                "serving {model_name} ({} context, up to {} requests at once, {} tokens of KV-cache) at http://{addr}/v1",
                engine.max_seq_len(),
                engine.sequences(),
                engine.kv_capacity()
            );
        },
    )
}

fn bench(a: BenchArgs) -> Result<()> {
    let cfg = preset_config(&a.preset)?;
    ensure!(a.prompt_len > 0, "--prompt-len must be positive");
    ensure!(
        a.prompt_len + a.gen_tokens <= cfg.max_seq_len,
        "prompt ({}) + generated ({}) tokens exceed the {} context of {}",
        a.prompt_len,
        a.gen_tokens,
        cfg.max_seq_len,
        a.preset
    );
    let model = FerrumForCausalLM::new(cfg.clone(), a.seed)?;
    let params = model.num_parameters();
    let mut rng = rand::rngs::StdRng::seed_from_u64(a.seed);
    let prompt: Vec<u32> = (0..a.prompt_len).map(|_| rng.random_range(0..cfg.vocab_size as u32)).collect();
    let mut engine = a.precision.engine(model, ByteLevelBpeTokenizer::new(), Sampler::greedy(), device::current())?;

    // Untimed warm-up: grows scratch to the prompt length and spins up worker threads.
    engine.prefill_into(&prompt);

    let t0 = Instant::now();
    engine.prefill_into(&prompt);
    let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t1 = Instant::now();
    for _ in 0..a.gen_tokens {
        let next = engine.sample_current();
        let pos = engine.pos();
        engine.decode_step_into(next, pos);
    }
    let decode_s = t1.elapsed().as_secs_f64();

    println!("preset            : {} ({:.2}M params, vocab {})", a.preset, params as f64 / 1e6, cfg.vocab_size);
    println!("device            : {}", engine.device_description());
    println!("cpu threads       : {}", available_threads());
    println!(
        "prefill           : {:.2} ms for {} tokens ({:.0} tok/s)",
        prefill_ms,
        a.prompt_len,
        a.prompt_len as f64 / (prefill_ms / 1e3)
    );
    if a.gen_tokens > 0 {
        println!(
            "decode            : {:.1} tok/s ({:.2} ms/token over {} tokens)",
            a.gen_tokens as f64 / decode_s,
            decode_s * 1e3 / a.gen_tokens as f64,
            a.gen_tokens
        );
    }
    println!(
        "kv-cache          : {:.2} MB allocated, {} (2 x {} layers x {} kv-heads x {} d_head x {} ctx)",
        engine.kv_cache_bytes() as f64 / 1e6,
        engine.kv_format().name(),
        cfg.n_layers,
        cfg.n_kv_heads,
        cfg.d_head(),
        cfg.max_seq_len
    );
    println!("kv-cache in use   : {:.2} MB ({} positions)", engine.kv_used_bytes() as f64 / 1e6, engine.pos());
    Ok(())
}

fn available_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

fn train_tok(input: PathBuf, vocab_size: usize, out: PathBuf) -> Result<()> {
    anyhow::ensure!(vocab_size >= 259, "vocab size must be at least 259 (256 bytes + 3 specials)");
    let corpus = std::fs::read_to_string(&input).with_context(|| format!("reading {}", input.display()))?;
    eprintln!("training tokenizer on {} ({:.2} MB) to vocab {vocab_size}", input.display(), corpus.len() as f64 / 1e6);
    let start = Instant::now();
    let tok = ByteLevelBpeTokenizer::train(&corpus, vocab_size);
    let elapsed = start.elapsed().as_secs_f64();
    if tok.vocab_size() < vocab_size {
        eprintln!("note: corpus ran out of pairs; vocabulary stopped at {}", tok.vocab_size());
    }
    tok.save(&out)?;
    let ids = tok.encode(&corpus, false, false);
    println!(
        "saved {} (vocab {}, {} merges) in {elapsed:.2}s; corpus = {} tokens ({:.2} bytes/token)",
        out.display(),
        tok.vocab_size(),
        tok.merges().len(),
        ids.len(),
        corpus.len() as f64 / ids.len().max(1) as f64
    );
    Ok(())
}
