//! `ferrum-cli`: unified command-line interface for FerrumLM.
//!
//! * `train-tok`: train a byte-level BPE tokenizer on a text corpus.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use ferrum_tokenizer::ByteLevelBpeTokenizer;

#[derive(Parser)]
#[command(name = "ferrum-cli", version, about = "FerrumLM: a decoder-only LLM engine in Rust")]
struct Cli {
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
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::TrainTok { input, vocab_size, out } => train_tok(input, vocab_size, out),
    }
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
