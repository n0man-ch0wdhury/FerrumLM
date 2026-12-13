//! Loading Hugging Face Llama-family checkpoints (`config.json` + `*.safetensors`).
//!
//! FerrumLM's architecture is Llama's (RMSNorm, RoPE, GQA, SwiGLU), so a `LlamaForCausalLM`
//! checkpoint such as SmolLM2, TinyLlama or Llama 3.2 maps onto it exactly, and so does a
//! `Qwen2ForCausalLM` one (Qwen2, Qwen2.5), which adds biases to the Q, K and V
//! projections. Three conventions differ and are converted on load:
//!
//! * **Layout.** `nn.Linear` stores `[out, in]`; FerrumLM computes `x · W` with `W` as
//!   `[in, out]`. Every projection is transposed.
//! * **RoPE pairs.** Hugging Face's Llama rotates `(x_i, x_{i + d/2})` ("rotate half");
//!   FerrumLM rotates `(x_{2i}, x_{2i+1})`, with the same frequency `θ^{−2i/d}` for pair `i`.
//!   Reordering each head's rows of `q_proj` and `k_proj` from `[0, d/2, 1, d/2 + 1, …]`
//!   makes the two identical. Q and K get the same permutation (their biases too), so
//!   attention scores (dot products of Q and K) are unchanged; V and the output projection
//!   are not touched.
//! * **Tied embeddings.** With `tie_word_embeddings` (or no `lm_head.weight`), the output
//!   projection is the transposed embedding table.
//!
//! Weights may be bf16, f16 or f32 (converted to f32), in one file or sharded with a
//! `model.safetensors.index.json`. Llama 3's RoPE frequency scaling is supported.
//! Configurations FerrumLM cannot run exactly (biases, other RoPE scaling, a head size other than `hidden_size / num_attention_heads`, other activations)
//! are rejected instead of loaded approximately.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use ferrum_model::{FerrumForCausalLM, ModelConfig, RopeScaling, WeightSource, EMBED_TOKENS, LM_HEAD};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

/// Context length used when the caller does not choose one. Hugging Face models often
/// declare 8k or more, but the KV-cache is allocated for the full context, and the GPU
/// attention kernel supports at most 2048 tokens (`ferrum_gpu::MAX_ATTENTION_CONTEXT`).
pub const DEFAULT_MAX_SEQ_LEN: usize = 2048;

/// Whether `dir` looks like a Hugging Face model directory (a `config.json` naming a
/// `model_type`), as opposed to a FerrumLM checkpoint.
pub fn is_hf_model_dir(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok())
        .is_some_and(|v| v.get("model_type").is_some())
}

/// Reads a Hugging Face `config.json` into a [`ModelConfig`], with the context capped at
/// `max_seq_len` (the model's own `max_position_embeddings` if that is smaller).
pub fn hf_config(config: &Value, max_seq_len: usize) -> Result<(ModelConfig, bool)> {
    let model_type = config["model_type"].as_str().unwrap_or("");
    // Qwen2 is Llama with Q, K and V biases (always present, not configurable).
    let qkv_bias = match model_type {
        "llama" => false,
        "qwen2" => true,
        _ => bail!("model_type {model_type:?} is not supported (llama, qwen2)"),
    };
    ensure!(!config["use_sliding_window"].as_bool().unwrap_or(false), "sliding-window attention is not supported");
    let usize_of = |key: &str| -> Result<usize> {
        config[key].as_u64().map(|v| v as usize).with_context(|| format!("config.json: missing integer {key}"))
    };
    for key in ["attention_bias", "mlp_bias"] {
        ensure!(!config[key].as_bool().unwrap_or(false), "{key} is not supported");
    }
    let act = config["hidden_act"].as_str().unwrap_or("silu");
    ensure!(act == "silu", "hidden_act {act:?} is not supported (only silu)");
    let rope_scaling = rope_scaling(&config["rope_scaling"])?;

    let d_model = usize_of("hidden_size")?;
    let n_q_heads = usize_of("num_attention_heads")?;
    let n_kv_heads = config["num_key_value_heads"].as_u64().map_or(n_q_heads, |v| v as usize);
    if let Some(dh) = config["head_dim"].as_u64() {
        ensure!(
            dh as usize * n_q_heads == d_model,
            "head_dim {dh} differs from hidden_size / num_attention_heads ({d_model} / {n_q_heads})"
        );
    }
    let context = config["max_position_embeddings"].as_u64().map_or(max_seq_len, |v| v as usize);
    let cfg = ModelConfig {
        vocab_size: usize_of("vocab_size")?,
        d_model,
        n_layers: usize_of("num_hidden_layers")?,
        n_q_heads,
        n_kv_heads,
        ffn_dim: usize_of("intermediate_size")?,
        max_seq_len: context.min(max_seq_len),
        rope_theta: config["rope_theta"].as_f64().unwrap_or(10_000.0) as f32,
        norm_eps: config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        rope_scaling,
        qkv_bias,
    };
    cfg.validate()?;
    let tied = config["tie_word_embeddings"].as_bool().unwrap_or(false);
    Ok((cfg, tied))
}

/// Reads `rope_scaling`: absent (or null), or Llama 3's (`rope_type: "llama3"`).
fn rope_scaling(v: &Value) -> Result<Option<RopeScaling>> {
    if v.is_null() {
        return Ok(None);
    }
    let kind = v["rope_type"].as_str().or(v["type"].as_str()).unwrap_or("");
    ensure!(kind == "llama3", "rope_scaling type {kind:?} is not supported (only llama3)");
    let f = |key: &str| v[key].as_f64().map(|x| x as f32).with_context(|| format!("rope_scaling: missing {key}"));
    Ok(Some(RopeScaling {
        factor: f("factor")?,
        low_freq_factor: f("low_freq_factor")?,
        high_freq_factor: f("high_freq_factor")?,
        original_max_position_embeddings: v["original_max_position_embeddings"]
            .as_u64()
            .context("rope_scaling: missing original_max_position_embeddings")?
            as usize,
    }))
}

/// The safetensors files of a model directory: the shards named by
/// `model.safetensors.index.json`, or `model.safetensors`.
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let index = dir.join("model.safetensors.index.json");
    if index.exists() {
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&index)?).context("parsing safetensors index")?;
        let mut files: Vec<String> = v["weight_map"]
            .as_object()
            .context("safetensors index without weight_map")?
            .values()
            .filter_map(|f| f.as_str().map(str::to_string))
            .collect();
        files.sort();
        files.dedup();
        ensure!(files.iter().all(|f| !f.contains('/') && !f.contains('\\')), "shard names must be plain file names");
        return Ok(files.into_iter().map(|f| dir.join(f)).collect());
    }
    let single = dir.join("model.safetensors");
    ensure!(single.exists(), "no model.safetensors or model.safetensors.index.json in {}", dir.display());
    Ok(vec![single])
}

/// Converts the raw values of tensor `name` to f32, writing value `i` to `out[index(i)]`.
fn convert(
    name: &str,
    view: &safetensors::tensor::TensorView<'_>,
    out: &mut [f32],
    index: impl Fn(usize) -> usize,
) -> Result<()> {
    let bytes = view.data();
    match view.dtype() {
        Dtype::F32 => {
            bytes.as_chunks::<4>().0.iter().enumerate().for_each(|(i, c)| out[index(i)] = f32::from_le_bytes(*c))
        }
        Dtype::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .for_each(|(i, c)| out[index(i)] = half::bf16::from_le_bytes(*c).to_f32()),
        Dtype::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .enumerate()
            .for_each(|(i, c)| out[index(i)] = half::f16::from_le_bytes(*c).to_f32()),
        other => bail!("tensor {name}: dtype {other:?} is not supported (f32, bf16, f16)"),
    }
    Ok(())
}

/// Reorders the rows of a `[heads · d_head, in]` projection from rotate-half to adjacent
/// RoPE pairs: within each head, new row `2i` is old row `i`, new row `2i + 1` is old row
/// `i + d_head / 2`.
fn rope_rows_to_interleaved(data: &[f32], heads: usize, d_head: usize, cols: usize) -> Vec<f32> {
    let half = d_head / 2;
    let mut out = vec![0.0; data.len()];
    for h in 0..heads {
        for i in 0..half {
            for (new, old) in [(2 * i, i), (2 * i + 1, i + half)] {
                let (dst, src) = ((h * d_head + new) * cols, (h * d_head + old) * cols);
                out[dst..dst + cols].copy_from_slice(&data[src..src + cols]);
            }
        }
    }
    out
}

/// A Hugging Face model directory, opened for reading one tensor at a time: the files are
/// memory-mapped and each [`WeightSource::read`] converts only the tensor asked for. The
/// GPU backend loads from it without an f32 copy of the model on the host.
pub struct HfCheckpoint {
    cfg: ModelConfig,
    tied: bool,
    maps: Vec<memmap2::Mmap>,
    /// Checkpoint tensor name → index into `maps`.
    location: HashMap<String, usize>,
}

impl HfCheckpoint {
    /// Opens `dir` with the context capped at `max_seq_len`, and checks that the
    /// checkpoint holds exactly the tensors the architecture needs, with their shapes.
    pub fn open(dir: &Path, max_seq_len: usize) -> Result<Self> {
        let config_path = dir.join("config.json");
        let config: Value = serde_json::from_str(
            &std::fs::read_to_string(&config_path).with_context(|| format!("reading {}", config_path.display()))?,
        )
        .context("parsing config.json")?;
        let (cfg, tied_flag) = hf_config(&config, max_seq_len)?;
        let expected = expected_tensors(&cfg);

        let mut maps = Vec::new();
        let mut location = HashMap::new();
        let mut has_head = false;
        for path in weight_files(dir)? {
            let file = std::fs::File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            // SAFETY: the file is opened read-only and only read while mapped; like any memory
            // map, it must not be truncated by another process meanwhile.
            let map = unsafe { memmap2::Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
            let st = SafeTensors::deserialize(&map).with_context(|| format!("parsing {}", path.display()))?;
            for (name, view) in st.tensors() {
                // Precomputed RoPE frequencies in some older checkpoints; FerrumLM builds its own.
                if name.ends_with("rotary_emb.inv_freq") {
                    continue;
                }
                let shape = match expected.get(&name) {
                    Some(shape) => shape.clone(),
                    None if name == LM_HEAD => vec![cfg.vocab_size, cfg.d_model],
                    None => bail!("unexpected tensor {name}: this architecture is not supported"),
                };
                ensure!(view.shape() == shape, "tensor {name}: shape {:?}, expected {shape:?}", view.shape());
                has_head |= name == LM_HEAD;
                location.insert(name, maps.len());
            }
            maps.push(map);
        }
        if let Some(missing) = expected.keys().find(|n| !location.contains_key(*n)) {
            bail!("missing tensor {missing}");
        }
        // Tied: the output projection is the embedding table (a tied checkpoint may still
        // store a copy, which is then identical).
        Ok(Self { cfg, tied: tied_flag || !has_head, maps, location })
    }

    /// Converts checkpoint tensor `name` (as stored, `[out, in]`) into `out` via `index`.
    fn raw_into(&self, name: &str, out: &mut [f32], index: impl Fn(usize) -> usize) -> Result<()> {
        let map = &self.maps[*self.location.get(name).with_context(|| format!("missing tensor {name}"))?];
        let st = SafeTensors::deserialize(map)?;
        convert(name, &st.tensor(name)?, out, index)
    }

    /// Checkpoint tensor `name` as stored.
    fn raw(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0; len];
        self.raw_into(name, &mut out, |i| i)?;
        Ok(out)
    }

    /// The stored `[rows, cols]` tensor `name`, transposed to `[cols, rows]` while converting.
    fn raw_transposed(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let mut out = vec![0.0; rows * cols];
        self.raw_into(name, &mut out, |i| (i % cols) * rows + i / cols)?;
        Ok(out)
    }
}

/// Every tensor a checkpoint of `cfg` must hold, with its stored shape (`lm_head.weight`
/// is optional, as tied checkpoints may omit it).
fn expected_tensors(cfg: &ModelConfig) -> HashMap<String, Vec<usize>> {
    let (d, q, kv, f) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
    let mut out =
        HashMap::from([(EMBED_TOKENS.to_string(), vec![cfg.vocab_size, d]), ("model.norm.weight".into(), vec![d])]);
    for l in 0..cfg.n_layers {
        let p = |n: &str| format!("model.layers.{l}.{n}");
        out.extend([
            (p("input_layernorm.weight"), vec![d]),
            (p("self_attn.q_proj.weight"), vec![q, d]),
            (p("self_attn.k_proj.weight"), vec![kv, d]),
            (p("self_attn.v_proj.weight"), vec![kv, d]),
            (p("self_attn.o_proj.weight"), vec![d, q]),
            (p("post_attention_layernorm.weight"), vec![d]),
            (p("mlp.gate_proj.weight"), vec![f, d]),
            (p("mlp.up_proj.weight"), vec![f, d]),
            (p("mlp.down_proj.weight"), vec![d, f]),
        ]);
        if cfg.qkv_bias {
            out.extend([
                (p("self_attn.q_proj.bias"), vec![q]),
                (p("self_attn.k_proj.bias"), vec![kv]),
                (p("self_attn.v_proj.bias"), vec![kv]),
            ]);
        }
    }
    out
}

impl WeightSource for HfCheckpoint {
    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn read(&self, name: &str) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let (d, v, dh) = (c.d_model, c.vocab_size, c.d_head());
        if name == LM_HEAD {
            let stored = if self.tied { EMBED_TOKENS } else { LM_HEAD };
            return self.raw_transposed(stored, v, d);
        }
        let shape = expected_tensors(c).remove(name).with_context(|| format!("no parameter {name}"))?;
        let len = shape.iter().product();
        let heads = |n: &str| if n.contains("q_proj") { c.n_q_heads } else { c.n_kv_heads };
        // Q and K (weights and biases) rotate adjacent pairs in FerrumLM: reorder their rows.
        let rope = name.contains("q_proj") || name.contains("k_proj");
        Ok(match shape[..] {
            [rows, cols] if name != EMBED_TOKENS => {
                let stored = self.raw(name, len)?;
                let stored = if rope { rope_rows_to_interleaved(&stored, heads(name), dh, cols) } else { stored };
                ferrum_model::transpose(&stored, rows, cols)
            }
            [n] if rope => rope_rows_to_interleaved(&self.raw(name, n)?, heads(name), dh, 1),
            _ => self.raw(name, len)?,
        })
    }

    fn read_embedding_transposed(&self) -> Result<Vec<f32>> {
        self.raw_transposed(EMBED_TOKENS, self.cfg.vocab_size, self.cfg.d_model)
    }

    fn tied_embeddings(&self) -> Result<bool> {
        Ok(self.tied)
    }
}

/// Loads a Llama-family Hugging Face model directory as a [`FerrumForCausalLM`], with the
/// context capped at `max_seq_len`.
pub fn load_hf_model(dir: &Path, max_seq_len: usize) -> Result<FerrumForCausalLM> {
    let checkpoint = HfCheckpoint::open(dir, max_seq_len)?;
    let model = FerrumForCausalLM::zeros(checkpoint.config().clone())?;
    for (name, param) in model.named_parameters() {
        let data = checkpoint.read(&name)?;
        ensure!(data.len() == param.numel(), "parameter {name}: {} values for {} elements", data.len(), param.numel());
        param.copy_from_slice(&data);
    }
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::TensorView;

    /// Tensors as written: name → (shape, values).
    type Stored = HashMap<String, (Vec<usize>, Vec<f32>)>;

    /// Straightforward f64 forward pass of a Hugging Face Llama checkpoint, written in its
    /// conventions (`[out, in]` weights, rotate-half RoPE, tied embeddings) independently of
    /// FerrumLM's model. Returns logits `[T, V]`.
    fn reference_logits(cfg: &ModelConfig, w: &Stored, ids: &[u32]) -> Vec<f64> {
        let g = |n: &str| -> Vec<f64> { w[n].1.iter().map(|&x| x as f64).collect() };
        let (d, dh, hq, hkv, f, v) =
            (cfg.d_model, cfg.d_head(), cfg.n_q_heads, cfg.n_kv_heads, cfg.ffn_dim, cfg.vocab_size);
        let t_len = ids.len();
        let linear = |w: &[f64], x: &[f64], out: usize, inp: usize| -> Vec<f64> {
            (0..out).map(|o| (0..inp).map(|i| w[o * inp + i] * x[i]).sum()).collect()
        };
        let rms = |x: &[f64], g: &[f64]| -> Vec<f64> {
            let r = 1.0 / ((x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64) + cfg.norm_eps as f64).sqrt();
            x.iter().zip(g).map(|(a, b)| a * r * b).collect()
        };
        let rope = |x: &mut [f64], pos: usize| {
            let half = dh / 2;
            for h in 0..x.len() / dh {
                let head = &mut x[h * dh..(h + 1) * dh];
                let rotated: Vec<f64> = (0..dh)
                    .map(|j| {
                        let i = j % half;
                        let omega = (cfg.rope_theta as f64).powf(-2.0 * i as f64 / dh as f64);
                        let angle = pos as f64 * cfg.rope_scaling.map_or(omega, |s| s.apply(omega));
                        let rot = if j < half { -head[j + half] } else { head[j - half] };
                        head[j] * angle.cos() + rot * angle.sin()
                    })
                    .collect();
                head.copy_from_slice(&rotated);
            }
        };
        let embed = g("model.embed_tokens.weight");
        let mut xs: Vec<Vec<f64>> = ids.iter().map(|&t| embed[t as usize * d..(t as usize + 1) * d].to_vec()).collect();
        for l in 0..cfg.n_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            let (wq, wk, wv, wo) = (
                g(&p("self_attn.q_proj.weight")),
                g(&p("self_attn.k_proj.weight")),
                g(&p("self_attn.v_proj.weight")),
                g(&p("self_attn.o_proj.weight")),
            );
            let mut qs = Vec::new();
            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for (pos, x) in xs.iter().enumerate() {
                let xn = rms(x, &g(&p("input_layernorm.weight")));
                // Qwen2's biases, if the checkpoint has them.
                let biased = |mut y: Vec<f64>, n: &str| {
                    if w.contains_key(&p(n)) {
                        y.iter_mut().zip(g(&p(n))).for_each(|(a, b)| *a += b);
                    }
                    y
                };
                let mut q = biased(linear(&wq, &xn, hq * dh, d), "self_attn.q_proj.bias");
                let mut k = biased(linear(&wk, &xn, hkv * dh, d), "self_attn.k_proj.bias");
                rope(&mut q, pos);
                rope(&mut k, pos);
                qs.push(q);
                ks.push(k);
                vs.push(biased(linear(&wv, &xn, hkv * dh, d), "self_attn.v_proj.bias"));
            }
            for t in 0..t_len {
                let mut att = vec![0.0; hq * dh];
                for h in 0..hq {
                    let kh = h / (hq / hkv);
                    let scores: Vec<f64> = (0..=t)
                        .map(|s| {
                            (0..dh).map(|j| qs[t][h * dh + j] * ks[s][kh * dh + j]).sum::<f64>() / (dh as f64).sqrt()
                        })
                        .collect();
                    let m = scores.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for j in 0..dh {
                        att[h * dh + j] = (0..=t).map(|s| e[s] / z * vs[s][kh * dh + j]).sum();
                    }
                }
                let o = linear(&wo, &att, d, hq * dh);
                xs[t].iter_mut().zip(o).for_each(|(a, b)| *a += b);
                let xn = rms(&xs[t], &g(&p("post_attention_layernorm.weight")));
                let gate = linear(&g(&p("mlp.gate_proj.weight")), &xn, f, d);
                let up = linear(&g(&p("mlp.up_proj.weight")), &xn, f, d);
                let hdn: Vec<f64> = gate.iter().zip(&up).map(|(a, b)| a / (1.0 + (-a).exp()) * b).collect();
                let down = linear(&g(&p("mlp.down_proj.weight")), &hdn, d, f);
                xs[t].iter_mut().zip(down).for_each(|(a, b)| *a += b);
            }
        }
        let mut logits = Vec::new();
        for x in &xs {
            logits.extend(linear(&embed, &rms(x, &g("model.norm.weight")), v, d));
        }
        logits
    }

    /// Writes a random tiny Llama checkpoint (bf16, tied embeddings) in Hugging Face's
    /// format and returns its tensors as stored (rounded to bf16).
    fn write_tiny_hf_model(dir: &Path) -> (ModelConfig, Stored) {
        write_tiny_hf_model_with(dir, serde_json::json!({}))
    }

    /// [`write_tiny_hf_model`] with `extra` merged into `config.json`.
    fn write_tiny_hf_model_with(dir: &Path, extra: Value) -> (ModelConfig, Stored) {
        let mut config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 32,
            "intermediate_size": 48, "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_hidden_layers": 2, "vocab_size": 40, "max_position_embeddings": 64,
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "tie_word_embeddings": true,
            "hidden_act": "silu", "rope_scaling": null, "torch_dtype": "bfloat16",
        });
        for (k, v) in extra.as_object().unwrap() {
            config[k] = v.clone();
        }
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let (cfg, _) = hf_config(&config, 64).unwrap();
        let (d, q, kv, f) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
        let mut shapes: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![cfg.vocab_size, d])];
        for l in 0..cfg.n_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            shapes.extend([
                (p("input_layernorm.weight"), vec![d]),
                (p("self_attn.q_proj.weight"), vec![q, d]),
                (p("self_attn.k_proj.weight"), vec![kv, d]),
                (p("self_attn.v_proj.weight"), vec![kv, d]),
                (p("self_attn.o_proj.weight"), vec![d, q]),
                (p("post_attention_layernorm.weight"), vec![d]),
                (p("mlp.gate_proj.weight"), vec![f, d]),
                (p("mlp.up_proj.weight"), vec![f, d]),
                (p("mlp.down_proj.weight"), vec![d, f]),
            ]);
        }
        if cfg.qkv_bias {
            for l in 0..cfg.n_layers {
                let p = |n: &str| format!("model.layers.{l}.self_attn.{n}");
                shapes.extend([
                    (p("q_proj.bias"), vec![q]),
                    (p("k_proj.bias"), vec![kv]),
                    (p("v_proj.bias"), vec![kv]),
                ]);
            }
        }
        shapes.push(("model.norm.weight".into(), vec![d]));
        let mut init = ferrum_model::Initializer::new(5);
        let mut stored = HashMap::new();
        let mut bytes = Vec::new();
        for (name, shape) in &shapes {
            let n: usize = shape.iter().product();
            let vals: Vec<f32> = if name.ends_with(".bias") {
                (0..n).map(|_| 0.5 * init.standard_normal()).collect()
            } else if shape.len() == 1 {
                (0..n).map(|_| 1.0 + 0.2 * init.standard_normal()).collect()
            } else {
                (0..n).map(|_| 0.3 * init.standard_normal()).collect()
            };
            let rounded: Vec<half::bf16> = vals.iter().map(|&x| half::bf16::from_f32(x)).collect();
            stored.insert(name.clone(), (shape.clone(), rounded.iter().map(|x| x.to_f32()).collect()));
            bytes.push(rounded.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        }
        let views: Vec<(&str, TensorView<'_>)> = shapes
            .iter()
            .zip(&bytes)
            .map(|((n, s), b)| (n.as_str(), TensorView::new(Dtype::BF16, s.clone(), b).unwrap()))
            .collect();
        std::fs::write(dir.join("model.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();
        (cfg, stored)
    }

    #[test]
    fn loaded_llama_matches_an_independent_hf_convention_forward() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, stored) = write_tiny_hf_model(dir.path());
        assert!(is_hf_model_dir(dir.path()));
        let model = load_hf_model(dir.path(), 64).unwrap();
        assert_eq!(model.config, cfg);

        let ids: Vec<u32> = vec![3, 17, 5, 39, 0, 22, 8, 8, 31];
        let ours = model.forward(&ids, 1, ids.len()).to_vec();
        let reference = reference_logits(&cfg, &stored, &ids);
        let err = ours.iter().zip(&reference).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        let scale = reference.iter().map(|x| x.abs()).fold(0.0, f64::max);
        assert!(err < 1e-4 * scale.max(1.0), "max |error| {err} (logit scale {scale})");
    }

    #[test]
    fn llama3_rope_scaling_loads_and_matches_the_reference() {
        let dir = tempfile::tempdir().unwrap();
        // A small original context, so the scaling changes this head size's frequencies.
        let scaling = serde_json::json!({"rope_scaling": {"rope_type": "llama3", "factor": 8.0,
            "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 16}});
        let (cfg, stored) = write_tiny_hf_model_with(dir.path(), scaling);
        assert_eq!(cfg.rope_scaling.unwrap().factor, 8.0);
        let model = load_hf_model(dir.path(), 64).unwrap();
        let ids: Vec<u32> = (0..20).map(|i| (i * 7 + 2) % 40).collect();
        let ours = model.forward(&ids, 1, ids.len()).to_vec();
        let reference = reference_logits(&cfg, &stored, &ids);
        let err = ours.iter().zip(&reference).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-4 * reference.iter().map(|x| x.abs()).fold(1.0, f64::max), "max |error| {err}");
    }

    #[test]
    fn qwen2_biases_load_and_match_the_reference() {
        let dir = tempfile::tempdir().unwrap();
        let (cfg, stored) = write_tiny_hf_model_with(dir.path(), serde_json::json!({"model_type": "qwen2"}));
        assert!(cfg.qkv_bias);
        let model = load_hf_model(dir.path(), 64).unwrap();
        let ids: Vec<u32> = vec![3, 17, 5, 39, 0, 22, 8, 8, 31];
        let ours = model.forward(&ids, 1, ids.len()).to_vec();
        let reference = reference_logits(&cfg, &stored, &ids);
        let err = ours.iter().zip(&reference).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
        assert!(err < 1e-4 * reference.iter().map(|x| x.abs()).fold(1.0, f64::max), "max |error| {err}");
    }

    #[test]
    fn checkpoint_reads_match_the_loaded_model() {
        for model_type in ["llama", "qwen2"] {
            let dir = tempfile::tempdir().unwrap();
            write_tiny_hf_model_with(dir.path(), serde_json::json!({ "model_type": model_type }));
            let checkpoint = HfCheckpoint::open(dir.path(), 64).unwrap();
            let model = load_hf_model(dir.path(), 64).unwrap();
            assert!(checkpoint.tied_embeddings().unwrap() && model.tied_embeddings().unwrap());
            for (name, _) in model.named_parameters() {
                assert_eq!(checkpoint.read(&name).unwrap(), WeightSource::read(&model, &name).unwrap(), "{name}");
            }
            assert_eq!(checkpoint.read_embedding_transposed().unwrap(), model.read_embedding_transposed().unwrap());
        }
    }

    #[test]
    fn context_is_capped_and_unsupported_configs_are_rejected() {
        let base = serde_json::json!({
            "model_type": "llama", "hidden_size": 32, "intermediate_size": 48,
            "num_attention_heads": 4, "num_key_value_heads": 2, "num_hidden_layers": 1,
            "vocab_size": 40, "max_position_embeddings": 8192,
        });
        assert_eq!(hf_config(&base, 2048).unwrap().0.max_seq_len, 2048);
        assert_eq!(hf_config(&base, 100_000).unwrap().0.max_seq_len, 8192);
        for (key, value) in [
            ("model_type", serde_json::json!("mistral")),
            ("use_sliding_window", serde_json::json!(true)),
            ("attention_bias", serde_json::json!(true)),
            ("hidden_act", serde_json::json!("gelu")),
            ("rope_scaling", serde_json::json!({"type": "linear", "factor": 2.0})),
            ("head_dim", serde_json::json!(16)),
        ] {
            let mut c = base.clone();
            c[key] = value;
            assert!(hf_config(&c, 2048).is_err(), "{key} should be rejected");
        }
    }

    #[test]
    fn unknown_tensors_are_rejected() {
        let dir = tempfile::tempdir().unwrap();
        write_tiny_hf_model(dir.path());
        // Re-write the weights with an extra bias tensor, as a Qwen2 checkpoint has.
        let bytes = std::fs::read(dir.path().join("model.safetensors")).unwrap();
        let st = SafeTensors::deserialize(&bytes).unwrap();
        let mut views: Vec<(String, TensorView<'_>)> = st.tensors();
        let bias = vec![0u8; 32 * 4];
        views.push((
            "model.layers.0.self_attn.q_proj.bias".into(),
            TensorView::new(Dtype::F32, vec![32], &bias).unwrap(),
        ));
        std::fs::write(dir.path().join("model.safetensors"), safetensors::serialize(views, None).unwrap()).unwrap();
        let Err(err) = load_hf_model(dir.path(), 64) else { panic!("a checkpoint with biases must be rejected") };
        let err = err.to_string();
        assert!(err.contains("q_proj.bias"), "{err}");
    }
}
