//! The model's forward pass on the CPU with block-quantized weights.
//!
//! Built from a [`WeightSource`] one tensor at a time, like the GPU runner, so the f32 model
//! never exists on the host: the seven projections of every layer become [`QMatrix`]es in
//! `Q4_0` or `Q8_0`; the embedding table and the output head (one matrix when tied) stay in
//! `Q8_0`, being few and sensitive; norms, biases and RoPE tables stay f32.

use crate::KvCache;
use ferrum_model::{AttnShape, KvCacheStorage, ModelConfig, Rope, WeightSource, EMBED_TOKENS, LM_HEAD};
use ferrum_quant::{BlockQ8_0, QFormat, QMatrix, BLOCK_SIZE};
use ferrum_tensor::kernels::silu;

struct QLayer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// Q, K and V biases (Qwen2).
    bias: Option<[Vec<f32>; 3]>,
    wq: QMatrix,
    wk: QMatrix,
    wv: QMatrix,
    wo: QMatrix,
    w_gate: QMatrix,
    w_up: QMatrix,
    w_down: QMatrix,
}

/// Activations for up to `cap` tokens, reused across calls.
#[derive(Default)]
struct Scratch {
    cap: usize,
    x: Vec<f32>,
    xn: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    /// Quantized activations for the matmuls.
    xq: Vec<BlockQ8_0>,
}

impl Scratch {
    fn ensure(&mut self, cfg: &ModelConfig, n: usize) {
        if n <= self.cap {
            return;
        }
        let (d, qd, kvd, f) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
        for (buf, w) in [
            (&mut self.x, d),
            (&mut self.xn, d),
            (&mut self.q, qd),
            (&mut self.k, kvd),
            (&mut self.v, kvd),
            (&mut self.att, qd),
            (&mut self.gate, f),
            (&mut self.up, f),
        ] {
            buf.resize(n * w, 0.0);
        }
        self.cap = n;
    }
}

pub(crate) struct QuantCpuRunner {
    cfg: ModelConfig,
    pub(crate) format: QFormat,
    /// `[V, d]`: row `t` is token `t`'s embedding; also the output head when tied.
    embed: QMatrix,
    /// The untied output head, `[d, V]`.
    lm_head: Option<QMatrix>,
    layers: Vec<QLayer>,
    norm: Vec<f32>,
    rope: Rope,
    s: Scratch,
}

fn rms_norm_rows(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let d = w.len();
    for (row, o) in x.chunks(d).zip(out.chunks_mut(d)) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        o.iter_mut().zip(row).zip(w).for_each(|((o, &x), &w)| *o = x * r * w);
    }
}

impl QuantCpuRunner {
    /// Reads and quantizes every weight of `source`. Every matrix's input width (`d_model`,
    /// `H_q·d_head`, `ffn_dim`) must be a multiple of 32, the block size.
    pub(crate) fn new(source: &dyn WeightSource, format: QFormat) -> anyhow::Result<Self> {
        let cfg = source.config().clone();
        let (d, qd, kvd, f, vocab) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim, cfg.vocab_size);
        for (what, k) in [("d_model", d), ("H_q·d_head", qd), ("ffn_dim", f)] {
            anyhow::ensure!(
                k.is_multiple_of(BLOCK_SIZE),
                "{} weights need input widths divisible by {BLOCK_SIZE}; {what} is {k}",
                format.name()
            );
        }
        let mat = |name: &str, k: usize, n: usize, fmt: QFormat| -> anyhow::Result<QMatrix> {
            Ok(QMatrix::from_kn(&source.read(name)?, k, n, fmt))
        };
        let embed = QMatrix::from_rows(&source.read(EMBED_TOKENS)?, vocab, d, QFormat::Q8_0);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = |n: &str| format!("model.layers.{l}.{n}");
            let bias = if cfg.qkv_bias {
                let b = |n: &str| source.read(&p(&format!("self_attn.{n}.bias")));
                Some([b("q_proj")?, b("k_proj")?, b("v_proj")?])
            } else {
                None
            };
            layers.push(QLayer {
                attn_norm: source.read(&p("input_layernorm.weight"))?,
                ffn_norm: source.read(&p("post_attention_layernorm.weight"))?,
                bias,
                wq: mat(&p("self_attn.q_proj.weight"), d, qd, format)?,
                wk: mat(&p("self_attn.k_proj.weight"), d, kvd, format)?,
                wv: mat(&p("self_attn.v_proj.weight"), d, kvd, format)?,
                wo: mat(&p("self_attn.o_proj.weight"), qd, d, format)?,
                w_gate: mat(&p("mlp.gate_proj.weight"), d, f, format)?,
                w_up: mat(&p("mlp.up_proj.weight"), d, f, format)?,
                w_down: mat(&p("mlp.down_proj.weight"), f, d, format)?,
            });
        }
        let lm_head = if source.tied_embeddings()? { None } else { Some(mat(LM_HEAD, d, vocab, QFormat::Q8_0)?) };
        Ok(Self {
            norm: source.read("model.norm.weight")?,
            rope: Rope::for_config(&cfg),
            embed,
            lm_head,
            layers,
            format,
            cfg,
            s: Scratch::default(),
        })
    }

    /// Bytes of quantized weights (the f32 norms and biases are not counted).
    pub(crate) fn weight_bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().map(|m| m.bytes()).sum::<usize>()
            })
            .sum();
        layers + self.embed.bytes() + self.lm_head.as_ref().map_or(0, QMatrix::bytes)
    }

    /// Runs `tokens` at positions `start_pos..`, storing their keys and values in `cache`,
    /// and writes the logits of the last `logits.len() / V` positions. Allocates only when the batch outgrows the
    /// scratch buffers (a prompt longer than any before).
    pub(crate) fn forward(&mut self, tokens: &[u32], start_pos: usize, cache: &mut KvCache, logits: &mut [f32]) {
        let n = tokens.len();
        let cfg = &self.cfg;
        let (d, qd, kvd, f) = (cfg.d_model, cfg.q_dim(), cfg.kv_dim(), cfg.ffn_dim);
        self.s.ensure(cfg, n);
        let s = &mut self.s;
        let (x, xn) = (&mut s.x[..n * d], &mut s.xn[..n * d]);
        for (t, &id) in tokens.iter().enumerate() {
            self.embed.dequantize_row(id as usize, &mut x[t * d..][..d]);
        }
        let shape = AttnShape::of(cfg);
        for (l, layer) in self.layers.iter().enumerate() {
            let (q, k, v) = (&mut s.q[..n * qd], &mut s.k[..n * kvd], &mut s.v[..n * kvd]);
            rms_norm_rows(x, &layer.attn_norm, cfg.norm_eps, xn);
            layer.wq.matmul_with(xn, n, q, false, &mut s.xq);
            layer.wk.matmul_with(xn, n, k, false, &mut s.xq);
            layer.wv.matmul_with(xn, n, v, false, &mut s.xq);
            if let Some(biases) = &layer.bias {
                for (out, b) in [&mut *q, &mut *k, &mut *v].into_iter().zip(biases) {
                    for row in out.chunks_mut(b.len()) {
                        row.iter_mut().zip(b).for_each(|(o, &bi)| *o += bi);
                    }
                }
            }
            self.rope.apply_rows(q, n, cfg.n_q_heads, start_pos);
            self.rope.apply_rows(k, n, cfg.n_kv_heads, start_pos);
            cache.store(l, start_pos, k, v);
            let att = &mut s.att[..n * qd];
            cache.attend(l, q, start_pos, shape, att);
            layer.wo.matmul_with(att, n, x, true, &mut s.xq);

            let (gate, up) = (&mut s.gate[..n * f], &mut s.up[..n * f]);
            rms_norm_rows(x, &layer.ffn_norm, cfg.norm_eps, xn);
            layer.w_gate.matmul_with(xn, n, gate, false, &mut s.xq);
            layer.w_up.matmul_with(xn, n, up, false, &mut s.xq);
            gate.iter_mut().zip(up.iter()).for_each(|(g, &u)| *g = silu(*g) * u);
            layer.w_down.matmul_with(gate, n, x, true, &mut s.xq);
        }
        let rows = logits.len() / cfg.vocab_size;
        let xl = &mut xn[..rows * d];
        rms_norm_rows(&x[(n - rows) * d..], &self.norm, cfg.norm_eps, xl);
        match &self.lm_head {
            Some(head) => head.matmul_with(xl, rows, logits, false, &mut s.xq),
            // Tied: the embedding rows are the head's rows.
            None => self.embed.matmul_with(xl, rows, logits, false, &mut s.xq),
        }
    }
}
