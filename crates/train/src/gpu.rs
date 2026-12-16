//! The model on the GPU as training needs it: full passes over batches of sequences, with every
//! parameter in a buffer of its own and nothing copied back but the loss of each token.
//!
//! The inference engine's GPU runner differs on purpose: it packs the weights, in a choice of
//! formats, for a few new tokens at a time against a KV-cache.

use ferrum_gpu::{kv_token, GpuBuffer, GpuContext, GpuError, Kernels, KvMap, MatmulDims, KV_PAGE};
use ferrum_model::{FerrumForCausalLM, ModelConfig};
use ferrum_tensor::Tensor;

/// Most tokens in one pass. More do not make it faster, and its buffers grow with them.
const MAX_TOKENS: usize = 8192;

/// Most logits held at once: the output head runs in parts of this many, as all the logits of a
/// pass would often take more memory than the rest of the model.
const MAX_LOGITS: usize = 16 << 20;

/// Elements an elementwise kernel covers in one dispatch (65535 workgroups of 256).
const MAX_ELEMENTS: usize = 65535 * 256;

/// Most sequences of `seq` tokens that [`GpuModel`] takes in one pass (at least 1).
pub fn max_sequences(cfg: &ModelConfig, seq: usize) -> usize {
    let widest = cfg.ffn_dim.max(cfg.q_dim()).max(cfg.d_model);
    (MAX_TOKENS.min(MAX_ELEMENTS / widest) / seq).max(1)
}

struct Layer {
    attn_norm: GpuBuffer,
    wq: GpuBuffer,
    wk: GpuBuffer,
    wv: GpuBuffer,
    wo: GpuBuffer,
    qkv_bias: Option<[GpuBuffer; 3]>,
    ffn_norm: GpuBuffer,
    w_gate: GpuBuffer,
    w_up: GpuBuffer,
    w_down: GpuBuffer,
}

/// What a pass computes, for every token.
struct Activations {
    /// The residual stream, and its normalized copy.
    x: GpuBuffer,
    normed: GpuBuffer,
    q: GpuBuffer,
    k: GpuBuffer,
    v: GpuBuffer,
    attention: GpuBuffer,
    gate: GpuBuffer,
    up: GpuBuffer,
    /// Of `logit_rows` tokens.
    logits: GpuBuffer,
    losses: GpuBuffer,
}

/// A copy of a model's weights in GPU memory, and buffers for passes of up to `batch` sequences.
pub struct GpuModel<'a> {
    ctx: &'a GpuContext,
    cfg: ModelConfig,
    /// `[V, d]`, as in [`FerrumForCausalLM`].
    embed: GpuBuffer,
    layers: Vec<Layer>,
    norm: GpuBuffer,
    head: GpuBuffer,
    /// The cosines of the first `seq` positions, then their sines.
    rope: GpuBuffer,
    /// Where every token is: position `i % seq` of sequence `i / seq`.
    places: GpuBuffer,
    pages: GpuBuffer,
    ids: GpuBuffer,
    targets: GpuBuffer,
    act: Activations,
    batch: usize,
    seq: usize,
    logit_rows: usize,
}

impl<'a> GpuModel<'a> {
    /// Copies `model` to the GPU. Every pass will have sequences of `seq` tokens, at most `batch`
    /// of them (see [`max_sequences`]).
    pub fn new(ctx: &'a GpuContext, model: &FerrumForCausalLM, batch: usize, seq: usize) -> Result<Self, GpuError> {
        let logit_rows = (MAX_LOGITS / model.config.vocab_size).max(64) / 64 * 64;
        Self::with_logit_rows(ctx, model, batch, seq, logit_rows)
    }

    fn with_logit_rows(
        ctx: &'a GpuContext,
        model: &FerrumForCausalLM,
        batch: usize,
        seq: usize,
        logit_rows: usize,
    ) -> Result<Self, GpuError> {
        let cfg = model.config.clone();
        assert!(batch > 0 && seq > 0, "a pass needs tokens");
        assert!(seq <= cfg.max_seq_len, "sequence length {seq} exceeds context {}", cfg.max_seq_len);
        let up = |t: &Tensor, name: &str| ctx.upload_u32(bytemuck::cast_slice(&t.data()), name);
        let mut layers = Vec::with_capacity(model.layers.len());
        for l in &model.layers {
            let qkv_bias = match &l.attn.qkv_bias {
                Some([q, k, v]) => Some([up(q, "bq")?, up(k, "bk")?, up(v, "bv")?]),
                None => None,
            };
            layers.push(Layer {
                attn_norm: up(&l.attn_norm.weight, "attn_norm")?,
                wq: up(&l.attn.wq, "wq")?,
                wk: up(&l.attn.wk, "wk")?,
                wv: up(&l.attn.wv, "wv")?,
                wo: up(&l.attn.wo, "wo")?,
                qkv_bias,
                ffn_norm: up(&l.ffn_norm.weight, "ffn_norm")?,
                w_gate: up(&l.ffn.w_gate, "w_gate")?,
                w_up: up(&l.ffn.w_up, "w_up")?,
                w_down: up(&l.ffn.w_down, "w_down")?,
            });
        }
        let n = batch * seq;
        let logit_rows = logit_rows.min(n);
        let angles = seq * cfg.d_head() / 2;
        let (cos, sin) = model.rope.tables();
        let places: Vec<u32> = (0..n).flat_map(|i| kv_token(i % seq, i, 0)).collect();
        let pages: Vec<u32> = (0..seq.div_ceil(KV_PAGE) as u32).collect();
        let act = Activations {
            x: ctx.zeros(n * cfg.d_model, "x")?,
            normed: ctx.zeros(n * cfg.d_model, "normed")?,
            q: ctx.zeros(n * cfg.q_dim(), "q")?,
            k: ctx.zeros(n * cfg.kv_dim(), "k")?,
            v: ctx.zeros(n * cfg.kv_dim(), "v")?,
            attention: ctx.zeros(n * cfg.q_dim(), "attention")?,
            gate: ctx.zeros(n * cfg.ffn_dim, "gate")?,
            up: ctx.zeros(n * cfg.ffn_dim, "up")?,
            logits: ctx.zeros(logit_rows * cfg.vocab_size, "logits")?,
            losses: ctx.zeros(n, "losses")?,
        };
        Ok(Self {
            ctx,
            embed: up(&model.embed_tokens, "embed")?,
            layers,
            norm: up(&model.norm.weight, "norm")?,
            head: up(&model.lm_head, "lm_head")?,
            rope: ctx.upload(&[&cos[..angles], &sin[..angles]].concat(), "rope")?,
            places: ctx.upload_u32(&places, "places")?,
            pages: ctx.upload_u32(&pages, "pages")?,
            ids: ctx.zeros(n, "ids")?,
            targets: ctx.zeros(n, "targets")?,
            act,
            cfg,
            batch,
            seq,
            logit_rows,
        })
    }

    /// The cross-entropy of each token of `inputs`, whole sequences one after the other, against
    /// the one at the same place in `targets`. A target outside the vocabulary gives 0.
    pub fn losses(&mut self, inputs: &[u32], targets: &[u32]) -> Result<Vec<f32>, GpuError> {
        let n = inputs.len();
        assert_eq!(n, targets.len(), "every input needs a target");
        assert!(n.is_multiple_of(self.seq) && n <= self.batch * self.seq, "{n} tokens do not fit the pass");
        let vocab = self.cfg.vocab_size;
        if let Some(t) = inputs.iter().find(|&&t| t as usize >= vocab) {
            panic!("token {t} out of range for vocabulary {vocab}");
        }
        self.ctx.write_u32(&self.ids, 0, inputs);
        self.ctx.write_u32(&self.targets, 0, targets);
        let mut batch = self.ctx.batch();
        self.record(&mut batch, n)?;
        batch.submit();
        let mut losses = vec![0.0; n];
        self.ctx.read(&self.act.losses, 0, &mut losses)?;
        Ok(losses)
    }

    /// Records the forward pass and the losses of the first `n` tokens.
    fn record(&self, sink: &mut impl Kernels, n: usize) -> Result<(), GpuError> {
        let (c, a) = (&self.cfg, &self.act);
        let (d, qd, kvd, f, eps) = (c.d_model, c.q_dim(), c.kv_dim(), c.ffn_dim, c.norm_eps);
        let (hq, hkv, dh) = (c.n_q_heads, c.n_kv_heads, c.d_head());
        let map = KvMap { tokens: &self.places, pages: &self.pages };
        let sines = self.rope.len() / 2;
        let product = |k, m, add| MatmulDims::single(n, k, m, false, false, add);

        sink.gather_rows(&self.ids, &self.embed, &a.x, n, d)?;
        for l in &self.layers {
            sink.rms_norm((&a.x, 0), (&l.attn_norm, 0), (&a.normed, 0), n, d, eps)?;
            for (i, (w, out, width)) in
                [(&l.wq, &a.q, qd), (&l.wk, &a.k, kvd), (&l.wv, &a.v, kvd)].into_iter().enumerate()
            {
                sink.matmul(&product(d, width, false), (&a.normed, 0), (w, 0), (out, 0))?;
                if let Some(bias) = &l.qkv_bias {
                    sink.add_bias((out, 0), (&bias[i], 0), n, width)?;
                }
            }
            sink.rope(&a.q, &self.rope, 0, sines, n, hq, dh, map)?;
            sink.rope(&a.k, &self.rope, 0, sines, n, hkv, dh, map)?;
            sink.attention_sequences(&a.q, &a.k, &a.v, &a.attention, n / self.seq, self.seq, hq, hkv, dh, map)?;
            sink.matmul(&product(qd, d, true), (&a.attention, 0), (&l.wo, 0), (&a.x, 0))?;

            sink.rms_norm((&a.x, 0), (&l.ffn_norm, 0), (&a.normed, 0), n, d, eps)?;
            sink.matmul(&product(d, f, false), (&a.normed, 0), (&l.w_gate, 0), (&a.gate, 0))?;
            sink.matmul(&product(d, f, false), (&a.normed, 0), (&l.w_up, 0), (&a.up, 0))?;
            sink.silu_mul(&a.gate, &a.up, n * f)?;
            sink.matmul(&product(f, d, true), (&a.gate, 0), (&l.w_down, 0), (&a.x, 0))?;
        }
        sink.rms_norm((&a.x, 0), (&self.norm, 0), (&a.normed, 0), n, d, eps)?;
        for first in (0..n).step_by(self.logit_rows) {
            let rows = self.logit_rows.min(n - first);
            let dims = MatmulDims::single(rows, d, c.vocab_size, false, false, false);
            sink.matmul(&dims, (&a.normed, first * d), (&self.head, 0), (&a.logits, 0))?;
            sink.cross_entropy(&a.logits, &self.targets, &a.losses, first, rows, c.vocab_size)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use ferrum_tensor::device::{self, with_device, Device};
    use ferrum_tensor::kernels;

    use super::*;

    /// Token losses of the CPU's graph path.
    fn reference(model: &FerrumForCausalLM, inputs: &[u32], targets: &[u32], seq: usize) -> Vec<f32> {
        let logits = with_device(Device::Cpu, || {
            let _no_grad = ferrum_tensor::no_grad();
            model.forward(inputs, inputs.len() / seq, seq).to_vec()
        });
        let loss = |(z, &t): (&[f32], &u32)| z.get(t as usize).map_or(0.0, |y| kernels::log_sum_exp(z) - y);
        logits.chunks(model.config.vocab_size).zip(targets).map(loss).collect()
    }

    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1e-3, "{what}, token {i}: {g} vs {w}");
        }
    }

    #[test]
    fn losses_match_the_cpu() {
        if !device::gpu_for_test("losses_match_the_cpu") {
            return;
        }
        let ctx = device::gpu().unwrap();
        let tiny = ModelConfig { max_seq_len: 400, ..ModelConfig::tiny_test() };
        let biased = ModelConfig { qkv_bias: true, ..tiny.clone() };
        // Heads of 96 values, which the tiled attention kernel does not take, and a vocabulary
        // smaller than a workgroup.
        let wide = ModelConfig { d_model: 192, n_q_heads: 2, n_kv_heads: 1, vocab_size: 200, ..tiny.clone() };
        for (name, cfg) in [("tiny", tiny), ("biased", biased), ("wide", wide)] {
            let model = FerrumForCausalLM::new(cfg.clone(), 5).unwrap();
            // Scale the head up, so that the losses differ between tokens.
            model.lm_head.data_mut().iter_mut().for_each(|w| *w *= 40.0);
            // One token, parts of attention tiles and several of them, and more than a page.
            for (batch, seq) in [(1, 1), (5, 3), (3, 64), (2, 130), (3, 300)] {
                let n = batch * seq;
                let ids: Vec<u32> = (0..=n as u32).map(|i| (i * i * 7 + i * 31 + 3) % cfg.vocab_size as u32).collect();
                let (inputs, mut targets) = (&ids[..n], ids[1..].to_vec());
                targets[n / 2] = u32::MAX;
                let want = reference(&model, inputs, &targets, seq);
                // The head in one part, and in several with a partial last one.
                for logit_rows in [n, 64] {
                    let mut gpu = GpuModel::with_logit_rows(ctx, &model, batch, seq, logit_rows).unwrap();
                    let got = gpu.losses(inputs, &targets).unwrap();
                    assert_close(&got, &want, &format!("{name} {batch}x{seq}"));
                    // Fewer sequences than there is room for.
                    let fewer = n - seq;
                    let got = gpu.losses(&inputs[..fewer], &targets[..fewer]).unwrap();
                    assert_close(&got, &want[..fewer], &format!("{name} {}x{seq}", batch - 1));
                }
            }
        }
    }

    #[test]
    fn passes_stay_within_dispatch_limits() {
        let cfg = ModelConfig::small_45m();
        assert_eq!(max_sequences(&cfg, 256), 32);
        assert_eq!(max_sequences(&cfg, 10_000), 1);
        let wide = ModelConfig { ffn_dim: 14_336, ..cfg };
        assert!(max_sequences(&wide, 128) * 128 * wide.ffn_dim <= MAX_ELEMENTS);
    }
}
