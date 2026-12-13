# 08 — Running Pretrained Models

FerrumLM's architecture is Llama's: RMSNorm, rotary position embeddings, grouped-query
attention, SwiGLU. So a Hugging Face `LlamaForCausalLM` checkpoint maps onto
`FerrumForCausalLM` exactly, and so does a `Qwen2ForCausalLM` one, which differs only by
biases on the Q, K and V projections. The same engine that runs FerrumLM's own models runs
them on the GPU or the CPU.

```bash
# A model directory: config.json, tokenizer.json, tokenizer_config.json,
# generation_config.json and model.safetensors (or shards plus an index)
M=SmolLM2-135M-Instruct
for f in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors; do
  curl -fL --create-dirs -o $M/$f https://huggingface.co/HuggingFaceTB/$M/resolve/main/$f
done

ferrum-cli chat --model $M --prompt "What is the capital of France?" --temp 0
ferrum-cli eval --model $M --data heldout.txt --seq-len 256

# Larger models: 4-bit weights keep a 1.7B model within a 4 GB GPU
ferrum-cli chat --model SmolLM2-1.7B-Instruct --gpu-weights q4 --prompt "..."
```

Other repositories work the same way: `Qwen/Qwen2.5-0.5B-Instruct`, and Llama 3.2 from
`unsloth/Llama-3.2-1B-Instruct` (an ungated copy of `meta-llama/Llama-3.2-1B-Instruct`,
whose download requires accepting Meta's license).

`--model` also accepts a FerrumLM checkpoint (with `--tokenizer`); the directory's
`config.json` tells the two apart. `--checkpoint` is an alias.

## 1. What works

| Supported | Rejected with an error |
| --- | --- |
| `model_type: llama`, and `qwen2` (Q, K and V biases) | other model types (Gemma, Phi, Mistral, …) |
| bf16, f16 and f32 weights; one file or shards with `model.safetensors.index.json` | other dtypes (quantised checkpoints) |
| tied (`tie_word_embeddings`) and untied output projections | sliding-window attention (`use_sliding_window: true`) |
| Llama 3's `rope_scaling` (`rope_type: llama3`, Llama 3.1+) | other `rope_scaling` types, `head_dim ≠ hidden_size / num_attention_heads` |
| byte-level BPE `tokenizer.json` over GPT-2's byte alphabet, with no normalizer or NFC (SmolLM2, GPT-2, Qwen2.5, Llama 3 with `ignore_merges`) | other normalizers, SentencePiece-style BPE with byte fallback (Llama 2, TinyLlama) |

Both the weights and the tokenizer must be supported. Tested: SmolLM2 135M-, 360M- and
1.7B-Instruct, Qwen2.5-0.5B-Instruct and Llama-3.2-1B-Instruct. TinyLlama's weights would
load, but its tokenizer is SentencePiece-style. Anything FerrumLM cannot run exactly is
refused rather than loaded approximately, so a model that loads produces the reference
model's output.

The context is `--max-seq-len` (default 2048, capped at the model's own). Hugging Face
models often declare 32k or more, but the KV-cache has room for the whole context from
the start, so it is chosen rather than taken from the model. Attention itself has no length
limit; `--kv-cache f16` or `q8` makes long contexts two or four times cheaper
([docs/09](09-quantization-and-long-context.md)).

## 2. Weights (`ferrum_train::hf::HfCheckpoint`)

Three conventions differ from FerrumLM's and are converted once, at load:

* **Matrix layout.** `nn.Linear` stores `W` as `[out, in]` and computes `x·Wᵀ`; FerrumLM
  stores `[in, out]` and computes `x·W`. Every projection is transposed.
* **RoPE pairs.** Hugging Face's Llama rotates `(xᵢ, x_{i+d/2})` (`rotate_half`);
  FerrumLM rotates `(x_{2i}, x_{2i+1})`. Both use frequency `θ^{−2i/d}` for pair `i`, so
  reordering each head's rows of `q_proj` and `k_proj` to `[0, d/2, 1, d/2+1, …]` makes
  them identical. Q and K get the same permutation (Qwen2's Q and K biases too, as a bias
  is one more column of its rows), which leaves every attention score `q·k` unchanged; V
  and the output projection are untouched.
* **Tied embeddings.** The output projection is the transposed embedding table. In host
  memory it is stored as a second copy (for SmolLM2-135M, 28M of its 163M loaded
  parameters), which keeps the forward pass unchanged. The GPU engine notices the two are
  equal and keeps a single copy (`docs/07` §4).

Two further features map onto the model directly:

* **Q, K and V biases** (Qwen2). `ModelConfig::qkv_bias` adds them after the projections,
  on the CPU and in both GPU paths (inside the fused decode kernel before RoPE, and with an
  `add_bias` kernel otherwise).
* **Llama 3's RoPE scaling.** `ModelConfig::rope_scaling` rescales the RoPE frequencies when
  the tables are built: those with a wavelength under `original_max_position_embeddings /
  high_freq_factor` (8192 / 4 for Llama 3.2) are kept, those over `original / low_freq_factor`
  are divided by `factor` (32), and those between are interpolated. Since only the tables
  change, the kernels need nothing new.

**Loading without an f32 copy.** `HfCheckpoint::open` memory-maps the safetensors files
and checks every tensor's name and shape, but converts nothing. It implements
`ferrum_model::WeightSource`: each `read(name)` converts one tensor to f32 in FerrumLM's
layout. `load_hf_model` reads every tensor into a host `FerrumForCausalLM` (the CPU path).
`InferenceEngine::on_gpu_from` instead encodes each tensor into the GPU format as it is
read and drops it, so the host never holds the model in f32. `chat` takes this path for a
Hugging Face model on the GPU. SmolLM2-1.7B in `q4` loads with about 1.1 GB of host memory,
where the f32 model alone would be 6.8 GB. Such an engine has no host copy to fall back
to: if the GPU cannot take the model, `chat` loads it for the CPU instead (and says so).

bf16 and f16 are widened to f32; `--gpu-weights f16` (the default for `chat`) then stores
the weight matrices on the GPU in f16 again. `--gpu-weights q8`, `q4` or `q4g16` quantize
them to 8 or 4 bits as they are uploaded, keeping the embedding table and output head at
8 bits with 4-bit projections (see `docs/07` §4 for the formats and §6 for speed, memory
and accuracy).

## 3. Tokenizer (`ByteLevelBpeTokenizer::from_hf_dir`)

A `tokenizer.json` keeps its own id layout, so an imported tokenizer carries what the
native layout fixes by convention:

* **Vocabulary.** Entries are written in GPT-2's printable stand-ins for bytes (`Ġ` for a
  space). Each is mapped back to its bytes at load, and BPE then runs on bytes, which is
  equivalent because the mapping is a bijection. Bytes without a token (SmolLM2 has none
  for 21 byte values) are dropped, as `tokenizers` does.
* **Merges.** `"Ġ t"` becomes `(id(Ġ), id(t)) → id(Ġt)` with its rank; encoding applies the
  lowest-rank pair first, as for native tokenizers.
* **Normalization.** Qwen2's NFC normalizer puts text (not added tokens) in Unicode NFC
  before pre-tokenization, with the `unicode-normalization` crate.
* **Pre-tokenization.** `Digits`, `Split` and `ByteLevel` steps, alone or in a `Sequence`.
  GPT-2's pattern needs look-ahead (`\s+(?!\S)` leaves one space to start the next word),
  which the `regex` crate lacks, so imported patterns use `fancy-regex`.
* **Added tokens** (`<|im_start|>`, `<|im_end|>`, …) are found literally in the input before
  pre-tokenization. Special ones decode to nothing.
* **BOS and stop tokens.** A BOS is prepended only if the post-processor does so (SmolLM2's
  does not). Generation stops on `tokenizer_config.json`'s `eos_token` and
  `generation_config.json`'s `eos_token_id`s.

The engine asks the tokenizer for BOS and stop ids (`bos_id`, `stop_ids`) instead of
assuming the native ones, and the loss no longer ignores the native `PAD_ID` (258), which
is an ordinary token in an imported vocabulary.

## 4. Chat templates (`ferrum_infer::chat`)

`chat` wraps the prompt as a user turn in the template whose special tokens the tokenizer
has (`--chat-template auto`, the default; `chatml`, `llama3` or `none` to choose):

```text
ChatML (SmolLM2, Qwen2):
<|im_start|>system\n{--system}<|im_end|>\n
<|im_start|>user\n{--prompt}<|im_end|>\n
<|im_start|>assistant\n

Llama 3:
<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{--system}<|eot_id|>
<|start_header_id|>user<|end_header_id|>\n\n{--prompt}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>\n\n
```

`\n` is a newline; the line breaks above are only for reading. The system turn appears
only with `--system`. Llama 3's `<|begin_of_text|>` is the tokenizer's BOS, which its
post-processor adds. `chat` prints only the answer, which ends at a stop token
(`<|im_end|>`, `<|eot_id|>`). The models' own templates add default system messages
(SmolLM2's, Qwen's, and Llama 3's knowledge-cutoff date); FerrumLM adds none.
`ChatTemplate::render` takes a whole conversation (`Message`s with roles).

## 5. Verification

* **Tokenizer:** identical ids to `tokenizers` 0.23.3 with SmolLM2's `tokenizer.json` on
  35 texts (every document and source file of this repository plus edge cases: whitespace
  runs, digits, contractions, CJK, emoji, special tokens, bytes without tokens), 147k tokens
  in all, and identical decoding. Qwen2.5's and Llama 3.2's tokenizers give identical ids
  on all 1,666 lines of the same texts plus decomposed accents (which NFC must compose).
* **Weights:** a unit test writes a random bf16 checkpoint in Hugging Face's format and
  compares FerrumLM's logits with an independent f64 forward pass in Hugging Face's
  conventions (`rotate_half`, `[out, in]`, tied embeddings). They agree to `1e-4`; without
  the RoPE row reordering they differ by more than the logits themselves. Two more such
  tests cover Qwen2's biases and Llama 3's RoPE scaling (with `factor` 32 and a short
  `original_max_position_embeddings`, so every band of the scaling is exercised), and one
  checks that the lazily read `HfCheckpoint` gives the same tensors as the loaded model.
* **Real models:** logits for a 16-token ChatML prompt against a numpy float64
  implementation of Hugging Face's Llama that reads the safetensors file directly (max
  |difference|; logits reach about ±37; the most likely token agreed at every position):

| FerrumLM path | SmolLM2-135M-Instruct | SmolLM2-360M-Instruct |
| --- | --- | --- |
| CPU graph forward, all 16 positions | 1.5e-4 | 1.2e-4 |
| CPU engine, prefill + 12 decode steps | 1.1e-4 | 7.8e-5 |
| GPU engine, f32 weights | 3.7e-5 | 5.1e-5 |
| GPU engine, f16 weights | 4.0e-5 | 4.2e-5 |

  The same comparison for the new architectures, the reference extended with biases and
  RoPE scaling (15- and 17-token chat prompts; logits up to about 22 and 36):

| FerrumLM path | Qwen2.5-0.5B-Instruct | Llama-3.2-1B-Instruct |
| --- | --- | --- |
| CPU graph forward, all positions | 2.8e-4 | (host model too large here) |
| CPU engine, prefill + decode | 1.7e-4 | |
| GPU engine (`on_gpu_from`), f32 weights | 1.6e-4 | (5 GB, more than the GPU) |
| GPU engine (`on_gpu_from`), f16 weights | 1.5e-4 | 7.6e-5 |
| GPU engine (`on_gpu_from`), q8 weights | 1.7 (top token agrees at 92%) | 0.73 (100%) |

  The f32 and f16 rows agree with the reference on the top token at every position; q8
  differs as much as its rounding should (its perplexity is below).

* **Unsupported files are refused:** TinyLlama's `tokenizer.json` fails to import (it
  has a SentencePiece-style normalizer), as do checkpoints with sliding-window attention
  or another `rope_scaling` type.
* `ignore_merges` was checked against `tokenizers` on a vocabulary where it changes the
  result (with SmolLM2's own vocabulary it changes nothing).

## 6. Measured

On an RTX 2050 (4 GB) and a 12-thread CPU, `chat --temp 0`, 16-token prompt:

| Model | Device | Prefill | Decode |
| --- | --- | --- | --- |
| SmolLM2-135M-Instruct (30 layers, d 576, 9/3 heads) | GPU, f16 weights | 61 ms | 181 tok/s |
| | CPU | 77 ms | 36 tok/s |
| SmolLM2-360M-Instruct (32 layers, d 960, 15/5 heads) | GPU, f16 weights | 198 ms | 77 tok/s |
| | GPU, f32 weights | 291 ms | 55 tok/s |

With 8- and 4-bit weights (`--gpu-weights q8`/`q4`/`q4g16`) and a 200-token answer, 360M
decodes at 129, 155 and 151 tok/s against 94 with f16. 135M decodes at 207, 220 and 216
against 169. In `q4`, all of 360M's weight matrices take 217 MiB of GPU memory. Perplexity
and memory per format are in `docs/07` §6.

The larger models, loaded with `on_gpu_from`, 200-token answers to a ~25-token chat
prompt (prefill / decode):

| Model | f16 | q8 | q4 | q4g16 |
| --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct (24 layers, d 896, 14/2 heads, V 151,936) | 100 ms / 79 tok/s | 105 ms / 110 tok/s | | 248 ms / 120 tok/s |
| Llama-3.2-1B-Instruct (16 layers, d 2048, 32/8 heads, V 128,256) | 161 ms / 36 tok/s | 194 ms / 57 tok/s | | 167 ms / 69 tok/s |
| SmolLM2-1.7B-Instruct (24 layers, d 2048, 32/32 heads) | does not fit | 301 ms / 46 tok/s | 338 ms / 61 tok/s | 248 ms / 60 tok/s |

Perplexity on 4,088 tokens of this repository's documentation (windows of 512, token by
token through the decode path):

| Model | f32 | f16 | q8 | q4 | q4g16 |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B-Instruct | 19.75 | 19.75 | 19.76 | 23.40 | 21.93 |
| Llama-3.2-1B-Instruct | | 25.74 | 25.72 | 29.18 | 28.75 |
| SmolLM2-1.7B-Instruct | | | 12.15 | 14.27 | 14.03 |

As with the small models, q8 is indistinguishable from f16 and q4g16 recovers part of
q4's loss. On the host, loading SmolLM2-1.7B in q4 holds about 1.1 GB of anonymous memory
(the encoded weights before upload, plus one tensor at a time in f32); the checkpoint's
own pages are mapped from the file and only cached. Loaded the old way, as a host f32
model, the same model needs 6.8 GB, and its q8 weights plus their staging copy exceeded
the GPU's 4 GB until uploads were split into 64 MiB pieces.

The 360M decode rates come from short answers (7 tokens), so they include more start-up
than the 135M ones. Loading the 135M model takes about 1.2 s. `eval` reports perplexity 53 on this repository's README and
495 on the same words shuffled.
