# 08 — Running Pretrained Models

FerrumLM's architecture is Llama's: RMSNorm, rotary position embeddings, grouped-query
attention, SwiGLU, no biases. So a Hugging Face `LlamaForCausalLM` checkpoint maps onto
`FerrumForCausalLM` exactly, and the same engine that runs FerrumLM's own models runs it
on the GPU or the CPU.

```bash
# A model directory: config.json, tokenizer.json, tokenizer_config.json,
# generation_config.json and model.safetensors (or shards plus an index)
M=SmolLM2-135M-Instruct
for f in config.json tokenizer.json tokenizer_config.json generation_config.json model.safetensors; do
  curl -fL --create-dirs -o $M/$f https://huggingface.co/HuggingFaceTB/$M/resolve/main/$f
done

ferrum-cli chat --model $M --prompt "What is the capital of France?" --temp 0
ferrum-cli eval --model $M --data heldout.txt --seq-len 256
```

`--model` also accepts a FerrumLM checkpoint (with `--tokenizer`); the directory's
`config.json` tells the two apart. `--checkpoint` is an alias.

## 1. What works

| Supported | Rejected with an error |
| --- | --- |
| `model_type: llama` | other model types (Qwen2 and its attention biases, Gemma, Phi, …) |
| bf16, f16 and f32 weights; one file or shards with `model.safetensors.index.json` | other dtypes (quantised checkpoints) |
| tied (`tie_word_embeddings`) and untied output projections | `rope_scaling` (Llama 3.1+), `head_dim ≠ hidden_size / num_attention_heads` |
| byte-level BPE `tokenizer.json` over GPT-2's byte alphabet, without a normalizer (SmolLM2, GPT-2; Llama 3's `ignore_merges`) | normalizers (Qwen2.5 uses NFC), SentencePiece-style BPE with byte fallback (Llama 2, TinyLlama) |

Both the weights and the tokenizer must be supported, so in practice this means the
**SmolLM2** family (tested: 135M- and 360M-Instruct). TinyLlama's weights would load, but
its tokenizer is SentencePiece-style; Qwen2.5 has attention biases and an NFC normalizer.
Anything FerrumLM cannot run exactly is refused rather than loaded approximately, so a
model that loads produces the reference model's output.

The context is capped by `--max-seq-len` (default 2048). Hugging Face models often declare
8k or more, but the KV-cache is allocated for the whole context, and the GPU attention
kernel holds a score row in workgroup memory and supports at most 2048 positions.

## 2. Weights (`ferrum_train::hf::load_hf_model`)

Three conventions differ from FerrumLM's and are converted once, at load:

* **Matrix layout.** `nn.Linear` stores `W` as `[out, in]` and computes `x·Wᵀ`; FerrumLM
  stores `[in, out]` and computes `x·W`. Every projection is transposed.
* **RoPE pairs.** Hugging Face's Llama rotates `(xᵢ, x_{i+d/2})` (`rotate_half`);
  FerrumLM rotates `(x_{2i}, x_{2i+1})`. Both use frequency `θ^{−2i/d}` for pair `i`, so
  reordering each head's rows of `q_proj` and `k_proj` to `[0, d/2, 1, d/2+1, …]` makes
  them identical. Q and K get the same permutation, which leaves every attention score
  `q·k` unchanged; V and the output projection are untouched.
* **Tied embeddings.** The output projection is the transposed embedding table. In host
  memory it is stored as a second copy (for SmolLM2-135M, 28M of its 163M loaded
  parameters), which keeps the forward pass unchanged. The GPU engine notices the two are
  equal and keeps a single copy (`docs/07` §4).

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

## 4. Chat template

`chat` wraps the prompt as a ChatML user turn when the tokenizer has `<|im_start|>` and
`<|im_end|>` (`--chat-template auto`, the default; `chatml` or `none` to choose):

```text
<|im_start|>system
{--system, if given}<|im_end|>
<|im_start|>user
{--prompt}<|im_end|>
<|im_start|>assistant
```

and prints only the answer, which ends at `<|im_end|>`. SmolLM2's own template adds a
default system message when none is given; FerrumLM adds none unless `--system` is set.

## 5. Verification

* **Tokenizer:** identical ids to `tokenizers` 0.23.3 with SmolLM2's `tokenizer.json` on
  35 texts (every document and source file of this repository plus edge cases: whitespace
  runs, digits, contractions, CJK, emoji, special tokens, bytes without tokens), 147k tokens
  in all, and identical decoding.
* **Weights:** a unit test writes a random bf16 checkpoint in Hugging Face's format and
  compares FerrumLM's logits with an independent f64 forward pass in Hugging Face's
  conventions (`rotate_half`, `[out, in]`, tied embeddings). They agree to `1e-4`; without
  the RoPE row reordering they differ by more than the logits themselves.
* **Real models:** logits for a 16-token ChatML prompt against a numpy float64
  implementation of Hugging Face's Llama that reads the safetensors file directly (max
  |difference|; logits reach about ±37; the most likely token agreed at every position):

| FerrumLM path | SmolLM2-135M-Instruct | SmolLM2-360M-Instruct |
| --- | --- | --- |
| CPU graph forward, all 16 positions | 1.5e-4 | 1.2e-4 |
| CPU engine, prefill + 12 decode steps | 1.1e-4 | 7.8e-5 |
| GPU engine, f32 weights | 3.7e-5 | 5.1e-5 |
| GPU engine, f16 weights | 4.0e-5 | 4.2e-5 |

* **Unsupported files are refused:** Qwen2.5's and TinyLlama's `tokenizer.json` fail to
  import with "tokenizers with a normalizer are not supported".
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

The 360M decode rates come from short answers (7 tokens), so they include more start-up
than the 135M ones. Loading the 135M model takes about 1.2 s. `eval` reports perplexity 53 on this repository's README and
495 on the same words shuffled.
