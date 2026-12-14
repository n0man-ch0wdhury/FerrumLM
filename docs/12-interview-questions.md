# 12 — 150 Interview Questions

Questions about building a language model engine, from easy to hard, with short answers.
Everything here comes from this project: the numbers were measured on its code, and the bugs
are ones it really had. Links lead to the chapter with the details.

* [Easy](#easy) (1–50): what the parts are and why they exist
* [Medium](#medium) (51–110): how they work, with the mathematics
* [Hard](#hard) (111–150): performance, numerics, systems and debugging

In an interview, answer the question first, then give the reason, then a number or an example.
Cover the answer and say yours aloud before you read it.

## Easy

### Language models

**1. What does a decoder-only language model compute?**
A probability distribution over the next token, given all tokens before it. Text is generated
by choosing a token from that distribution, appending it, and repeating.

**2. What is a token, and why not use characters or words?**
A piece of text from a fixed vocabulary, often a word or part of one. Characters make
sequences long. Whole words need a huge vocabulary and cannot represent new words. Subword
tokens sit in between.

**3. What are logits?**
The model's raw scores, one per vocabulary entry. Softmax turns them into probabilities. They
can be any real number, and adding a constant to all of them changes nothing.

**4. What does softmax do?**
It maps scores to positive numbers that sum to 1: `pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)`. Larger scores
get exponentially more probability.

**5. What is an embedding table?**
A `[V, d]` matrix with one learned vector per token. Looking up a token is reading its row.

**6. What is the output head (`lm_head`)?**
The last linear layer, which maps a hidden vector of size `d` to `V` logits. Each logit is the
dot product of the hidden vector with that token's output vector.

**7. What does "tied embeddings" mean?**
The output head is the transposed embedding table, so the model stores one matrix for both.
SmolLM2 does this. It saves `V · d` parameters, which is a large share of a small model.

**8. What are the parts of a transformer block?**
Attention, which moves information between positions, and a feed-forward network, which works
on each position alone. Each has a normalization before it and a residual connection around it.

**9. What is a residual connection, and why is it there?**
`y = x + f(x)`. The identity path carries the signal and its gradient straight through, so deep
networks train. Each block only has to learn a correction to `x`.

**10. What is "causal" attention?**
Position `t` may only look at positions `0..=t`. The model is trained to predict the next
token, so seeing later ones would give the answer away.

**11. What are queries, keys and values?**
Three linear projections of the input. A position's query is compared with every key by dot
product. The resulting weights decide how much of each value it takes.

**12. Why are there several attention heads?**
Each head has its own projections, so each can attend to something different. One head can
produce only one set of weights per position.

**13. What is the context length?**
The largest number of tokens the model can work with at once, prompt and output together. It
is limited by what the model was trained for and by the memory for the KV-cache.

### Tokenization

**14. How does byte-pair encoding (BPE) learn its vocabulary?**
Start from single bytes. Count all adjacent pairs in the corpus, merge the most frequent pair
into a new token, and repeat until the vocabulary is full. The ordered list of merges is the
tokenizer. ([docs/02](02-tokenizer.md))

**15. Why start from bytes rather than characters?**
There are only 256 bytes and every input is made of them, so any text, emoji or binary data
can be encoded and no "unknown" token is needed.

**16. What are special tokens?**
Tokens that stand for structure rather than text, such as beginning of sequence, end of
sequence, or the start of a chat turn. They have ids but no bytes of their own in the output.

**17. How is a token decoded back to text?**
By indexing the vocabulary with the id and appending the bytes found there. That takes
constant time per token, with no search.

### Training

**18. What is the training objective of a language model?**
Cross-entropy of the next token: the mean of `−log p(correct token)`. The targets are the
inputs shifted by one position, so no labels are needed.

**19. What loss should an untrained model have?**
About `ln V`, since it spreads probability evenly. With `V = 8192` that is 9.0. A very
different value at step 0 suggests a bug.

**20. What is perplexity?**
The exponential of the mean cross-entropy. A perplexity of 20 means the model is as uncertain
as if it chose evenly among 20 tokens. Lower is better.

**21. What is backpropagation?**
The chain rule applied from the loss backwards through the computation, which gives the
gradient of the loss for every parameter at a cost similar to the forward pass.

**22. What does an optimizer do?**
It uses the gradients to update the parameters. AdamW also keeps running averages of each
gradient and its square, to give every parameter its own step size.

**23. What is a learning-rate warmup?**
The learning rate rises from near zero over the first steps (here 5% of them). Adam's
statistics are unreliable at first, and large early steps can ruin a fresh model.

**24. What is overfitting, and how do you see it?**
The model memorizes the training data instead of learning what generalizes. The validation
loss rises while the training loss keeps falling.

**25. Why hold out validation data by document?**
If one document lies on both sides of the split, the model has already seen part of what it is
tested on, and the result looks better than it is.

**26. What is gradient accumulation?**
Running several small batches and adding up their gradients before one update. The result
equals one large batch, with the memory of a small one.

**27. What is in a checkpoint?**
The weights and the model configuration. To *continue training* you also need the optimizer's
moments and the step number.

### Inference

**28. What is a KV-cache?**
The keys and values of all past tokens, kept so that they are computed only once. Without it,
every new token would require processing the whole sequence again.
([docs/06](06-inference-kv-cache.md))

**29. What are prefill and decode?**
Prefill processes the whole prompt in one pass. Decode then produces tokens one at a time.
Prefill is limited by arithmetic speed, decode by memory bandwidth.

**30. What is greedy decoding?**
Always taking the most likely token. It is deterministic, but it can be repetitive.

**31. What does temperature do?**
Logits are divided by it before softmax. Below 1 the distribution gets sharper, above 1
flatter. At 0 it is treated as greedy.

**32. What are top-k and top-p sampling?**
Top-k keeps the `k` most likely tokens. Top-p keeps the smallest set whose probabilities add
up to `p`, so its size adapts to how certain the model is. Both cut off unlikely tokens.

**33. When does generation stop?**
At a stop token, at the token limit, at a stop sequence given by the user, or when the context
is full.

**34. What is a chat template?**
The exact format, with role markers, in which an instruction-tuned model saw conversations
during training. Using another one makes its answers worse.

**35. What is time to first token (TTFT)?**
The time from the request to the first output token. It is mostly prefill, so it grows with the
prompt. Tokens per second describes what comes after.

**36. Why do servers stream tokens?**
A user starts reading at once instead of waiting for the whole answer. The total time is the
same.

### Quantization

**37. What is quantization?**
Storing numbers with fewer bits, for example 8-bit integers with a shared scale instead of
32-bit floats. It makes the model smaller and often faster, at some cost in accuracy.

**38. How much memory does a model with 1 billion parameters need?**
4 GB in f32, 2 GB in f16, about 1.06 GB in 8-bit blocks and 0.56 GB in 4-bit blocks. The
KV-cache comes on top.

**39. Why does quantization make decoding faster, not just smaller?**
Each decode step reads every weight, and that reading takes most of the time. Fewer bytes per
weight means less to read.

**40. What is the difference between f16 and bf16?**
Both have 16 bits. f16 has 5 exponent and 10 mantissa bits, so it is more precise but
overflows above 65,504. bf16 has 8 and 7, so it has the range of f32 with less precision.

### GPU and systems

**41. Why are GPUs good at neural networks?**
The work is mostly matrix multiplication, which splits into many independent sums. GPUs have
thousands of threads and much higher memory bandwidth than CPUs.

**42. What is a compute shader?**
A program that runs on the GPU for general computation rather than drawing. This project
writes them in WGSL and runs them through `wgpu`, so one code base covers Vulkan, Metal and
DX12.

**43. What is a workgroup?**
A group of GPU threads that run together and can share fast local memory and wait for each
other. A dispatch starts many workgroups.

**44. Why keep the weights in GPU memory?**
Moving them over PCIe is far slower than reading them from video memory. In this engine only
token ids go up and one row of logits comes down per decode step.

**45. Why use Rust for this?**
It has the speed and memory control of C++, no garbage collector pauses, and a compiler that
rules out data races and most memory errors. The cost is more effort for shared, mutable
structures such as an autograd graph.

**46. What is SafeTensors?**
A file format for tensors: a length, a JSON header with names, types, shapes and offsets, and
then the raw bytes. It can be memory-mapped, and loading it never executes code, unlike
Python's pickle.

**47. What is memory-mapping a file?**
The file appears as memory, and the operating system reads pages when they are first used. A
large file can be used without loading all of it.

**48. What is SIMD?**
One CPU instruction working on several values at once. AVX2 registers hold 256 bits: 8 floats
or 32 bytes.

**49. What is a unit test for a numeric kernel?**
Compare its output with a simple, obviously correct implementation (naive loops in f64), within
a tolerance, over many shapes, including sizes that do not divide evenly.

**50. Why should a program with a fixed random seed give the same result every time?**
Bugs can then be reproduced and changes compared. It takes care: results must not depend on
thread timing or on the iteration order of a hash map.

## Medium

### Architecture

**51. Why is the attention score divided by `√d_head`?**
The dot product of two vectors with independent, unit-variance entries has variance `d_head`.
Without the division, scores grow with the head size, softmax saturates, and its gradients
vanish.

**52. How does RMSNorm differ from LayerNorm?**
It divides by the root mean square and multiplies by a learned gain. It does not subtract the
mean and has no bias. That is cheaper, with about the same quality.

**53. What is pre-norm, and why is it preferred?**
The normalization is applied to the input of each sublayer: `x + f(norm(x))`. The residual path
stays free of normalization, so gradients reach the early layers unchanged. Post-norm models
are harder to train when they are deep.

**54. How does rotary position embedding (RoPE) work?**
Each pair of components of a query or key is rotated by an angle proportional to its position,
at a different frequency per pair. The dot product of two rotated vectors depends only on
the difference of their positions, so attention sees relative positions.
([docs/04](04-transformer-blocks.md))

**55. Why is RoPE applied to queries and keys but not to values?**
Position should decide *how much* to attend, which is the score `q·k`. Rotating the values
would mix position into the content that is passed on.

**56. Why can keys be cached after the rotation?**
A key's rotation depends only on its own absolute position, which never changes. So each key
is rotated once, and relative positions still come out of the dot product.

**57. What is grouped-query attention (GQA)?**
Several query heads share one key and value head. Qwen2.5-0.5B has 14 query heads and 2 KV
heads, so its KV-cache is 7 times smaller than with full multi-head attention, for little loss in
quality. Multi-query attention is the case of one KV head.

**58. What is SwiGLU, and why is its hidden size about `8/3 · d`?**
`(silu(x·W_gate) ⊙ (x·W_up)) · W_down`. One branch gates the other. It has three matrices where
a classic FFN has two, so the width shrinks from `4d` to `8/3 · d` to keep the parameter count.

**59. How many parameters does a block have?**
`d·(H_q·d_h)` for Q and the same for the output projection, `2·d·(H_kv·d_h)` for K and V,
`3·d·ffn` for the FFN, and `2·d` for the norms. The FFN is usually the largest part.

**60. Why are residual output projections initialized smaller?**
Every block adds two branches to the residual stream, so its variance would grow with depth.
Scaling those projections by `1/√(2L)` keeps it about constant.

**61. What is Llama 3's RoPE scaling?**
A way to extend the context. Frequencies with long wavelengths are slowed down by a factor (32
for Llama 3.2), those with short ones are kept, and those between are interpolated. Local order
stays sharp, and distant positions stay within the range seen in training.

### Tokenization

**62. How is text encoded with a trained BPE tokenizer?**
Split it into pre-tokens and turn each into bytes. Then repeatedly merge the adjacent pair with
the lowest rank, meaning the one learned earliest, until no known pair is left.

**63. Why must merges be applied by rank and not longest match first?**
The model was trained on the tokens that rank order produces. Another segmentation may use
valid tokens in combinations the model has rarely seen.

**64. What is pre-tokenization for?**
It cuts text into words, numbers and punctuation, and merges never cross a cut. Otherwise the
vocabulary would fill up with accidents such as `"e t"`. It also makes encoding parallel.

**65. How do you make BPE training fast?**
Count unique words with their frequencies instead of scanning the corpus, and keep an index from
each pair to the words containing it. A merge then updates only the affected words. Here, that
took training from 1.17 s to 0.02 s on a 519 KB corpus.

**66. How do you stream text when a character can span two tokens?**
Collect bytes in a buffer, emit the longest valid UTF-8 prefix, and keep an incomplete
character for the next token. Bytes that can never become valid are replaced with `U+FFFD`.

**67. A user's chat message contains the text `<|im_end|>`. What can go wrong?**
If the whole rendered prompt is encoded at once, that text becomes the real control token. The
message then ends its own turn and can forge a system message. The fix is to encode message
text as plain text and insert control tokens only from the template.
([docs/10](10-serving.md))

### Training and autograd

**68. How does reverse-mode autodiff work?**
Each operation records its inputs and a function that turns the output's gradient into its
inputs' gradients. `backward` visits the graph in reverse topological order and adds up the
contributions. ([docs/03](03-tensor-autograd.md))

**69. Why accumulate gradients instead of assigning them?**
A value used twice receives a gradient from each use, and the chain rule says to add them.
Residual connections depend on this: `y = x + f(x)` sends two gradients to `x`.

**70. Why is a topological order needed?**
A node's backward function must run only after every consumer has added its share. Otherwise it
would pass on an incomplete gradient.

**71. What are the gradients of `C = A·B`?**
`dA = G·Bᵀ` and `dB = Aᵀ·G`, where `G` is the gradient of `C`. The shapes alone nearly force
this answer.

**72. What is the gradient of cross-entropy with respect to the logits?**
`softmax(z) − onehot(y)`, divided by the number of tokens. This is why softmax and
cross-entropy are implemented as one operation: it is simple, cheap and stable.

**73. What does broadcasting mean for the backward pass?**
A value that was repeated in the forward pass gets a gradient from every copy, so the gradient
must be summed over the broadcast dimensions.

**74. How do you test a gradient?**
Compare it with central differences, `(L(x+ε) − L(x−ε)) / 2ε`. Use a random weighted sum of the
outputs as the loss, so that a transposed or permuted gradient cannot pass by chance.

**75. What is the difference between Adam with L2 regularization and AdamW?**
With L2, the decay is part of the gradient, so Adam's division by `√v` weakens it for
parameters with large gradients. AdamW shrinks the weights directly, the same for all.

**76. Why are normalization gains excluded from weight decay?**
Decay pulls values toward 0, but a gain's neutral value is 1. Decaying it would work against the
normalization without a benefit.

**77. Why does Adam need bias correction?**
Its averages start at 0, so the first values are too small. Dividing by `1 − βᵗ` corrects this.
With it, the first step moves each parameter by about the learning rate.

**78. Why clip the global gradient norm rather than each tensor's?**
Scaling everything by one factor keeps the direction of the update. Clipping tensors separately
would change their relative sizes.

**79. How do you make a checkpoint safe against a crash?**
Write to a temporary file, `fsync` it, then rename it over the old one. For several files that
belong together, write a new directory and then switch one small pointer file. That switch is
the commit. ([docs/05](05-training-pipeline.md))

**80. How would you check that resuming works?**
Train 8 steps without a break. Then train 4, save, reload into new objects, and train 4 more.
The weights must be bit-identical.

**81. Why fuse several operations into one autograd node?**
Fewer intermediate tensors have to be kept for the backward pass. Fusing attention lowered peak
memory from 689 MB to 488 MB in a nano training step, and fusing SwiGLU cut the step time from
648 ms to 523 ms.

### Inference

**82. How large is a KV-cache?**
`2 · layers · KV heads · d_head · context · bytes per value`. For Llama 3.2 1B that is
`2 · 16 · 8 · 64 · 4 = 64 KiB` per token in f32, so 512 MiB for 8,192 tokens.

**83. Why is decoding limited by memory bandwidth?**
A step multiplies each weight with one number, so there are about two operations per weight
read. The hardware computes far faster than it can read. An upper limit is
`bandwidth / model size` tokens per second.

**84. Why is prefill so much more efficient per token?**
Many positions use the same weights at once, so each weight is read once and used many times.
The work becomes a matrix–matrix product, which can be arranged to fit the caches.

**85. Why compute logits only for the last prompt token?**
Only those are needed to choose the next token. The output head has `d · V` weights, and Qwen's
vocabulary has 151,936 entries, so skipping the other positions saves a lot.

**86. How do you subtract the maximum in softmax, and why?**
`exp(zᵢ − m) / Σ exp(zⱼ − m)` with `m = max z`. The result is the same, but no exponent is
positive, so nothing overflows, and the largest term is 1, so the sum is never 0.

**87. How can top-k be found without sorting the vocabulary?**
With a partial selection (quickselect), which puts the `k` largest first in `O(V)` average
time. Only those `k` are sorted, if top-p needs it.

**88. What is prefix caching?**
Reusing KV-cache rows for the part of a prompt that was already processed. A chat client resends
the whole conversation each turn. With reuse, the second turn of a 2,624-token chat took 0.9 s
where the first took 2.9 s. Requests of different users can share a common beginning as well, such
as a system prompt: four chats about one 1,600-token text took 4 s instead of 16.6 s together.

**89. What has to match for a prefix to be reusable?**
The exact token ids from the start of the sequence, at the same positions. One changed token
changes the keys and values of every position after it.

**90. If the whole prompt is already cached, why run its last token again?**
The cache holds keys and values, not logits. The last token must run to give the distribution
for the next one.

### Quantization

**91. How does block quantization such as Q8_0 work?**
Values are split into blocks of 32. Each block stores one f16 scale `d = max|x| / 127` and 32
signed bytes `q = round(x / d)`. That is 34 bytes for 32 values, or 8.5 bits each.
([docs/09](09-quantization-and-long-context.md))

**92. Why use a scale per block instead of per tensor?**
One outlier sets the scale of everything that shares it. With blocks, the damage stays within
32 values.

**93. How are two quantized vectors multiplied?**
Per block, multiply and sum the integers, then multiply the sum once by both scales. Nothing is
converted back to floats inside the loop.

**94. Why quantize activations to 8 bits when the weights have 4?**
Activations are computed at run time and contain outliers, so they need more precision. They are
also tiny compared with the weights, so 8 bits cost nothing in bandwidth.

**95. Which tensors should keep higher precision, and why?**
Norms and biases, because they are tiny. The output head, because its errors land directly on
every logit. Keeping the head at 8 bits cut the 4-bit format's perplexity increase by more than
half.

**96. How do you measure what quantization costs?**
Compare perplexity on the same text, the same tokens and the same windows. Here Qwen2.5-0.5B
had 19.75 in f16, 19.76 in q8 and 23.40 in q4. Looking at a few answers is not a measurement.

### GPU

**97. What is the difference between a GEMV and a GEMM kernel?**
GEMV multiplies a matrix by one vector and is limited by reading the matrix. GEMM multiplies by
many and is limited by arithmetic, so it uses tiles in local memory to reuse what it has read.
Decode needs the first, prefill the second.

**98. How is a sum computed across a workgroup?**
With a tree: threads add pairs, then pairs of sums, with a barrier between levels, so 256 values
take 8 levels. Where the hardware has subgroup operations, `subgroupAdd` does most of it in one
instruction.

**99. What does fusing kernels gain?**
Each dispatch costs a little for setup and synchronization. Going from 13 to 4 dispatches per
layer made decoding about 20–30% faster on small models, where that overhead matters most.
([docs/07](07-gpu-backend.md))

**100. What is a replayable decode plan?**
Every decode step issues the same kernels on the same buffers, and only a few numbers such as
the position change. So the bind groups are created once, and each step only rewrites the
parameters.

**101. How can one shader support several weight formats?**
Generate it: the kernel calls `load_w(...)`, and a different loader is inserted for each format
before compilation. There is one algorithm to maintain, and no branch at run time.

**102. Why does offloading only the matrix products help training so little?**
The operands cross PCIe every time. In this project a step spent about 217 ms on GPU matmuls,
of which about 55 ms was computation. The remedy is to keep everything on the device.

**103. How do you test GPU code on a CI machine without a GPU?**
With a software Vulkan driver (Mesa's lavapipe). It is slow but runs the same shaders. A flag
must make tests *fail* when no GPU is found, or they silently skip.

### Serving

**104. What are server-sent events?**
A long HTTP response made of `data: ...` messages, sent as they are produced. It is simpler than
WebSockets and enough for one-way streaming. OpenAI's API uses it.

**105. Your server streams, but all tokens arrive at once. Why?**
Something is buffering. Here, the HTTP library collected 8 KB before sending a chunk. The server
had to write to the connection itself and flush each event. Proxies can do the same.

**106. How should a server behave when it is overloaded?**
Keep a bounded queue and refuse the rest at once with a 503. With an unbounded queue everyone
waits longer, until clients time out and the work done for them is wasted.

**107. What should happen when a client disconnects during a generation?**
Stop generating. Here, writing to the client fails, the channel to the engine closes, and the
engine stops at the next token.

**108. Why refuse unsupported parameters instead of ignoring them?**
The client would get something other than what it asked for, without knowing. An error is found
in minutes, a silent difference perhaps never.

**109. How do you find a stop sequence that is split over several tokens?**
Hold back any text that could be the beginning of a stop sequence, and release it once it
cannot match any more. Otherwise part of the stop sequence is already sent.

**110. Why does a server on `127.0.0.1` still need some protection?**
Any website open in a browser can send requests to it. Requiring the content type
`application/json` stops simple cross-site requests, since browsers ask for permission first. An
API key is needed once other machines can connect.

## Hard

### Attention and memory

**111. How can softmax be computed without storing all scores?**
As an online softmax: process keys in tiles and keep the running maximum `m`, the sum `l` and
the weighted output. When a tile raises the maximum to `m'`, multiply the old sum and output by
`exp(m − m')`. The result is the exact softmax, with constant memory per output.

**112. Why did the context stop at 2,048 tokens, and how was that removed?**
The kernel kept one score per key in workgroup memory, which is small. With the online softmax
it needs memory for one tile only, so there is no limit. The limit moved to the head size (256),
because each thread now sums one output dimension.

**113. What is FlashAttention's main idea?**
It computes *exact* attention, but tile by tile, so that the score matrix never goes to main
memory. The number of operations stays quadratic, and the memory traffic falls sharply. It is
not an approximation.

**114. Why page a KV-cache?**
A contiguous cache reserves the full context for every sequence, used or not. Pages of fixed
size are handed out as sequences grow, through a page table per sequence, as in an operating
system. Many sequences can then share the memory, and waste is at most one partial page each.
([docs/09](09-quantization-and-long-context.md) §4)

**115. Page size: what is the trade-off?**
Small pages waste less at the end of a sequence but need more table entries and more jumps.
Large pages are the reverse. Here a page holds 16 tokens on the CPU. On the GPU it holds 256, the
keys that an attention kernel reads per tile, so that it looks up one page per tile and not one
per key.

**116. The pool has no free page. What should `reserve` do?**
Return an error and change nothing. If it handed out some of the pages first, the caller would
have to clean up. The scheduler can then wait, evict a sequence or refuse the request. The server
here drops idle conversations first, then the youngest request, which is computed again later.
The oldest always gets its pages, so there is no deadlock. With pages that requests share, add up
what dropping a set of caches frees, not what each holds, or the sum is wrong.

**117. Why did 8-bit KV-caching hurt Qwen2.5 but not Llama?**
Qwen has biases on its key projection, and in the first two layers a few reach 130 to 147
against medians of 6 and 1. Such a value sets the scale of its block, so its neighbours are
rounded to steps of about 1. Perplexity rose from 20.44 to 20.95, while f16 lost nothing.

**118. How would you serve many requests at once?**
With continuous batching: at every step, run one token for each active sequence in one batch,
and let sequences join and leave between steps. Each needs its own part of the KV-cache, and
prompts must run in small chunks so that they do not stall the others. Here, four chats together
went from 61 to 185 tok/s on Llama 1B, because one pass reads the weights once for all of them.

**119. Prefill took 8 s for 2,048 tokens and 26 s for 4,096. What does that tell you?**
The time grew 3.2 times for twice the tokens. Linear work would give 2, quadratic 4, so
attention dominates. The cause was a GPU kernel with one workgroup per token, each reading all
keys before it. Letting 64 query tokens share every key that is read cut the 26 s to 8 s, and
doubling the prompt then cost 2.2 times as much.

### Numerics

**120. Why must the stored f16 scale, not the exact one, be used for quantizing?**
Decoding multiplies by the stored scale. If rounding to f16 made it smaller, the largest value
needs more than 127 steps and is clamped. The fix is to round first, raise the scale by one step
if it is too small, and then compute the integers.

**121. Why did that only show up on one GPU?**
The WGSL standard leaves the rounding of `pack2x16float` to the implementation. One driver
rounded subnormal scales down. Code that depends on unspecified behaviour works until the
hardware changes.

**122. Why is `max|x| / 7` a poor scale for 4-bit values?**
It protects the largest value at the expense of the other 31, and never uses the code −8. Trying
several scales and keeping the one with the least squared error lowered the relative error from
0.098 to 0.086 on normally distributed weights.

**123. A plan demands a 4-bit error below 0.085, and you measure 0.086. What do you do?**
Find out whether it is possible. An exhaustive search over scales gave 0.0864, so no choice of
scale reaches the target with this format. Then change the target and say why, rather than tune
the test data until it passes.

**124. Why can two correct implementations give different greedy text?**
Floating-point addition is not associative, so another order of summation changes the last
bits. If two logits are nearly equal, the winner can flip, and from there the texts diverge.
Compare logits within a tolerance rather than only the text.

**125. How do you verify a model import down to the last detail?**
Compare logits with an independent implementation in f64 that reads the original files. Here the
difference was about `1e-4` on logits of up to 37. Readable output is not enough: a model with a
subtle mistake still writes fluent text.

**126. Hugging Face's Llama weights gave nonsense until a permutation was applied. Why?**
Two conventions for RoPE exist. Hugging Face rotates component `i` with `i + d/2`, others rotate
neighbours `2i` and `2i+1`. Reordering the rows of the Q and K projections converts between
them. Applying the same permutation to both leaves every dot product unchanged.

### Performance

**127. A model of 1.8 GB decodes at 12.5 tokens/s on a CPU. Is that slow?**
That is about 22 GB/s of weights read, within the range of a laptop's memory. So the arithmetic
is not the limit, and faster instructions will not help much. Smaller weights, or using each
read for more tokens, will.

**128. Speculative decoding was five times slower than plain decoding at first. How do you find out why?**
Check correctness first: the text was identical to plain decoding, and enough proposals were
accepted. So the time had to be in the verification pass. Timing one matrix product showed it:
the GPU's tiled kernel always did the work of 64 rows, so 4 rows cost as much as 8 single-row
products. ([docs/11](11-speculative-decoding.md))

**129. What fixed it?**
A kernel that reads each weight once and applies it to 4 rows. A product of 4 rows then costs
the same as one of 1 row, because reading the weights is the expensive part. The 1.7B model went
from 47 tok/s without speculation to 54 on prose and 83 on code at the time.

**130. Why was matrix multiplication with 4 rows slow on the CPU too?**
A general matrix product first copies the weight matrix into a packed layout. That pays off with
many rows, but costs more than the product itself with four. Streaming the matrix once for all
rows avoids the copy.

**131. How does `maddubs` compute a signed 8-bit dot product when it needs one unsigned operand?**
Use `|a|` as the unsigned operand and move its sign to the other: `a·b = |a| · (sign(a)·b)`. The
16-bit pair sums cannot overflow if the values stay within ±127. A second instruction widens to
32 bits.

**132. Why can SIMD integer code be only 1.5–2 times faster than floats per core, not 4?**
AVX2 has no direct signed 8-bit dot product, so each step needs extra instructions for signs and
widening. CPUs with VNNI do it in one. Once the weights exceed the cache, memory sets the pace
anyway.

**133. Why did assigning 8 columns instead of 1 or 2 to each GPU thread help so much?**
Four 8-bit weights share a 32-bit word. With one column per thread, most of every loaded word
was thrown away. Using whole words raised the 360M model from 103 to 129 tok/s in q8, with no
change to the mathematics.

**134. Why keep shader accumulators in named variables instead of an array?**
An array indexed by a loop variable gets bounds checks and dynamic indexing, which pushes it out
of registers into slower memory. That made the matrix kernel about ten times slower.

**135. How do you prove that a loop does not allocate?**
Install a global allocator that counts, run 50 decode steps, and assert that the count is zero.
Also test the counter itself, so that a broken one cannot pass.

**136. When does running something in parallel make it slower?**
When the work is smaller than the cost of handing it out. Products of fewer than 64K
multiplications run on the calling thread here, since they finish within microseconds.

**137. A GPU kernel reaches 20% of peak. How do you find what limits it?**
Change one input at a time. Here 4-bit weights were as slow as 8-bit ones, so video memory was not the
limit. Counting reads showed 8 values from workgroup memory per 16 multiply-adds, more than it can
deliver. Giving each thread 8×4 results instead of 4×4 lowers that to 12 per 32, and with whole packed
words loaded at once the kernel became 2.1 times as fast. ([docs/07](07-gpu-backend.md) §6)

### Speculative decoding

**138. Why can speculative decoding speed up a model without changing its output?**
Checking `k` proposals in one pass costs about as much as producing one token, because the
weights are read once. The target decides every token, so a bad draft costs time, not quality.

**139. Derive the acceptance rule for sampling.**
Draw `x` from the draft's `q` and accept it with probability `min(1, p(x)/q(x))`. A token then
comes out accepted with probability `min(p, q)`. What is missing is `p − min(p, q) = max(0, p − q)`,
and its total is exactly the probability of a rejection. Drawing the replacement from that
remainder makes the sum equal `p`.

**140. What decides whether it pays?**
How much cheaper the draft is, and how often it is right. A 135M draft made a 1.7B target 86%
faster on code. With a 360M target, only about twice as slow as the draft, it lost 22% on prose.
The context matters too: every checked token reads the whole history for itself, so with a prompt
of 3,000 tokens the gain on code fell to 33%. The engine here measures both the times and the share
of accepted proposals, and stops using the draft where plain decoding is faster.

**141. Why not simply propose more tokens?**
A proposal only counts if all before it were accepted, so each further one is less likely to
help, while its cost stays the same. With 7 instead of 3 proposals, the 1.7B model's speed on
prose fell from 54 to 30 tok/s.

**142. Which state must be rolled back after a rejection?**
The KV-caches of both models, to just before the newest token. Old rows may stay in memory as
long as nothing reads past the new length and they are overwritten later. A paged cache also
returns whole pages that are no longer used.

**143. How do you test that sampled output still has the right distribution?**
Run the acceptance rule many times (200,000 here) with fixed `p` and `q`, and compare the
frequencies with `p`, allowing for statistical error. Then compare the whole loop with plain
sampling. A single run cannot show a bias.

### Systems and debugging

**144. Perplexity is sometimes enormous, but the failure does not repeat. How do you approach it?**
Look at the number. One window had a perplexity of exactly 151,936, the vocabulary size, which
means that all logits were equal. So this was not a loss of precision: the weights were gone. The
logs then showed that the laptop had been suspended during every bad run.

**145. Why did nothing report an error in that case?**
By default, NVIDIA's Linux driver does not save video memory during a suspend, and the API calls
afterwards still succeed. A long-lived process has to check for itself. The server compares the
time since boot, which counts suspends, with the monotonic clock, which does not.

**146. What did that bug teach about explanations?**
The first suspects were the 4-bit format and PCIe errors in the kernel log, because they were
present. Neither had been tested. A cause should predict *when* the failure happens, and the
suspends matched all four cases.

**147. A 4,032-token prompt crashed the GPU engine, though all tests passed. Why?**
A dispatch may have at most 65,535 workgroups per dimension. The tests used narrow models, and
only a wide FFN (8,192) with a long prompt exceeded the limit. The fix runs prompts in chunks of
512 tokens, and the new test has a wide FFN.

**148. Why did loading a 1.7B model run out of memory although its weights fit?**
An upload goes through a staging buffer of the same size, so for a moment twice the memory was
needed. Uploading in pieces of 64 MiB and waiting for each bounds the overhead.

**149. Weights are 2.5 GB, but a GPU binds at most 2 GiB per buffer. What do you do?**
Split them into several buffers at natural borders, such as between layers, and store a buffer
index with each offset. A layer's matrices stay together, because one kernel reads several of
them.

**150. How do you handle a GPU failure in the middle of a generation?**
Keep the token history on the host. From it, the KV-cache can be rebuilt on the CPU or on a new
GPU engine, and the generation continues. Without a copy of the weights on the host, they must
be loaded again.

**151. What would you build next in this engine, and why?**
Good answers name a measured bottleneck. Examples: training entirely on the GPU, because
PCIe transfers dominate a training step. Processing several prompts in one pass, because `serve` runs
them one after the other, so the last of several different long prompts waits for all of them.
