# 10 — Serving over HTTP

`ferrum-cli serve` answers OpenAI-compatible requests, so existing clients work with a model
running on your own machine. The code is in `crates/serve` (`ferrum-serve`).

```bash
ferrum-cli serve --model Qwen2.5-0.5B-Instruct --max-seq-len 4096 --kv-cache f16

curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages": [{"role": "user", "content": "What is the capital of France?"}], "stream": true}'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
```

## 1. Endpoints

| Endpoint | |
| --- | --- |
| `POST /v1/chat/completions` | Answers a conversation, using the model's chat template |
| `POST /v1/completions` | Continues a text, or a list of token ids |
| `GET /v1/models`, `GET /v1/models/{id}` | The one model served |
| `GET /health` | `{"status": "ok"}`, without a key |

Both `POST` endpoints take `max_tokens` (or `max_completion_tokens`), `temperature`,
`top_p`, `top_k` (an extension), `seed`, `stop`, `stream` and
`stream_options.include_usage`. Settings a request leaves out come from `--temp`, `--top-k`
and `--top-p`. The `model` field is ignored, since there is only one.

A parameter the server cannot honour gets a 400: `n` above 1, tools, log probabilities,
penalties, logit bias, JSON output, images. Ignoring it would return something other than what
was asked for. Fields the server does not know are ignored.

Without `max_tokens`, output may fill the context. A prompt that leaves no room for output is
refused with the code `context_length_exceeded`, where `chat` would cut its start off.

## 2. Several requests at once

```text
connection threads ──Job {request, events}──▶ queue ──▶ engine thread (Server::run)
        ▲                                                   │
        └──────── Started, Text…, Finished | Failed ────────┘
```

Each connection has a thread that parses the request, queues it, and writes the response. One
thread owns the engine, which holds `--parallel` sequences ([docs/13](13-batched-decoding.md)).
This is continuous batching: the thread repeats one step, and requests join and leave between
steps.

```text
step:  start waiting requests on free sequences
       sample a token for every request whose logits are ready, and send its text
       find KV-cache pages for every request, the oldest first
       run in one GPU pass the new token of each request that is generating, and as much of the
         oldest prompt as fits in a step of 64 to 512 tokens with them (512 if nothing is
         generating)
```

A request's state is its tokens. Those that the engine has not cached yet are what is left to
run: many are a prompt, one is a token to decode, none means that there are logits to sample.

* **Prompts in small parts.** A prompt of 2,000 tokens takes seconds, in which nothing else
  would move. In steps of at least 64 tokens, the size of the kernels' tiles, the others
  continue, slower.
  The oldest prompt goes first. It shares the pass of the generating requests
  ([docs/13](13-batched-decoding.md) §2).
* **How many.** `--parallel` defaults to 4 on the GPU, as more mostly divide the same
  throughput. On the CPU the default is 1, because several gain no speed there.
* **Memory.** On the GPU the requests share a pool of KV-cache pages
  ([docs/09](09-quantization-and-long-context.md) §4) and take what their length needs. By
  default the pool holds a whole context for each request, or as many contexts as fit the GPU;
  `--kv-tokens` sets its size.
* **When the pool is empty,** the conversations kept from finished requests go first, the one idle
  for the longest time before the others. Then the youngest running request gives up its pages.
  It loses no output: it processes its tokens again once there is room. While a request waits for
  memory, younger ones do not start, and the pool holds at least one context. The oldest
  request can therefore always finish. A test runs requests through a pool that is too small and
  compares their output with that of a large one.
  Shared pages become free only when the last request gives them up, so the server asks what
  dropping a set of caches would really free before it drops any.
* **Queue.** Up to `--max-queue` more requests wait. Any beyond get a 503 at once, which
  OpenAI's clients retry.

Measured on an RTX 2050 with an f16 KV-cache and a context of 4,096, four chats of 150 tokens
sent together:

| Model | `--parallel 1` | `--parallel 4` | Last chat's first token |
| --- | --- | --- | --- |
| Qwen2.5 0.5B, f16 | 87 tok/s | 232 tok/s | 5.2 s → 0.13 s |
| Llama 3.2 1B, q8 | 61 tok/s | 185 tok/s | 7.4 s → 0.38 s |

A long prompt that arrives while a chat is running, over HTTP. "Separate" runs the chat's token and 64
tokens of the prompt in two passes, as the server did before:

| Model, prompt | Step | First token | Running chat | Longest pause |
| --- | --- | --- | --- | --- |
| SmolLM2 1.7B q8, 3,612 tokens | separate, 64 | 8.70 s | 6.6 tok/s | 168 ms |
| | **shared, 64** | 7.66 s | 7.6 tok/s | 148 ms |
| | shared, 128 | 6.36 s | 4.5 tok/s | 251 ms |
| Llama 3.2 1B q8, 3,086 tokens | separate, 64 | 5.08 s | 9.7 tok/s | 114 ms |
| | **shared, 64** | 4.35 s | 11.3 tok/s | 97 ms |
| | shared, 128 | 3.41 s | 7.2 tok/s | 154 ms |
| SmolLM2 360M f16, 3,612 tokens | separate, 64 | 4.40 s | 13.0 tok/s | 91 ms |
| | **shared, 64** | 3.98 s | 14.6 tok/s | 82 ms |
| | shared, 128 | 2.36 s | 12.4 tok/s | 101 ms |

Steps of 128 tokens answer the new request sooner, but slow the running chat by over a third with the
two larger models. So the server measures (`step_size.rs`). It starts with 64 tokens and doubles the step,
up to 512, while it expects the pass to take at most 100 ms. Before a size has run, it assumes 1.2
times the time of the smaller one. If two passes in a row take longer than the limit, it goes
back and remembers how much longer they took. With that:

| Model, prompt | First token, 64 → measured size | Running chat | Longest pause |
| --- | --- | --- | --- |
| SmolLM2 360M f16, 3,612 tokens | 3.98 → 2.53 s | 14.6 → 11.5 tok/s | 82 → 108 ms |
| Qwen2.5 0.5B f16, 3,193 tokens | 3.24 → 2.01 s | 15.8 → 12.4 tok/s | 72 → 114 ms |

Llama 3.2 1B and SmolLM2 1.7B stay at 64 almost all the time. The limit is for the GPU pass alone, and a
size that proves too large has run at least twice by then, so single pauses can be somewhat longer.

SmolLM2 1.7B (q8) has room for only two contexts of 4,096 tokens on this GPU. They are enough to
run four such chats at once, at 141 tok/s in total. While each request reserved a whole context, only
two ran at once, at 83 tok/s. Llama with `--kv-tokens 4096`, a quarter of the
default pool, is as fast as with all of it (185 tok/s) and uses 0.5 GB less GPU memory.

A greedy request can give another text than it did before. Whether its prompt was cached, and
which requests ran beside it, decide which kernels compute it, and their rounding differs. One
of our chats changed at its 93rd token, where the two best logits were 20.1237 and 20.1229.

### A draft model for one or two requests

```bash
ferrum-cli serve --model SmolLM2-1.7B-Instruct --draft-model SmolLM2-135M-Instruct \
  --gpu-weights q8 --kv-cache f16 --max-seq-len 4096
```

With `--draft-model`, a small model proposes tokens that the large one checks several at a time
([docs/11](11-speculative-decoding.md)). The server does this only while one or two requests run. The GPU
reads the weights once per 4 tokens of a pass, and parallel requests already fill those places. Expected
total speed for the models above, from measured pass times with prompts of 200 tokens:

| Requests at once | Without the draft | With it, at best |
| --- | --- | --- |
| 1 | 49 tok/s | about 80 |
| 2 | 84 | about 110 |
| 3 | 118 | about 100 |
| 4 | 151 | about 105 |

With two requests, one pass of each model serves both ([docs/11](11-speculative-decoding.md) §5). When a
third arrives, or while one still has a prompt to process, they go on without the draft. Later the
draft catches up with the tokens it missed, at most 256 per request between two passes of the large
model.

Measured over HTTP on an RTX 2050, with the draft length chosen by the engine:

| SmolLM2 1.7B, q8 | Without | With the draft |
| --- | --- | --- |
| Story, 200 tokens, greedy | 49 tok/s | 62 tok/s |
| Code, 200 tokens, greedy | 49 | 89 |
| Chat about code, four turns, greedy | 46 | 75 |
| The same at temperature 0.8 | 46 | 72 |
| Prompts of 3,100 and 3,600 tokens, 200 tokens | 37, 35 | 37, 35 |
| Four requests together, total | 145 | 145 |

Two requests together, 300 tokens each, total speed:

| SmolLM2 1.7B, q8 | Without | With the draft |
| --- | --- | --- |
| Code and code, greedy | 82 tok/s | 113 tok/s |
| Code and a story, greedy | 83 | 102 |
| Story and story, greedy | 84 | 99 |
| Code and code, temperature 0.8 | 82 | 111 |
| Story and story, temperature 0.8 | 81 | 95 |

The greedy texts of one and of two requests are the same in both. The first token of the two long prompts
comes after 5.3 and 6.3 s.

* **Long prompts.** The draft has to process the prompt as well, about 1 s for 3,500 tokens. A short answer would
  end before that pays. So the draft starts only once the answer has one token for every 8 that the
  draft is behind (at once if that is 64 or fewer). It keeps its own cache of each conversation, so
  later turns start quickly. The worst case is an answer that ends just after the draft has caught up:
  with 3,100 tokens of prompt and 480 of output, decoding was 7% slower (33.4 against 36.1 tok/s).
* **Seeds.** Whether the draft is used depends on measured times and on other requests, and it changes
  how random numbers are used. A request with a `seed` and a temperature above 0 therefore runs
  without the draft, and so does one beside it.
* **Memory.** The draft's weights, and one context of KV-cache that its conversations share. For
  SmolLM2 135M this took about 0.25 GB.
* **Small models gain little.** With SmolLM2 360M as the large model, code ran at 113 instead of
  106 tok/s, and the story at 98 instead of 107.

Other details:

* **Streaming.** tiny_http collects 8 KB before it sends a chunk, which would hold back
  hundreds of tokens. The server writes the event stream to the connection itself and
  flushes every event.
* **Errors before the stream.** The response starts only after the prompt has been processed,
  so a bad request gets a real status code even when it asked for a stream.
* **Disconnects.** When writing to a streaming client fails, its event channel closes and the
  generation stops at the next token. A client that did not ask for a stream is not noticed
  until its answer is complete.
* **Stop sequences** can be split over tokens in any way. Text that may be the start of one is
  held back until it is clear whether it is.

## 3. Reusing the conversation

A chat client sends the whole conversation with every turn. The server compares the
new prompt with the tokens already in the KV-cache, keeps the rows of their common prefix and
runs the rest. `usage.prompt_tokens_details.cached_tokens` reports how many were kept.

Measured with Qwen2.5-0.5B (f16 weights, f16 KV-cache) on an RTX 2050:

| Request | Prompt | From the cache | Time (26 tokens of output) |
| --- | --- | --- | --- |
| First turn | 2,583 tokens | 3 | 2.9 s |
| Second turn | 2,624 tokens | 2,608 | 0.9 s |

Each sequence keeps its tokens after a request, so up to `--parallel` conversations stay cached while
the pool has room for them.
A new request takes the free sequence that shares the most with its prompt, if that is at least
half of what the sequence holds. Otherwise it takes the one that has been idle the longest.
Without that limit, the few tokens every chat begins with would be enough for a new
conversation to replace a long one.

### Sharing between requests

Many requests begin with the same text, such as a system prompt or a document. Before the server
processes part of a prompt, it looks for another sequence, idle or running, that has cached more of
the beginning. If there is one, the request uses the same KV-cache pages for that part
([docs/09](09-quantization-and-long-context.md) §4). The server looks again before every part, and
the oldest prompt goes first. Requests that arrive together therefore run a common beginning once:
the first processes it, and the others take it.

Four chats sent together, each with another question about the same text of 1,600 to 1,900 tokens,
40 tokens of output, f16 KV-cache:

| Model | All four done, before | Now | Last chat's first token |
| --- | --- | --- | --- |
| Qwen2.5 0.5B, f16 | 9.4 s | 2.1 s | 9.2 s → 1.4 s |
| Llama 3.2 1B, q8 | 16.6 s | 4.0 s | 15.9 s → 3.1 s |
| SmolLM2 1.7B, q8 | 29.9 s | 7.3 s | 29.4 s → 6.0 s |

The times are from before the faster products with the weights ([docs/07](07-gpu-backend.md) §6), which
halve the part for the prompt. The outputs are the same in both. The prompts also need less memory: Llama runs all four as fast
with `--kv-tokens 4096`, although they have 6,400 tokens in total.

`cached_tokens` and the response time tell a client whether someone else has recently sent the same
beginning. Do not share one server between clients that must not learn that about each other.

## 4. Failures

* **System suspend.** NVIDIA's Linux driver loses GPU memory when the system is suspended, and
  the model then returns garbage without an error ([docs/07](07-gpu-backend.md) §6). Before
  each step, the server compares the time since boot, which includes
  suspends, with the monotonic clock, which does not. After a suspend it loads the model again,
  runs the tokens so far of every request and continues. A test fakes the suspend and checks that the output
  does not change. It works on Linux only.
* **Panics.** The engine panics when the GPU fails and there is no host copy of the weights.
  The server catches it, answers the requests that were running with a 500 and builds a new
  engine for those that wait.

## 5. Security

* It listens on `127.0.0.1` unless `--host` says otherwise.
* `--api-key-env VAR` requires `Authorization: Bearer <key>`. The key comes from an environment
  variable because other users of the machine can read a process's arguments.
* **Messages cannot forge turns.** Encoding a rendered prompt as a whole would turn the text
  `<|im_end|>` inside a message into the real control token, so a user's message could end its
  turn and add a system message. `ChatTemplate::encode` makes control tokens only of the
  template's own markers. `/v1/completions` takes a raw prompt, where they do work.
* `POST` needs `Content-Type: application/json`. A web page cannot make a browser send that
  to another site without permission, so it cannot use your model behind your back.
* There is no TLS and no timeout for slow clients. Do not expose the server to the internet
  without a reverse proxy in front.
