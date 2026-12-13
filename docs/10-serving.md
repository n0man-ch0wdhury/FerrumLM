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

## 2. One engine, one thread

```text
connection thread ──Job {request, events}──▶ queue ──▶ engine thread (Server::run)
        ▲                                                   │
        └──────── Started, Text…, Finished | Failed ────────┘
```

The engine holds one sequence, so requests run one at a time, in order. Each connection has a
thread that parses the request, queues it, and writes the response. Up to `--max-queue`
requests wait. Any more get a 503 at once, which OpenAI's clients retry.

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

A chat client sends the whole conversation with every turn. `prefill_reusing` compares the
new prompt with the tokens already in the KV-cache, keeps the rows of their common prefix and
runs the rest. `usage.prompt_tokens_details.cached_tokens` reports how many were kept.

Measured with Qwen2.5-0.5B (f16 weights, f16 KV-cache) on an RTX 2050:

| Request | Prompt | From the cache | Time (26 tokens of output) |
| --- | --- | --- | --- |
| First turn | 2,566 tokens | 1 | 7.1 s |
| Second turn | 2,605 tokens | 2,592 | 1.0 s |

There is one cache, so clients that alternate between conversations lose most of this.
Keeping several conversations is what `ferrum-kv`'s page pool
([docs/09](09-quantization-and-long-context.md) §4) is meant for.

## 4. Failures

* **System suspend.** NVIDIA's Linux driver loses GPU memory when the system is suspended, and
  the model then returns garbage without an error ([docs/07](07-gpu-backend.md) §6). Before
  each prompt and each sampled token, the server compares the time since boot, which includes
  suspends, with the monotonic clock, which does not. After a suspend it loads the model again,
  runs the tokens so far and continues. A test fakes the suspend and checks that the output
  does not change. It works on Linux only.
* **Panics.** The engine panics when the GPU fails and there is no host copy of the weights.
  The server catches it, answers with a 500 and builds a new engine for the next request.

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
