# FastQwen

**English** | [한국어](README.ko.md)

**A dependency-free inference engine and OpenAI-compatible server for Qwen4-35B-A3B-FP8 on Apple Silicon GPUs.**

Written from scratch in C++/Objective-C++ with hand-written Metal kernels. The checkpoint is memory-mapped and handed to
the GPU without copying, and only FP8 weights are used. A single `fastqwen` binary (shaders embedded) runs a
llama-server-style HTTP server or an interactive terminal chat.

| M5 Pro (20-core GPU, 64 GB) | |
|---|---|
| Generation | **54–58 tok/s** (~93% of memory bandwidth) · with MTP speculative decoding ~77 tok/s for chat, ~92 tok/s for tool calls (lossless) |
| Prompt processing | **~1,100 tok/s** (8k and 32k prompts) |
| Context | 64k tokens by default (QSA sparse attention + DeltaNet keep generation speed nearly flat as the context grows) |
| Tool-calling agent loop | 30 chained calls, 30/30 correct, ~19–21 s (97% prefix-cache hits) |
| Prompt cache | Reuses the conversation after editing the last message, regenerating, switching branches, or an unrelated request in between |
| Images | Vision tower on the GPU: a 400-token image encodes in ~0.3 s, a 1024-token one (default cap) in ~1.2 s; re-sent images hit the prompt cache |
| Memory | 4.4 GB process footprint + memory-mapped weights (32 GB GPU-mapped; the 17.9 GB n-gram table is read from SSD on demand) |

## Requirements

- Apple Silicon Mac, 64 GB of unified memory recommended (32 GB of weights are GPU-mapped)
- macOS with Metal 4 (26 or later) for the fastest prompt processing (tensor-op GEMM). Older versions fall back to a Metal 3.1 path automatically.
- Xcode Command Line Tools, CMake ≥ 3.20
- 56 GB of disk for the model

## Quick start

Download the model (resumable, sizes verified):

```bash
JOBS=8 ./scripts/download.sh ./Qwen4-35B-A3B-FP8
```

Build and install (`~/.local/bin/fastqwen`):

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
```

```bash
cmake --install cpp/build --prefix ~/.local
```

Server:

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --draft mtp --port 8080
```

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

Terminal chat (interactive without `-p`; `/reset`, `/mem`, `/exit`):

```bash
fastqwen run -m Qwen4-35B-A3B-FP8 --draft mtp
```

Without `-m`, `$FASTQWEN_MODEL` is used. OpenAI-compatible clients such as Open WebUI work with `http://127.0.0.1:8080/v1` as the base URL.

## Options

| Option | Default | Description |
|---|---|---|
| `-m, --model DIR` | `$FASTQWEN_MODEL` | Model directory |
| `-c, --ctx-size N` | 65536 | Context length (tokens) |
| `-b, --batch-size N` | 4096 | Prompt processing chunk |
| `--draft none\|mtp` | none | Speculative decoding. `mtp` is recommended (the output distribution is unchanged) |
| `--draft-max N` | 3 | Draft tokens per verify step (1..6): the first from the MTP head, the rest by prompt lookup (n-gram match) |
| `--draft-p-min P` | 0 | > 0: chain the MTP head for drafts 2..N instead, while their joint probability ≥ P. Measured slower than lookup |
| `--cache-slots N` | 6 | Prompt-cache snapshots kept (~68 MB each) |
| `--cache-lanes N` | 2 | Attention-cache lanes (1..4), so that interleaved conversations do not evict each other |
| `--fp8-dense main\|all` | main | Which BF16 projections are re-quantized to block FP8 |
| `--temp / --top-k / --top-p / --presence-penalty / --seed` | 1.0 / 20 / 0.95 / 0 / random | Default sampling (requests may override) |
| `-n, --n-predict N` | -1 | Max new tokens (-1 = until the context is full) |
| `--reasoning-effort E` | high | off / low / high / xhigh |
| `--host / --port` | 127.0.0.1 / 8080 | Bind address |
| `--api-key KEY` | `$FASTQWEN_API_KEY` | Require `Authorization: Bearer KEY` (except `/health`) |
| `--alias NAME` | directory name | Model id reported by the API |
| `--no-warmup` | | Skip the warm-up pass at startup |
| `--image-max-tokens N` | 1024 | Max tokens per image (64..16384, 32×32 pixels each). Larger images are downscaled |
| `--no-image-urls` | | Accept images only as `data:` URLs (the server downloads no http(s) URLs) |
| `--no-vision` | | Do not load the vision tower |
| `--vision-backend B` | gpu | Experimental. `ane`: encode images on the Neural Engine (see [Images](#images)); `auto`: only while the engine is busy |
| `--vision-ane PATH` | DIR/vision-ane.mlpackage | Core ML vision package for `--vision-backend ane\|auto` |
| `run` only: `-p TEXT`, `-f FILE`, `-s TEXT`, `-i FILE`, `--hide-reasoning` | | One-shot prompt, prompt from a file, system prompt, attach an image to the first message (repeatable), hide the reasoning |

## API

- `POST /v1/chat/completions`
  - messages: system / developer / user / assistant / tool. With `tools`, the model answers with `tool_calls` (`finish_reason: "tool_calls"`).
  - `stream` (SSE, `stream_options.include_usage`), `temperature`, `top_p`, `top_k`, `presence_penalty`, `seed`, `stop`, `max_tokens` / `max_completion_tokens`.
  - Reasoning: `reasoning_effort` (off / low / high / xhigh; none→off, minimal→low, medium→high) or `chat_template_kwargs.enable_thinking`.
    The reasoning is returned separately in `reasoning_content` (`delta.reasoning_content` when streaming).
  - Per-request drafting: `speculative: {"n_max": N, "p_min": P}` (llama.cpp format; `draft_max` also accepted; at most the server's `--draft-max`, 0 = off).
  - Cache hits, speed and draft acceptance are reported in `usage.prompt_tokens_details.cached_tokens` and llama.cpp-style `timings`.
- `POST /v1/completions`: `prompt` as a string (special tokens recognized) or an array of token ids. No chat template.
- `GET /v1/models`, `GET /health` (503 while loading; number of waiting requests), `GET /props`, `POST /tokenize`, `POST /detokenize`.
- `GET /memory` (memory breakdown, JSON in bytes), `GET /metrics` (Prometheus: request / token / cache counters and memory gauges).
- Images: see below. Video and audio parts return 400; only `n = 1`.

## Images

Image content parts go anywhere in a message, several per message:

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,'"$(base64 -i photo.png)"'"}},
  {"type":"text","text":"What is in this picture?"}]}]}'
```

```bash
fastqwen run -m Qwen4-35B-A3B-FP8 -i photo.jpg -p "Transcribe the text in this image."
```

- Sources: `data:` URLs (base64), `http(s)://` URLs (unless `--no-image-urls`), and local paths with `run -i`.
  Also accepted: `{"type":"image","image":URL}` and Anthropic-style `{"type":"image","source":{"type":"base64",...}}`.
- Formats: whatever macOS ImageIO decodes (PNG, JPEG, HEIC, GIF, WebP, TIFF, BMP). EXIF orientation is applied.
- An image becomes one token per 32×32 pixels after resizing so that both sides are multiples of 32 (aspect ratio
  kept, 64 to `--image-max-tokens` tokens). An 800×500 image is 400 tokens.
- Encoded images are kept (up to 512 MB) and identified by content, so a conversation that re-sends its images
  reuses both the encoding and the prompt cache. A different image in the same place is never mistaken for a cached one.

### Neural Engine encoding (experimental)

On a machine that serves the model while also running other GPU work (agents, apps), the vision tower can move to
the Neural Engine. The request then encodes its images *before* it takes the engine, while the GPU keeps decoding the
running request, and the GPU never runs the vision tower. Build the Core ML package once (coremltools needs
Python ≤ 3.13), then start the server with `--vision-backend ane`:

```bash
uv venv -p 3.12 /tmp/fq-coreml && uv pip install -p /tmp/fq-coreml coremltools numpy
/tmp/fq-coreml/bin/python scripts/build_vision_ane.py Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-FP8/vision-ane.mlpackage
```

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --vision-backend ane
```

- The package holds four sizes (64, 256, 576, 1024 tokens; an image is padded to the next one). Larger images, and
  every image until the sizes are loaded, use the GPU. The first start compiles them for the Neural Engine
  (about 2 minutes for all four, in the background); later starts load them in under a second each.
- Measured (M5 Pro): a 1024-token image takes 1.9 s on the Neural Engine (1.2 s on the GPU). While it encodes, the
  running request decodes ~25% slower (shared memory bandwidth) for those 2 s; the image's request, if it had to wait,
  starts ~1.5 s sooner. Memory: +0.3 GB; the package is 850 MB.
- Accuracy: the Neural Engine computes in FP16, so its features are less exact than the GPU's (relative error 3% for
  small images, 7% at 1024 tokens). Descriptions and receipt OCR came out the same as with the GPU, but one
  borderline test answer flipped (a red circle and blue square read as "red red"). Hence experimental, default `gpu`.
- `auto` uses the Neural Engine only when a request arrives while another is generating, and the faster GPU otherwise.

## Prompt cache

In agent loops and multi-turn chats the biggest waste is reprocessing the same prefix every turn. FastQwen skips the
prefix in all of these cases:

| Situation (11k-token conversation) | Prompt time |
|---|---|
| First request | 11.2 s |
| Follow-up turn (previous conversation + generated answer + new message) | 0.5 s |
| Edit only the last message and resend | 0.7 s |
| Regenerate the same request | 0.6 s (no prompt processing) |
| Go back to an earlier branch | 0.5 s |
| Resume after an unrelated short request (e.g. a chat UI's title generation) | 0.35 s |

The model's DeltaNet layers cannot rewind their recurrent state, so the engine snapshots it at the end of each prompt
and where its last message starts (and every 8192 tokens in long prompts). The attention cache is split into two
lanes, and a request that shares no prefix with the cached conversation goes to the other lane. See the
[implementation notes](docs/implementation.md#prompt-cache-implementation) for details.

## Memory

Logged at startup and with every request; also available from `GET /memory` and `/mem` in `run` mode.

```
[fq] memory: weights 32.3 GB/32.3 GB GPU-mapped + 5.8 GB/23.7 GB CPU-mapped resident, 1.8 GB FP8 re-quantized | KV 0 KB/3.6 GB (ctx 0/65536) | states 252 MB | scratch 2.0 GB | process footprint 4.4 GB (peak 4.4 GB) | system: used 50.1 GB, file cache 12.6 GB, available 13.9 GB of 64.0 GB, pressure normal
[fq] chat: prompt 5496 (cached 5475) 127.6 tok/s | gen 40 78.7 tok/s | draft accept 84.6%, 2.35 tok/step | length | mem: footprint 4.6 GB, KV 156 MB/3.6 GB, sys used 56.2 GB/64.0 GB
```

- **weights**: the memory-mapped checkpoint shards. The GPU-mapped part (32 GB: experts, FP8 projections, vision
  tower) is made resident by Metal and counts toward system "used". Only the tensors the GPU reads are mapped for
  it; the CPU-mapped rest (n-gram table, token embeddings, the BF16 sources of the re-quantized projections) only
  occupies the file cache for the pages actually read, and the OS reclaims them under memory pressure.
- **KV**: lanes × full context are reserved, but only the positions written take real memory (~1.8 GB per lane for a full 64k context).
- **footprint**: memory owned by the process = FP8 re-quantized copies + written KV + states (recurrent states, speculative-decoding checkpoints, cache snapshots) + scratch.
- **system**: used / file cache / available as in Activity Monitor, and the memory pressure level.

**Running short of memory.** The 32 GB of GPU-mapped weights are file pages, not wired memory: when other apps take
the rest of the RAM, macOS evicts some of them, and a GPU pass that cannot bring them back fails
(`kIOGPUCommandBufferCallbackErrorOutOfMemory`). The server then resets the engine and its prompt cache (logged as
`[fq] GPU error: ...` with the memory line, counted in `/metrics` as `gpu_errors_total`), retries the request once
after 2 s if nothing was sent yet, and otherwise fails that request with 503 (an `error` event when streaming); it
keeps serving. Keep ~8 GB available beyond the model on a 64 GB Mac (Activity Monitor's memory pressure green).

**Less memory: `--expert-cache GB`.** The routed experts (32 GB of FP8 weights) are most of the model, but a token uses
8 of 256 per layer. With `--expert-cache 24` only 24 GB of them stay in memory (LRU), and the others are read from disk
when the router picks them. The output is unchanged (same kernels and weights; logits bit-identical). The first run
copies the expert weights to `~/Library/Caches/fastqwen` (33 GB, ~30 s; `--expert-cache-dir` to change, `none` to read
the model shards instead), so misses read one 3 MB record from the internal SSD even when the model is on an external
disk. Measured back to back on an M5 Pro (model on an external USB SSD, `--draft mtp`, greedy; the same 8 requests:
3 short chats, a 37k-token document question, 4 short chats again):

| | all experts in memory | `--expert-cache 24` |
|---|---|---|
| memory with the 37k-token prompt (footprint + GPU-mapped) | 39.8 GB (5.1 + 34.7) | 30.9 GB (29.2 + 1.7) |
| model load | 25 s | 0.6 s |
| prefill, 37k tokens | 36–39 s (970–1,040 tok/s) | 37 s (1,000–1,020 tok/s) |
| prefill, short prompts (40–48 tokens) | ~200 tok/s | ~55 tok/s |
| decode, short chats | 61–81 tok/s | 38–45 tok/s |
| decode after the 37k prompt | 64–68 tok/s | 39 tok/s |
| output | | identical (all 8 answers byte for byte) |

So the cache saves about 9 GB at roughly 55–65% of the decode speed; long prefills are unchanged.

Decode pays a GPU→CPU round trip at MoE layers (the CPU loads the experts the router picked, ~0.3 ms each) plus the
misses. After a warm-up about half of the layers are pinned (all their experts kept) and skip the round trip, and the
experts the next layer will likely pick are read ahead; during prefill the next layer's experts are read while the GPU
runs the current one.

## Performance

M5 Pro, defaults with `--draft mtp`.

| Prompt processing | 8k | 32k |
|---|---|---|
| Initial implementation (simdgroup float GEMM) | 407 tok/s | 413 tok/s |
| + Metal 4 tensor-op GEMM | 715 | 617 |
| + grouped per-expert MoE | 898 | 763–837 |
| + chunked DeltaNet + matrix-product attention (current) | **1,097** | **1,077** |

| Generation | tok/s |
|---|---|
| No drafting | 54–58 (4.7 GB read per token: bandwidth bound) |
| MTP + lookup, chat | ~77 |
| MTP + lookup, tool calls | ~92 |
| After a 64k context | ~52 (no drafting) |

Generation is bound by memory bandwidth, so there is little room left while keeping FP8 weights.
At 8k, prompt processing takes 0.91 ms per token: MoE 0.33, DeltaNet 0.26, attention 0.15, hyper-connections 0.15 ms.
The optimization history and measurements are in the [implementation notes](docs/implementation.md).

## Tests and benchmarks

| Script | What it checks |
|---|---|
| `tests/tiny_check.sh` | Engine logits vs the NumPy reference on small random checkpoints (`ref/tiny*`), decode and chunked prefill, 10 cases |
| `tests/server_test.py --url URL [--needle] [--vision]` | Against a running server: 6 prompt-cache situations, concurrent requests, client disconnects, invalid input, a 44k-token needle-in-a-haystack, image inputs (colors and positions, cache hits for re-sent images, two images per message) |
| `ref/vision_ref.py DIR PREFIX` | Vision-tower features of the Metal engine (`fastqwen-cpp --vision-dump IMAGE PREFIX`) vs a NumPy port of the reference |
| `bench/toolcall_bench.py --url URL` | Accuracy and turn latency of a 30-call chained tool-calling agent loop with thinking off |

```bash
tests/tiny_check.sh
```

```bash
python3 tests/server_test.py --url http://127.0.0.1:8080 --needle --vision
```

```bash
python3 bench/toolcall_bench.py --url http://127.0.0.1:8080 --runs 3 --temperature 1.0 --out bench_logs/toolcall.json
```

`tiny_check.sh` uses the Python (NumPy) in `ref/.venv`; the server test and the bench use the standard library only.
The small test checkpoints are not in the repository because of their size (only their `ref/tiny*/config.json` is).
Generate them with `ref/make_tiny.py` (pass the config's dimensions as JSON in `TINY_OVERRIDE`) and compute the
reference logits with `ref/qwen4_ref.py`; missing models are skipped.
Quality on the real model was checked with 640-token perplexity (FP8 paths 4.39–4.47, original BF16 4.42).

## Development

The same build also produces a development driver, `fastqwen-cpp`, and there is a Swift engine, `fastqwen-swift`.
They are used for logit dumps, long-context benchmarks and comparison with the CPU backend.

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -p "What is the capital of Korea?" --effort off --mtp
```

```bash
cd swift && swift build -c release
```

- After changing `metal/kernels.metal`, regenerate Swift's `Shaders.swift` with `scripts/gen_shaders.sh` (C++ embeds the source at build time).
- Debug environment variables (`FQ_PROF`, `FQ_TIMING`, `FQ_GEMM_TC=0` and others that turn individual optimized paths off) are listed in the [implementation notes](docs/implementation.md#debug-environment-variables).

## Project layout

```
cpp/src/
  fastqwen.cpp      CLI / HTTP server (serve, run)
  generate.cpp      prompt cache, generation loop, MTP + lookup speculative decoding
  metal_model.mm    Metal engine (weight mapping, forward, snapshots, cache lanes)
  model.cpp         CPU engine (reference for validation)
  chat.cpp          chat template, tool-call parsing
  vision.mm         image decoding / resizing into patches, image fetching, store of encoded images
  vision_ane.mm     vision tower on the Neural Engine (Core ML; experimental)
  http.cpp json.h   minimal HTTP server / JSON
  tokenizer.cpp     tiktoken-compatible BPE
  iopool.h          parallel reads of the n-gram table
  main.cpp          development driver (fastqwen-cpp)
metal/kernels.metal all GPU kernels (shared by C++ and Swift)
swift/              Swift + Metal engine
tests/              regression tests
bench/              tool-calling bench
ref/                NumPy references (qwen4_ref.py, vision_ref.py), test-checkpoint generator and configs
scripts/            model download, shader generation, misaligned-checkpoint helper, Core ML vision package
docs/               implementation notes
```

## Limitations

- One model (Qwen4-35B-A3B-FP8), macOS / Apple Silicon only. Text and images; no video or audio. The Swift engine is text only.
- Single-sequence engine: requests are processed one at a time (the rest wait). No batching.
- The prompt cache can only go back to snapshot positions. If the prompt changes before its last message, processing restarts from the nearest earlier snapshot.
- No low-bit quantization (FP8 only).

## License

[Apache License 2.0](LICENSE). The model weights are distributed separately by the Qwen team under their own license.
