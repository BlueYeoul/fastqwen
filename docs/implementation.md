# FastQwen implementation notes

**English** | [한국어](implementation.ko.md)

The README covers usage; this document collects the engine's internal design, the optimization history, measurements
and how it was validated. All numbers were measured on an M5 Pro (20-core GPU, 64 GB, ~295 GB/s memory bandwidth).

## Engines

| Engine | Location | Compute |
|---|---|---|
| `fastqwen` / `fastqwen-cpp` | `cpp/` | **Metal GPU** by default (Objective-C++) / for development `--backend cpu`: NEON FP8 + Accelerate (SME2) + an 18-core thread pool |
| `fastqwen-swift` | `swift/` | **Metal GPU** (same kernels, compiled as Metal 3.1 → no tensor-op GEMM) |

Both engines share one Metal kernel source, `metal/kernels.metal`. C++ embeds it as a string at build time (CMake);
Swift regenerates `Shaders.swift` with `scripts/gen_shaders.sh` (run it after changing the kernels).

## Serving

- Single-sequence engine: requests are processed one at a time, in order (the number waiting is `requests_waiting` in
  `/health`). Generation stops when the client disconnects.
- Prefix cache: see [Prompt cache implementation](#prompt-cache-implementation).
- Short chunks (≤ 64 tokens) go through the GPU-routed batched MoE kernels → short prompts: 33 tokens 73 → 132 tok/s,
  64 tokens 119 → 186 tok/s.

## Prompt cache implementation

The recurrent states of the 30 DeltaNet layers (S, conv) and the PLE conv state cannot be rewound, so the only way back
to an earlier position is a snapshot taken there (~68 MB). The attention K/V and QSA indexer caches are indexed by
position and need no copy: they stay usable as long as the cache contents before that position are unchanged.

- **Snapshot slots** (`Engine::save_snapshot(slot)` / `restore_snapshot(slot)`, `--cache-slots`, default 6): during
  prefill a snapshot is saved (a) at the end of the prompt, (b) where its last message starts (the second-to-last
  `<|im_start|>`; the chunk is split once more there), and (c) every 8192 tokens in long prompts. When the slots are
  full, the least recently used one is replaced. A snapshot is always kept a prefix of the tokens cached in its lane;
  snapshots that no longer match are dropped right before a new prompt overwrites that part of the lane.
- **Choosing what to reuse** (`Generator::prefill`): either extend the live cache (previous prompt + generated tokens)
  or restore the longest snapshot that is a prefix of the prompt. End-of-prompt snapshots also keep the last logits,
  so resending the same prompt starts generating without any forward pass.
- **Cache lanes** (`Engine::set_lane`, `--cache-lanes`, default 2): the attention caches are split into one region per
  lane (the kernels are just bound at a different buffer offset). A prompt that shares fewer than 64 tokens with every
  lane goes to the least recently used lane, so the title / tag requests a chat UI sends between turns do not evict the
  conversation. There is only one recurrent state, so switching lanes restores a snapshot of that lane.
- **Lazily committed KV**: the K/V/indexer caches are anonymous mmap regions wrapped with `newBufferWithBytesNoCopy`.
  Zero-filled pages are only committed when first written, so reserving lanes × full context costs memory only for the
  positions actually used. The process footprint at startup went from 6.0 GB (1 lane, preallocated) to 4.4 GB (2 lanes).
- Measured with `tests/server_test.py` (11k-token conversation):

  | Situation | Before (1 snapshot, 1 lane) | Now |
  |---|---|---|
  | Follow-up turn | 0.5 s (11,177 cached) | 0.5 s (11,177 cached) |
  | Edit the last message | 11 s (full recompute) | 0.7 s (11,180 cached) |
  | Regenerate the same request | 0.6 s | 0.6 s (no forward pass) |
  | Back to an earlier branch | 11 s | 0.5 s |
  | Resume after a short unrelated request | 10.8 s (13 cached) | 0.35 s (11,198 cached) |

  Greedy output through the cache is identical to computing it the first time. A full recompute uses different chunk
  boundaries, which changes the floating-point summation order, so it can occasionally pick a different token.

## Tool-calling bench details

`bench/toolcall_bench.py` runs an agent loop of **30 chained tool calls with thinking off** against an
OpenAI-compatible server (standard library only). It visits 10 cities in a chain:
`get_weather(city)` → `convert_temperature(value, "C", "F")` → `record_reading(city, temp_f)`; every call's arguments
depend on the previous result (the next city is the weather result's `next_city`). At the end the model names the
hottest city. Every call is checked against the expected sequence (name + arguments), and the mock tools execute
whatever is asked so the model can recover from a mistake.

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --draft mtp --port 8080
```

```bash
python3 bench/toolcall_bench.py --url http://127.0.0.1:8080 --runs 3 --temperature 1.0 --out bench_logs/toolcall.json
```

Options: `--cities N` (3N calls), `--runs`, `--seed`, `--temperature`, `--max-tokens` (per turn), `--draft-max N` /
`--draft-p-min P` (per-request drafting), `-q` (no per-call log), `--out` (full JSON report).
Output: PASS/FAIL, correct calls / deviations (wrong tool, arguments, JSON), turn latency (mean / p50 / max),
prefix-cache hit rate, prompt / generation tok/s, draft acceptance.

Results (measured before the prefill optimizations; 30 calls + final answer = 31 turns, final context ~2.5k tokens):

| Setting (temp 0) | Result | Total | Turn p50 | Gen tok/s | Tokens/step |
|---|---|---|---|---|---|
| No drafting | 30/30 PASS | 30.3 s | 896 ms | 57.1 | 1 |
| MTP, draft-max 1 | 30/30 PASS | 24.0 s | 687 ms | 80.3 | 1.98 |
| MTP + lookup, draft-max 2 | 30/30 PASS | 21.7 s | 625 ms | 91.5 | 2.68 |
| **MTP + lookup, draft-max 3 (default)** | 30/30 PASS | **21.2 s** | **588 ms** | **94.5** | 3.23 |
| MTP + lookup, draft-max 4 / 6 | 30/30 PASS | 22.6 / 23.6 s | 623 / 673 ms | 88.6 / 79.5 | 3.81 / 4.21 |
| MTP chained (p_min 0), draft-max 3 | 30/30 PASS | 27.8 s | 832 ms | 63.0 | 2.61 |

temp 1.0 × 3 seeds (defaults): 90/90 PASS, 24.8 s on average (27.5 s with depth 1), 87.7–92.4 tok/s.

- Greedy output is bit-identical regardless of the draft settings (1226 tokens, same answer): lossless.
- Depth-1 MTP accepts 100% of drafts on tool calls (capped at 2 tokens per step). Beyond that, prompt lookup is far
  more accurate than chaining the MTP head (tool-call formats, function / parameter names and values copied from
  earlier results repeat).
- Each turn adds only ~22–38 new prompt tokens (the previous `<|im_end|>` + the tool result); the rest is cached. About
  25–35% of the turn time is this short prefill.

After the prefill optimizations (tensor-op GEMM etc.) and the prompt-cache improvements, defaults at temp 0:
30/30 PASS, 18.9–20.7 s, 97% prefix-cache hits.

## Images (vision)

- **Preprocessing** (`vision.mm`, Qwen2-VL image processor semantics): ImageIO decodes and applies the EXIF
  orientation, then the image is resized (CoreGraphics, high-quality interpolation, on white) so that both sides are
  multiples of 32 (patch 16 × merge 2) within [64, `--image-max-tokens`] × 32² pixels, mapped to [-1, 1] and cut into
  16×16 patches. Each patch is repeated over the 2 temporal slots (3·2·16·16 = 1536 values) and the patches are ordered
  by 2×2 merge block.
- **Vision tower** (`MetalModel::encode_image`, BF16 weights, 0.9 GB, already in GPU-mapped shards): the 3D-conv patch
  embedding is a 1536 → 1152 GEMM; the learned 48×48 position grid is bilinearly interpolated (align corners) on the
  CPU; then 27 pre-LN blocks of 16-head attention with a 2D rotary embedding (frequencies 0..17 from the patch row,
  18..35 from the column) and a gelu-tanh MLP, and the merger (LayerNorm, each 2×2 block as one 4608-vector, GEMM,
  GELU, GEMM → 2048). The GEMMs are the language model's; the attention (`vis_attn`, bidirectional over the image,
  head dim 72, simdgroup 8×8 matrix products with an online softmax) and the bias / LayerNorm / rope kernels are new.
  A 400-token image (1600 patches) encodes in ~0.3 s, a 1024-token one (4096 patches) in ~1.2 s (the
  attention is quadratic in patches).
- **Image tokens in the prompt**: an image part renders as `<|vision_start|><|image_pad|><|vision_end|>` and the pad
  is expanded to one token per merged patch. Those tokens carry *virtual ids* ≥ vocab size, `[base, base + n)`, with
  the base derived from the image's content hash (`ImageStore`). The prefix cache therefore compares images like
  text: a re-sent image matches, a different one does not. The engine maps virtual ids back to `<|image_pad|>` for the
  n-gram embedding (PLE) and the MTP head, and replaces their token embeddings with the vision features
  (`embed_override`). Prompt-lookup drafting never proposes them.
- **Interleaved M-RoPE**: each cache position has (T, H, W) rope positions (`ropeBuf_`, 3 × uint32 per position and
  lane). Text is (p, p, p); image token k of a w-wide grid starting where text position s would be is
  (s, s + k / w, s + k % w); the text after it continues at max + 1. Of the 32 rotary frequencies, j % 3 == 1
  (j < 33) uses H, j % 3 == 2 (j < 30) uses W and the rest T (`mrope_section` [11, 11, 10]). The attention, the QSA
  indexer and its compressed keys (position of the group's first token) and the MTP layer all read the same buffer.
  For text-only prompts the result is identical to 1D RoPE.
- **Store**: encodings are cached by content hash up to 512 MB (LRU, never evicting an image of the current request),
  so a conversation that re-sends its images skips both the vision tower and the prefill of the image tokens.

### Neural Engine backend (experimental, `--vision-backend ane|auto`)

Goal: take the vision tower off the GPU on a machine that also runs other GPU work, and let a request encode its
images while the engine is still decoding the previous one. It is not faster than the GPU.

- **Package** (`scripts/build_vision_ane.py`): the same graph written with coremltools' MIL builder from the
  safetensors (no PyTorch, no model-repository code), FP16, static shapes. One function per bucket (64 / 256 / 576 /
  1024 tokens = 256 .. 4096 patches) in one multi-function package sharing the weights; an image is padded to the
  next bucket and the padding is masked (-1e4) out of the attention. Inputs computed on the CPU, as for the Metal
  path: patches, the interpolated position grid, rope cos / sin, the mask.
- **FP16 on the ANE**: the residual stream reaches ~1e4, so its square overflows FP16 in LayerNorm; the graph
  normalizes x / 64 instead (same result, epsilon scaled). The attention is split into query blocks of 512 rows:
  4096 patches take 4.6 s as one softmax and 1.75 s in blocks. Variants that should have mattered did not: folding
  rotate_half into extra projections instead of slicing, and query blocks of 256 or 512, compile to bit-identical
  results at the same speed; blocks of 1024 are 2× slower.
- **Placement** (`MLComputePlan`): every op on the ANE (CPU and ANE are the only supported devices), CPU idle. Cost
  by op: linear 36%, softmax 23%, matmul 15%, add 13%, slice 6%.
- **Runtime** (`vision_ane.mm`): the package is compiled once to a sibling `.mlmodelc` (rebuilt when the package is
  newer); each bucket is an `MLModel` with `functionName` and `CPUAndNeuralEngine`, loaded in a background thread at
  startup. The first load compiles for the ANE (10 / 17 / 32 / 54 s for the four
  buckets); macOS caches the result and later loads take 0.2 s. Predictions are serialized. The compiled model lives
  in `~/Library/Caches/fastqwen/`, not next to the package: Core ML refuses `functionName` for a multi-function model
  loaded from an exFAT volume (same bytes load fine from APFS).
- **Server**: after a request's images are decoded, and before it waits for the engine lock, images not in the store
  are encoded on the ANE (`encode_ahead`); with `auto` only if the engine is busy at that moment. The features are
  added to the store under the lock, as for the GPU path. `ImageStore` is internally locked for the look-ahead
  check. Images over the largest bucket, buckets not loaded yet, and ANE errors fall back to the GPU.
- **Accuracy** (vs the Metal encoder, which matches the float64 reference): 448 patches rel 4e-2, median cosine 0.999,
  minimum 0.975 (low-norm tokens); 4096 patches rel 7e-2, median 0.9987, minimum 0.906. Variants that did not help:
  LayerNorm on x/16 or x/256 (worse), LayerNorm and softmax spelled out as elementwise ops, softmax normalized after
  the PV product. End to end (greedy): image descriptions and receipt OCR match the GPU's (one word differed), but the
  red-circle / blue-square test reads "red red". The GPU server fed the ANE features gives the same answer, so it is
  the features' precision, not the server path.
- **Concurrency** (request A decoding 900 tokens, request B with a new 1024-token image sent 3 s in): with
  `gpu`, B waits, then encodes (1.25 s) and prefills: first token 2.55 s after A ends. With `ane`, B encodes on the
  ANE (1.9 s) while A decodes at 45–50 instead of ~65 tok/s for those 2 s; B's first token comes 1.0–1.4 s after A
  ends. Steady-state system memory with the four buckets loaded: +0.2–0.4 GB.
- **Core AI** (macOS 27, `coreai-core`): the first attempt (standard layout, `batch_matmul` projections,
  `reduce_mean` LayerNorm) compiled with `--preferred-compute neural-engine` to **zero** Neural Engine regions (the
  preference is only a hint; part of the graph computed in FP32 via `reduce_mean`'s casts) and ran on the GPU: 0.27 s
  for 4096 patches, decoding stalled. Re-authored per apple/coreai-models' Neural Engine rules (BC1S `[1, C, 1, S]`
  layout, 1×1 `conv2d` projections, LayerNorm statistics as 1×1 convs, rotate_half folded into the weights, softmax
  over the key axis, FP16 constants only) it compiles to a Neural Engine region (inside the MPSGraph delegate's
  bundle; the delegate's name does not mean GPU) and runs at the Core ML speed (0.089 s vs 0.085 s for 540 patches),
  with the same error (rel 3.3% vs 3.0%). So it offers nothing over Core ML here.
- **Where the ANE error comes from**: per block, ANE vs GPU on the same graph differ by 0.6% without the attention and
  1% with it; GELU as a sigmoid and a spelled-out softmax do not change that. It compounds over 27 blocks. The LayerNorm
  pre-scale matters on FP16 GPUs, not on the ANE: a fixed x / 64 loses the small values of the early blocks
  (residual ≤ 25 until block 8, ~700 from block 9, ~11000 after block 26); per-LayerNorm power-of-two scales with
  inputs up to ~64 bring the Core AI GPU run from rel 0.53 to 5e-3, while the ANE stays at 3%.

## Development driver

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -p "What is the capital of Korea?" --effort off
```

```bash
swift/.build/release/fastqwen-swift -m Qwen4-35B-A3B-FP8 -p "What is the capital of Korea?" --fp8-dense main
```

Main options (both engines):
- `--effort off|low|high|xhigh` reasoning effort (system line of the chat template), `--system`, `--raw`
- `--temp 1.0 --top-k 20 --top-p 0.95 --presence 0 --seed N` (`--temp 0` = greedy)
- `--fp8-dense none|main|all`: re-quantize BF16 weights to 128×128 block FP8 at load time
- `--mtp` speculative decoding with the MTP head (Metal; same output distribution, bit-identical greedy output)
- `--bench N` decode speed, `--test-ids a,b,c --dump f.bin [--prefill]` logit dump (validation)
- `--ctx N` (Metal KV capacity, default 16384; e.g. `--ctx 70000` for a 64k context), `--chunk N` (prefill chunk, default 4096)
- `-f FILE` prompt from a file, `--prompt-tokens N` repeat / truncate the prompt to N tokens (long-context benchmarks), `--report N` print speed every N tokens
- C++: `--backend metal|cpu`, `--threads N`; Swift: `--tokenize FILE`

Long-context benchmark example:

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -f some.txt --raw --prompt-tokens 65536 --ctx 70000 --bench 1024 --report 8192 --fp8-dense main
```

## Model architecture summary

40 layers (30 DeltaNet + 10 full attention, every 4th), hidden 2048, 4 hyper-connection streams,
MoE (top-8 + shared expert, FP8 E4M3 with 128×128 block scales), QSA indexer (top-512 grouped sparse attention),
PLE (n-gram hash embeddings) in layer 1, vocabulary 248,320.

## Design for speed

**Hardware**
- Decode is memory-bandwidth bound → weights are used straight from mmap (zero copies), shared with Metal through
  `bytesNoCopy` buffers in unified memory.
- GPU GEMV: one simdgroup per row, uint4 (16 B) vector loads, up to T = 4 tokens at once → ~294 GB/s on lm_head (near peak).
- Prefill: the GPU runs GEMMs with Metal 4 tensor ops (`matmul2d`, the Neural Accelerators in the M5 GPU cores; `gemm_tc`).
  Tiles are 32×64 with K steps of 64; inputs are staged in threadgroup memory as half, accumulation is float.
  On the same GEMM sizes the previous `simdgroup_matrix` float kernel reaches 4.2 TFLOPS, the tensor ops ~12 TFLOPS.
  Without Metal 4, or when R % 32 ≠ 0 / K % 8 ≠ 0, it falls back to `gemm_w`; `FQ_GEMM_TC=0` turns it off.
  The CPU backend dequantizes FP8 → f32 slabs and calls Accelerate sgemm (uses SME2).
  - MoE prefill takes three grouped dispatches (`moe_gu_tc` → `moe_dn_tc` → `moe_combine`; `FQ_MOE_GROUPED=0` turns it off).
    All tokens of the chunk are sorted by expert; per tile (≤ 32 rows, one expert) one kernel does gate/up/SiLU and one
    does down. Results are summed in each token's slot order, keeping it deterministic. The intermediate buffers reuse
    the PLE scratch (idle during the MoE stage), so there is no extra memory. When the down output does not fit, down
    runs in several passes (2 for a 4096-token chunk). The previous approach issued 6 dispatches per expert, ~1500 per layer.
  - The DeltaNet recurrence runs in a 16-token chunked form during prefill (`dn_chunk16`; `FQ_DN_CHUNK=0` → the
    previous sequential kernel). Within a chunk, products with the state S use `simdgroup_matrix` (float), and the
    (I + A)⁻¹ triangular system is solved by per-lane forward substitution. S stays in registers; each head's columns
    are split into 4 blocks, 128 threadgroups in total. The gated RMSNorm is a separate kernel (`dn_norm_gate`).
    Same error level as the sequential kernel (tiny 6.8e-5); the recurrence went from 0.096 to 0.062 ms/token.
    k/q are read straight from the qkv buffer and their normalization is applied to the products. 32-token chunks
    halve the number of chunks, but the per-lane triangular solve and the Gram matrices grow with L², so they are
    slower (DeltaNet 0.256 → 0.343 ms/token, 8k 1110 → 1013 tok/s).
  - GQA attention prefill uses `attn_gqa_mma` (`FQ_ATTN_MMA=0` turns it off). One threadgroup handles the 8 query
    heads sharing a kv head. For every block of 32 keys, Q·Kᵀ (float q × half k) and P·V are 8×8 matrix products;
    softmax is online per block. The previous kernel did a `simd_sum` and an `exp` per key. Attention kernels went
    from 0.28 to 0.09 ms/token.
  - Measured (`--fp8-dense main`, with free memory):

    | Prompt | Start (simdgroup float) | + tensor-op GEMM | + grouped MoE | + chunked DeltaNet + matrix attention |
    |---|---|---|---|---|
    | 8k | 407 tok/s | 715 | 898 | **1,097 tok/s** |
    | 32k | 413 tok/s | 617 | 763–837 | **1,077 tok/s** |

    0.91 ms per token at 8k: MoE 0.33 / DeltaNet 0.26 (projections 0.20 + recurrence 0.06) / attention 0.15 / HC 0.15
    (wall time per stage from `FQ_PROF=prefill`; `FQ_ATTN_SKIP=1|2|4` skips QSA scoring / selection / attention to
    time them). Tool-calling bench (temperature 0): 30/30, 18.9 s (previously 21.2 s).
  - Precision: the half inputs make the logits differ slightly from the float GEMM, but the difference (KL 5e-3) is the
    same size as prefill vs decode within the float path (KL 3.7e-3). 640-token perplexity: float GEMM 4.470, tensor
    ops 4.387, original BF16 4.420. All tiny references agree on argmax 100%; in tiny2 FP8-main one near-tie in
    routing flips and later positions differ by 7e-2.
- One decoded token = one Metal command buffer (MoE routing included, on the GPU; no CPU synchronization). Encoding takes 0.16 ms.
- CPU: 16 KB page-aligned mmap, spinning thread pool (18 performance / efficiency cores), NEON multi-token dot products.

**Model**
- A3B MoE: only the 8 active experts are read. Decode fuses gate + up + SiLU into one kernel; down computes the weighted
  sum of the 8 experts in one kernel.
- DeltaNet: the 128×128 state is updated in registers / threadgroup memory (the recurrence in one pass), rolling conv state.
- QSA: compressed keys per 4-token group + a threshold search select the top 512 → attention cost stays fixed at long context.
- Hyper-connection mix / inject, RMSNorm etc. are fused kernels.

**Streaming the n-gram table from SSD** (PLE, 17.9 GB, read by the CPU through mmap)
- The table is never loaded as a whole. Only the pages read enter the file cache, and the OS evicts them again under
  memory pressure.
- Each token reads 16 random locations (128 B each). Waiting for missing pages one after another on a single thread
  adds up the SSD round trips, so 32 I/O threads (`iopool.h`) read the rows concurrently. During generation, mincore
  first checks whether the pages are in memory; if they all are, the calling thread reads them directly.
- During prefill, the rows needed by chunk i+1 are read in the background while the GPU processes chunk i (`Engine::prefetch`).
- Measured (32k prompt, unseen random-word text on every run → cold, `FQ_PLE_STAT=1`):

  | n-gram reads | Prefill | n-gram wait | Major faults |
  |---|---|---|---|
  | Sequential (old, `FQ_PLE_IO=0 FQ_NO_PREFETCH=1`) | 195.2 tok/s (168 s) | 88.3 s | 351,506 |
  | 32 parallel | 347.2 tok/s (94 s) | 15.0 s | 338,130 |
  | Parallel + prefetch of the next chunk (default) | 412.6 tok/s (79 s) | 3.1 s | 46,170 |
  | Same text again (warm) | 415.9 tok/s (79 s) | 3.6 s | 54,317 |

  Cold is almost as fast as warm, and the greedy output matches the sequential version. `FQ_PLE_IO=N` sets the number
  of I/O threads (0 = sequential).

**FP8**
- E4M3 → fp16 bit trick: `h = (b&0x7F)<<7 | (b&0x80)<<8` is exactly `value·2⁻⁸` (subnormals included). The 2⁸ is folded
  into the block scale → dequantization is two shifts and one multiply.
- `--fp8-dense main|all`: the checkpoint's BF16 projections (attention / DeltaNet / shared expert etc.) are
  re-quantized to block FP8 (amax/448, round to nearest even). Bytes read per token: ~5.6 GB → ~3.3 GB. The GPU
  quantizer is bit-identical to the CPU one (compiled with safe math).

## MTP speculative decoding (`--mtp`)

The checkpoint's `mtp.*` head (0.9 GB: fc_embedding / fc_hidden + one full-attention MoE layer + its own
hyper-connection mixer) is the draft model. There is no reference implementation, so the structure was inferred from
the weight shapes; the main model verifies every draft, so the output is always lossless.
- MTP input (position i): the main model's final 4-stream H_i (per-stream RMSNorm, (1+w)) → `fc_hidden`, plus the
  embedding of the next token x_{i+1} (RMSNorm) → `fc_embedding`, summed → MTP layer → mixer → shared lm_head ⇒
  predicts x_{i+2}. Using w instead of (1+w) gives 0% accuracy, which confirmed the normalization convention. The MTP
  layer has its own KV / indexer caches.
- Loop (depth 1): draft d → the main model processes [c, d] at once (T = 2) → if the main model's sample s1 == d the
  draft is accepted (+ bonus token s2), otherwise rolled back. Acceptance compares against the token the main model
  sampled at that position, so the sampling distribution is preserved exactly.
- Rollback: the DeltaNet, conv and PLE conv states are checkpointed inside the kernels right after the first token
  (`dn_recurrent_reg` / `dn_conv` / `ple_conv`); a rejection only swaps buffers. KV / indexer caches are positional
  and recover by being overwritten.
- GPU paths for T = 2..4: multi-token `router_topk` / `moe_gate_up` / `moe_down` and multi-token fused hyper-connections
  (`hc_down` / `hc_up_mix`, grid y = token) → the verify forward needs no CPU synchronization either.
- Validation: on the real model, greedy 256 tokens with and without `--mtp` are **identical** for 3 prompts
  (English / Korean / code), in both C++ and Swift (Swift == C++). Rollback paths were checked on tiny models with
  oracle drafts (100% acceptance), mixed accept / reject and small prefill chunks. `FQ_MTP_EVAL=1` prints
  teacher-forced draft accuracy.

| Real model, greedy 256 tokens | Plain | `--mtp` | Acceptance | Tokens/step |
|---|---|---|---|---|
| C++ `--fp8-dense main` | 59.7 tok/s | **76.0 tok/s** | 79.6% | 1.80 |
| C++ `--fp8-dense all` | 61.7 tok/s | **78.6 tok/s** | 80.9% | 1.82 |
| Swift `--fp8-dense main` | 59.3 tok/s | **75.0 tok/s** | 79.6% | 1.80 |

Acceptance is 74–96% depending on the prompt (highest for code), ~51% when sampling at temp 1.0.
Step cost: draft 2.8 ms + verify (T = 2) ~21 ms (a 1-token forward is 16.6 ms; most of the rest is reading the second
token's 8 experts).

### Multi-token drafts (`--draft-max`, default 3)

- The verify pass checkpoints the recurrent states (DeltaNet S and conv, PLE conv) after every step (`dn_conv` /
  `dn_recurrent_reg` / `ple_conv` record steps ck..T-2). If only a of k drafts are accepted, checkpoint a is restored
  by a GPU copy at the start of the next GPU pass (no CPU synchronization). For every T (2..7) and every acceptance
  count, the logits after rollback are bit-identical to single-token decoding.
- Draft 1 = MTP head, drafts 2..k = prompt lookup: the continuation after the most recent earlier occurrence of the last
  4/3/2-gram of the cached tokens + (cur, d1).
- Chaining the MTP head on its own output (its output hc state as the next row's hidden) is implemented too
  (`--draft-p-min > 0`), but with teacher-forced accuracy of d1 85%, d2|d1 45–53%, d3|d1d2 27–32% it does not pay for
  the verify cost (~4 ms per row), so lookup is the default.
- **Bit-exactness fix**: the flash-decoding split count of the attention was derived from the whole chunk (pos0 + T),
  so a row inside a verify chunk could use a different summation order than single-token decoding (greedy tokens
  occasionally changed near multiples of 64). Now each row derives its split count from its own number of keys
  (`split_count`; unused splits write empty partials). Verify chunks ≤ 7 tokens use per-token kernels on every path
  (GEMV, fused HC ≤ 8, batched MoE), bit-identical to single-token decoding.
- General chat (4 prompts, greedy): none 57.9 / depth 1 76.9 / depth 2 78.7 / depth 3 77.4 / depth 4 73.4 tok/s, all outputs identical.

## Expert cache (`--expert-cache GB`)

The routed experts are not mapped for the GPU. Their weights (gate, up, down: 3 x 1 MB FP8 per expert) live in a pool of
fixed slots (anonymous memory in ~1 GB no-copy buffers, committed as slots fill); their block scales (768 B per expert,
8 MB in all) stay in memory. Each layer's expert pointer table and the expert `Lin`s point into the pool.

- **Decode / small chunks** (GPU routing, `moeDecode`): after `router_topk` the command buffer signals an `MTLSharedEvent`
  and waits on it; the CPU (in `wait()` → `xcServe`) reads the picked ids, loads the missing experts, rewrites the
  table entries and signals back. One round trip per MoE layer, the main cost of the mode: ~130 us in a
  microbenchmark, ~300 us inside a decode step (with every expert resident, 40 syncs per step cost 31.7 ms against
  17.9 ms with 2). A GPU kernel spinning on a CPU-written flag does not work (neither side sees the other's writes
  inside a command buffer); a GPU-written memory flag is no faster than the event; an `MTLResidencySet` (on the queue
  or on each command buffer) instead of per-encoder `useResources` was much slower.
- **Next-layer prediction**: at each sync the GPU has also applied the next layer's router to this layer's MoE input
  (`xcPredictEnc`, `bIdsP`); after signalling back, the CPU starts reading those experts in the background
  (`xcPrefetchIds`). It halves the blocking loads of decode (`FQ_XC_NO_PREDICT=1` turns it off).
- **Pinned layers**: after a warm-up of 4096 decode MoE calls the layers with the most misses are pinned: all 256
  of their experts are kept (filled in the background, 12 per sync) and never evicted, and once complete their MoE runs
  without the round trip. As many layers as leave half a layer's experts per other layer to the LRU part
  (18–19 of 41 with 24 GB; `FQ_XC_PIN=N` sets the count). Simulated on routing traces, ranking by misses beat
  first/evenly spaced/random layers; distinct experts per layer in decode are 219–253 of 256, so pinning trades a
  few more misses in the other layers for ~45% fewer syncs.
- **Prefill** (CPU routing, `moePrefill`): the chunk's experts are loaded before the layer's kernels are encoded, and
  all experts of the next layer are read in the background (`xcPrefetch`, own thread pool) while the GPU runs this
  one; on the internal SSD that hides the reads behind the compute.
- **Eviction**: LRU for decode-sized calls; for prefill calls the most recently used go first, since a layer-by-layer
  sweep over all experts larger than the pool would make LRU miss every time. Simulated on routing traces, LRU beat
  LFU and decayed-frequency variants for decode.
- **Expert file**: on first use the expert weights are copied into `experts-<hash>.bin` (slot-sized records, main
  layers + MTP layer, 33 GB) in `--expert-cache-dir` (default `~/Library/Caches/fastqwen`); misses read it with
  `F_NOCACHE`, three 1 MB reads in parallel. Measured: internal SSD 5 GB/s single-threaded, 13.5 GB/s with 3+ reads in
  flight; the external USB SSD 0.9 GB/s, which made both decode misses and prefill reloads read-bound.
- Routing statistics behind the design (`FQ_EXPERT_LOG`, 37k-token prompt + 1.7k decoded tokens): a 37k prompt uses
  99.3% of the experts; one answer 53–73%; pruning the 10% least used would change 13–49% of (token, layer) routings,
  so dropping experts is not an option; an LRU pool of 24 GB hits 98–99% of decode lookups.

## Validation

- `ref/qwen4_ref.py`: full-sequence NumPy reference (`FP8_DENSE=main|all` emulates the FP8 re-quantization).
- `ref/make_tiny.py`: small random checkpoints with the same layout (`ref/tiny`; `ref/tiny2` = head dim 128 and
  shared = routed intermediate size, to exercise the fused paths; `ref/bench4` = real dimensions, 4 layers).
- `ref/tiny3` = head_dim 256, GQA 8 (the real attention shape). `scripts/misalign.py` makes copies whose tensors are
  only 8-byte aligned like the released checkpoint (`tiny2m`, `tiny3m`).
- 65,536-position long context: Metal (C++ / Swift) vs the CPU engine, median relative error 2.6e-6, argmax 100%
  (local differences only at 4 near-ties in the QSA top-k).
- Real model: C++ Metal / Swift / C++ CPU logits agree to relative error ≤ 3.2e-5, argmax 100%.
- Determinism: the same input gives bit-identical output on every run. (Fixed by making the re-quantized buffers of
  `--fp8-dense main/all` resident with `useResources`: the shared-expert weights, reached only through the expert
  pointer table, were not resident and made long decodes nondeterministic.) Compared with the CPU engine over a
  95-token decode: max rel 5.9e-5 with the fused paths off (`FQ_NOFUSE`); with them on, a near-tie in routing flips at
  one position and later positions differ (argmax 98.9%), at the level of numerical noise.
- `ref/compare.py ref.npy engine.bin`: over 120 tokens both engines reach max rel ≈ 2e-4 and argmax 100% for decode,
  chunked prefill and FP8-dense.
- Tokenizer: identical to tiktoken on 3 files (including one of 3,493 tokens).
- Vision tower: `ref/vision_ref.py` (NumPy port of `Qwen4MoeVisionModel`, float64) vs the Metal encoder on the real
  weights: relative error 1.0e-3 / 1.5e-3 (112 and 418 tokens), minimum per-token cosine 0.99992. End to end the model
  reads text in images exactly (receipt OCR) and gets left / right and colors right (`tests/server_test.py --vision`).

## Benchmarks (ref/bench4: real dimensions, 4 layers)

These were measured early in development. For current prefill numbers see the table in [Design for speed](#design-for-speed).

| Decode tok/s | Original BF16 | `--fp8-dense main` | `--fp8-dense all` |
|---|---|---|---|
| C++ Metal (default) | 167 | 270 | 280 |
| Swift Metal | 164 | 262 | 270 |
| C++ CPU (`--backend cpu`) | 115 | 144 | 147 |

Prefill (~400 tokens): Metal ≈ 1150 tok/s (BF16) / 1450 tok/s (FP8), CPU ≈ 860–890 tok/s.

40-layer decode GPU time (`FQ_BENCH_LAYERS=40`, per layer): BF16 455 µs, main 335 µs, all 305 µs.
→ estimate for the real 40-layer model ≈ 13.4 ms + lm_head 1.7 ms ≈ **66 tok/s (main) / 72 tok/s (all)**.

### Decode limit on the real model

GPU time per decoded token 15.9 ms (`FQ_TIMING=1`), bytes read per token ≈ 3.68 GB (dense, main) + 1.0 GB (8 experts)
⇒ **≈ 295 GB/s: the memory bandwidth limit**. Going faster requires reading fewer bytes (`--fp8-dense all`, MTP).

### Real model, 64k context (65,536-token prompt + 1024 decoded; measured before the prefill optimizations)

| | Prefill | Decode after 64k |
|---|---|---|
| C++ `--fp8-dense none` | 371 tok/s (177 s) | 39.9 tok/s |
| C++ `--fp8-dense main` | 275 tok/s (238 s, first run: cold pages on an external disk) | 52.5 tok/s |
| Swift `--fp8-dense main` | 365 tok/s (180 s) | 51.8 tok/s |

Generating 64k tokens (C++ main, no MTP, 36-token prompt, measured every 8192 tokens; stopped at 57k):

| Generated so far (context) | Interval tok/s | Average tok/s |
|---|---|---|
| 8k | 43.3 | 43.3 |
| 16k | 45.2 | 44.2 |
| 24k | 51.3 | 46.4 |
| 32k | 55.2 | 48.3 |
| 40k | 57.6 | 49.9 |
| 49k | 57.2 | 51.0 |
| 57k | 56.8 | 51.8 |

The slower early intervals were system load / thermals; speed stays nearly constant as the context grows (the 30
DeltaNet layers have a fixed-size state, and the 10 full-attention layers attend only to the QSA top-k tokens).

### Long context (Metal)

- **Parallel QSA scoring** (`qsa_score`): (group block × query) grid, query heads in threadgroup memory. Sub-batches of
  1024 queries keep the score buffer size fixed.
- **Radix top-k** (`qsa_select`): 4 passes of 8-bit histograms + simdgroup prefix scan (replacing 32 rounds of binary
  search); ties go to the lower index.
- **GQA-shared attention** (`attn_gqa`): (t, kv head, split) threadgroups; each 16-token K/V tile is loaded once and
  shared by the 8 query heads.
- **Flash-decoding split**: during decode the ~2k selected keys are split over up to 32 threadgroups and merged by `attn_combine`.
- RoPE uses `precise::sin/cos` (avoids fast-math range-reduction error at positions of 64k+).
- Default prefill chunk 4096 (more reuse of the MoE expert weights).
- The released checkpoint's tensors are only 8-byte aligned → weight vectors are loaded as two 8-byte halves (no speed
  difference). The shards are wrapped whole while loading; after the FP8 re-quantization `compactWeights` rewraps only the
  tensors the GPU still reads as page-aligned views of the same mappings (156 views, 34.7 GB instead of 41 GB),
  repoints the weights and expert pointer tables at them and `madvise`s the dead BF16 sources away. The n-gram table
  (20 GB) and the token embeddings (BF16, 1 GB: the rows of each pass are copied into a small staging buffer on the
  CPU) are never mapped for the GPU.

### Decode optimizations (Metal)

- **Fused hyper-connections**: RMSNorm folded into the GEMVs by linearity (`hc_down`: norm + down + inject + SiLU,
  `hc_up_mix`: up + sigmoid + mix): 6 dispatches → 2.
- **Shared expert as routed slot K**: the FP8 shared expert is the 9th expert in the pointer table → `moe_gate_up` /
  `moe_down` handle all 9 at once.
- **Register-resident DeltaNet recurrence** (`dn_recurrent_reg`): 1024 threads per head, the state read and written once
  per call, q/k L2 norm built in.
- **Split-K GEMV**: projections with few output rows (router, HC down, k/v, shared) use one threadgroup per row.
- **Concurrent dispatch**: projections that read the same input (q/k/v/idx, qkv/z/b/a, router / shared gate) overlap
  without barriers.
- The `moe_down` pointer table is cached in threadgroup memory; the router top-k is a simdgroup reduction.

## Debug environment variables

| Variable | Effect |
|---|---|
| `FQ_TIMING=1` | Decode wall / encode / GPU time (+ expert loads and syncs with `--expert-cache`) |
| `FQ_PROF=1` | GPU time per stage |
| `FQ_PROF=prefill` | Wall time per prefill stage, per token |
| `FQ_BENCH_LAYERS=N [FQ_BENCH_ONLY=hc\|dn\|moe\|...]` | At exit, GPU time of N decode layers (or of one stage only) |
| `FQ_NOFUSE=1`, `FQ_FUSE_OFF=hc,slot,dn,gqa`, `FQ_SERIAL=1` | Turn off all / single fused decode paths; serial instead of concurrent dispatch |
| `FQ_GEMM_TC=0`, `FQ_MOE_GROUPED=0`, `FQ_DN_CHUNK=0`, `FQ_ATTN_MMA=0` | Turn off one prefill optimization each (tensor-op GEMM, grouped MoE, chunked DeltaNet, matrix attention) |
| `FQ_ATTN_SKIP=1\|2\|4` | Skip QSA scoring / selection / attention (timing only; output is wrong) |
| `FQ_METAL3=1` | Compile the kernels as Metal 3.1 (no tensor ops) |
| `FQ_LOGIT_MB=N` | Cap of the all-logits buffer used by `--dump` (default 64) |
| `FQ_PLE_IO=N`, `FQ_NO_PREFETCH=1`, `FQ_PLE_STAT=1` | n-gram table: I/O threads (0 = sequential), no prefetch, read statistics |
| `FQ_MTP_EVAL=1` | Teacher-forced MTP draft accuracy |
| `FQ_EXPERT_LOG=FILE` | Append every CPU-routed MoE call's picks (layer, T, ids, weights); with `FQ_MOE_DEC_T=0` all calls |
| `FQ_XC_PRELOAD=1` | `--expert-cache`: fill the pool at load (layer by layer, as far as it holds) |
| `FQ_XC_PIN=N` | `--expert-cache`: number of pinned (sync-free) layers instead of the automatic choice; 0 = none |
| `FQ_XC_NO_PREDICT=1` | `--expert-cache`: no next-layer prediction prefetch in decode |
| `FQ_NO_COMPACT=1` | Keep the whole shards as GPU views (no `compactWeights`), for comparing memory |
| `FQ_FAIL_GPU=N[,M...]` | Fail the N-th (M-th, ...) GPU command buffer waited for, to exercise the GPU-error recovery |
