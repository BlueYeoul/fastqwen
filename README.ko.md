# FastQwen

[English](README.md) | **한국어**

**Qwen4-35B-A3B-FP8을 Apple Silicon GPU에서 돌리는 의존성 없는 추론 엔진 + OpenAI 호환 서버.**

C++/Objective-C++와 Metal 커널로 처음부터 작성했다. 체크포인트를 mmap 그대로 GPU에 매핑하고(복사 없음), FP8 가중치만 쓴다.
`fastqwen` 바이너리 하나(셰이더 임베드)로 llama-server처럼 서버를 띄우거나 터미널에서 채팅할 수 있다.

| M5 Pro (GPU 20코어, 64 GB) | |
|---|---|
| 생성 | **54–58 tok/s** (메모리 대역폭의 약 93%) · MTP 추측 디코딩으로 일반 대화 ~77 tok/s, 툴 호출 ~92 tok/s (무손실) |
| 프롬프트 처리 | **약 1 100 tok/s** (8k·32k 프롬프트) |
| 컨텍스트 | 기본 64k 토큰 (QSA 희소 어텐션 + DeltaNet이라 길어져도 생성 속도 거의 일정) |
| 툴 호출 에이전트 루프 | 30회 연속 호출 30/30 정답, 약 19–21 s (프리픽스 캐시 적중 97%) |
| 프롬프트 캐시 | 마지막 메시지 수정·재생성·분기 전환·중간에 끼어든 다른 요청 뒤에도 대화 캐시 재사용 |
| 이미지 | GPU 비전 타워: 400토큰 이미지 인코딩 약 0.3 s, 1024토큰(기본 상한) 약 1.2 s, 다시 보낸 이미지는 프롬프트 캐시 적중 |
| 메모리 | 프로세스 4.4 GB + mmap 가중치(GPU 32 GB, n-gram 테이블 17.9 GB는 SSD에서 필요한 부분만 읽음) |

## 요구 사항

- Apple Silicon Mac, 통합 메모리 64 GB 권장 (GPU에 매핑되는 가중치가 32 GB)
- Metal 4를 지원하는 macOS(26 이상)에서 프리필이 가장 빠르다(텐서 연산 GEMM). 이전 버전은 자동으로 Metal 3.1 경로를 쓴다.
- Xcode Command Line Tools, CMake ≥ 3.20
- 디스크 56 GB (모델)

## 빠른 시작

모델 받기 (재개 가능, 크기 검증):

```bash
JOBS=8 ./scripts/download.sh ./Qwen4-35B-A3B-FP8
```

빌드와 설치 (`~/.local/bin/fastqwen`):

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
```

```bash
cmake --install cpp/build --prefix ~/.local
```

서버:

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --draft mtp --port 8080
```

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"안녕!"}],"stream":true}'
```

터미널 채팅 (`-p` 없으면 대화형; `/reset`, `/mem`, `/exit`):

```bash
fastqwen run -m Qwen4-35B-A3B-FP8 --draft mtp
```

`-m`을 생략하면 `$FASTQWEN_MODEL`을 쓴다. Open WebUI 같은 OpenAI 호환 클라이언트는 `http://127.0.0.1:8080/v1`을 base URL로 지정하면 된다.

## 옵션

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `-m, --model DIR` | `$FASTQWEN_MODEL` | 모델 디렉토리 |
| `-c, --ctx-size N` | 65536 | 컨텍스트 길이 (토큰) |
| `-b, --batch-size N` | 4096 | 프롬프트 처리 청크 |
| `--draft none\|mtp` | none | 추측 디코딩. `mtp`를 권장 (출력 분포가 바뀌지 않음) |
| `--draft-max N` | 3 | 검증 1회당 draft 토큰 수 (1..6): 첫 토큰은 MTP 헤드, 나머지는 프롬프트 룩업(n-gram) |
| `--draft-p-min P` | 0 | > 0이면 2번째 이후 draft도 MTP 헤드를 연쇄 (확률 곱 ≥ P 동안). 실측상 룩업보다 느림 |
| `--cache-slots N` | 6 | 프롬프트 캐시 스냅샷 수 (하나 약 68 MB) |
| `--cache-lanes N` | 2 | 어텐션 캐시 레인 수 (1..4). 번갈아 오는 대화가 서로의 캐시를 지우지 않음 |
| `--fp8-dense main\|all` | main | BF16 프로젝션을 블록 FP8로 재양자화하는 범위 |
| `--temp / --top-k / --top-p / --presence-penalty / --seed` | 1.0 / 20 / 0.95 / 0 / 랜덤 | 기본 샘플링 (요청에서 덮어씀) |
| `-n, --n-predict N` | -1 | 최대 생성 토큰 (-1 = 컨텍스트 끝까지) |
| `--reasoning-effort E` | high | off / low / high / xhigh |
| `--host / --port` | 127.0.0.1 / 8080 | 바인드 주소 |
| `--api-key KEY` | `$FASTQWEN_API_KEY` | `Authorization: Bearer KEY` 요구 (`/health` 제외) |
| `--alias NAME` | 디렉토리 이름 | API에 보이는 모델 id |
| `--no-warmup` | | 시작 시 워밍업 패스 생략 |
| `--image-max-tokens N` | 1024 | 이미지당 최대 토큰 (64..16384, 토큰당 32×32 픽셀). 더 큰 이미지는 축소 |
| `--no-image-urls` | | 이미지를 `data:` URL로만 받음 (서버가 http(s) URL을 내려받지 않음) |
| `--no-vision` | | 비전 타워를 로드하지 않음 |
| `--vision-backend B` | gpu | 실험 기능. `ane`: 이미지를 Neural Engine에서 인코딩 ([이미지](#이미지) 참고), `auto`: 엔진이 바쁠 때만 |
| `--vision-ane PATH` | DIR/vision-ane.mlpackage | `--vision-backend ane\|auto`에 쓸 Core ML 비전 패키지 |
| `run` 전용: `-p TEXT`, `-f FILE`, `-s TEXT`, `-i FILE`, `--hide-reasoning` | | 한 번 실행할 프롬프트, 파일 프롬프트, 시스템 프롬프트, 첫 메시지에 이미지 첨부(반복 가능), 추론 숨김 |

## API

- `POST /v1/chat/completions`
  - messages: system / developer / user / assistant / tool. `tools`를 주면 `tool_calls`로 응답한다(`finish_reason: "tool_calls"`).
  - `stream` (SSE, `stream_options.include_usage`), `temperature`, `top_p`, `top_k`, `presence_penalty`, `seed`, `stop`, `max_tokens` / `max_completion_tokens`.
  - 추론: `reasoning_effort` (off / low / high / xhigh; none→off, minimal→low, medium→high) 또는 `chat_template_kwargs.enable_thinking`.
    추론 내용은 `reasoning_content`로 분리된다 (스트림에서는 `delta.reasoning_content`).
  - 요청별 draft 설정: `speculative: {"n_max": N, "p_min": P}` (llama.cpp 형식, `draft_max`도 가능; 서버 `--draft-max` 이하, 0 = 끔).
  - 응답의 `usage.prompt_tokens_details.cached_tokens`와 llama.cpp 형식 `timings`에 캐시 적중, 속도, draft 수락이 나온다.
- `POST /v1/completions`: `prompt` 문자열(특수 토큰 인식) 또는 토큰 id 배열. chat template을 적용하지 않는다.
- `GET /v1/models`, `GET /health` (로딩 중 503, 대기 요청 수), `GET /props`, `POST /tokenize`, `POST /detokenize`.
- `GET /memory` (메모리 상세, 바이트 단위 JSON), `GET /metrics` (Prometheus: 요청·토큰·캐시 카운터와 메모리 게이지).
- 이미지는 아래 참고. 비디오/오디오 파트는 400, `n = 1`만 지원.

## 이미지

이미지 파트는 메시지 안 어디에나, 여러 개 넣을 수 있다:

```bash
curl localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":[
  {"type":"image_url","image_url":{"url":"data:image/png;base64,'"$(base64 -i photo.png)"'"}},
  {"type":"text","text":"What is in this picture?"}]}]}'
```

```bash
fastqwen run -m Qwen4-35B-A3B-FP8 -i photo.jpg -p "이 이미지의 글자를 옮겨 적어줘."
```

- 입력: `data:` URL(base64), `http(s)://` URL(`--no-image-urls`가 아니면), `run -i`의 로컬 경로.
  `{"type":"image","image":URL}`과 Anthropic 형식 `{"type":"image","source":{"type":"base64",...}}`도 받는다.
- 형식: macOS ImageIO가 읽는 것 전부(PNG, JPEG, HEIC, GIF, WebP, TIFF, BMP). EXIF 회전을 적용한다.
- 가로세로를 32의 배수로 맞춰(비율 유지, 64 ~ `--image-max-tokens` 토큰) 32×32 픽셀당 토큰 하나가 된다.
  800×500 이미지는 400토큰.
- 인코딩한 이미지는 내용 기준으로 보관(최대 512 MB)하므로 이미지를 다시 보내는 대화는 인코딩과 프롬프트 캐시를 모두
  재사용한다. 같은 자리에 다른 이미지가 오면 캐시된 것으로 혼동하지 않는다.

### Neural Engine 인코딩 (실험 기능)

모델을 서빙하면서 다른 GPU 작업(에이전트, 앱)도 돌리는 머신이라면 비전 타워를 Neural Engine으로 옮길 수 있다. 요청은
엔진을 잡기 *전에* 이미지를 인코딩하고, 그동안 GPU는 진행 중인 요청의 디코딩을 계속한다. GPU는 비전 타워를 전혀 돌리지
않는다. Core ML 패키지를 한 번 빌드하고(coremltools는 Python ≤ 3.13 필요) `--vision-backend ane`로 서버를 띄운다:

```bash
uv venv -p 3.12 /tmp/fq-coreml && uv pip install -p /tmp/fq-coreml coremltools numpy
/tmp/fq-coreml/bin/python scripts/build_vision_ane.py Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-FP8/vision-ane.mlpackage
```

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --vision-backend ane
```

- 패키지에는 네 가지 크기(64, 256, 576, 1024 토큰)가 들어 있고 이미지는 다음 크기로 패딩된다. 더 큰 이미지와, 크기가
  로드되기 전의 모든 이미지는 GPU가 처리한다. 첫 실행 때 Neural Engine용으로 컴파일한다(넷 다 합쳐 약 2분, 백그라운드).
  이후 실행에서는 크기당 1초 미만에 로드된다.
- 측정(M5 Pro): 1024토큰 이미지는 Neural Engine에서 1.9초(GPU 1.2초). 인코딩하는 2초 동안 진행 중인 요청의 디코딩이
  ~25% 느려지고(메모리 대역폭 공유), 대기 중이던 이미지 요청은 ~1.5초 먼저 시작한다. 메모리 +0.3 GB, 패키지 850 MB.
- 정확도: Neural Engine은 FP16으로 계산하므로 특징값이 GPU보다 덜 정확하다(상대 오차: 작은 이미지 3%, 1024토큰 7%).
  이미지 설명과 영수증 OCR은 GPU와 같게 나왔지만, 경계선에 있던 테스트 답 하나가 뒤집혔다(빨간 원과 파란 사각형을
  "red red"로 읽음). 그래서 실험 기능이고 기본값은 `gpu`다.
- `auto`는 다른 요청이 생성 중일 때 들어온 요청만 Neural Engine을 쓰고, 그 외에는 더 빠른 GPU를 쓴다.

## 프롬프트 캐시

에이전트와 멀티턴 대화에서 가장 큰 낭비는 매 턴 같은 앞부분을 다시 처리하는 것이다. FastQwen은 다음 경우에 앞부분을 재계산하지 않는다.

| 상황 (11k 토큰 대화) | 처리 시간 |
|---|---|
| 첫 요청 | 11.2 s |
| 후속 턴 (이전 대화 + 생성된 답 + 새 메시지) | 0.5 s |
| 마지막 메시지만 수정해서 다시 보냄 | 0.7 s |
| 같은 요청 재생성 | 0.6 s (프롬프트 처리 없음) |
| 이전 분기로 되돌아감 | 0.5 s |
| 다른 짧은 요청(예: 채팅 UI의 제목 생성)이 끼어든 뒤 대화 재개 | 0.35 s |

이 모델의 DeltaNet 층은 상태를 되감을 수 없어서, 프롬프트 끝과 마지막 메시지 시작 위치(긴 프롬프트는 8192 토큰마다)에서 상태 스냅샷을 저장해 둔다.
어텐션 캐시는 레인 2개로 나뉘어 있어, 앞부분이 겹치지 않는 요청은 다른 레인을 쓴다. 자세한 내용은 [구현 노트](docs/implementation.ko.md#프롬프트-캐시-구현)를 본다.

## 메모리

시작할 때와 요청마다 로그에 남고, `GET /memory`와 `run` 모드의 `/mem`으로 볼 수 있다.

```
[fq] memory: weights 32.3 GB/32.3 GB GPU-mapped + 5.8 GB/23.7 GB CPU-mapped resident, 1.8 GB FP8 re-quantized | KV 0 KB/3.6 GB (ctx 0/65536) | states 252 MB | scratch 2.0 GB | process footprint 4.4 GB (peak 4.4 GB) | system: used 50.1 GB, file cache 12.6 GB, available 13.9 GB of 64.0 GB, pressure normal
[fq] chat: prompt 5496 (cached 5475) 127.6 tok/s | gen 40 78.7 tok/s | draft accept 84.6%, 2.35 tok/step | length | mem: footprint 4.6 GB, KV 156 MB/3.6 GB, sys used 56.2 GB/64.0 GB
```

- **weights**: mmap한 체크포인트 샤드. GPU에 매핑된 부분(32 GB: 전문가, FP8 투영, 비전 타워)은 Metal이 상주시키므로 시스템 "used"에 들어간다. GPU가 읽는 텐서만 GPU에 매핑하며, 나머지(n-gram 테이블, 토큰 임베딩, FP8로 재양자화한 투영의 BF16 원본)는 실제로 읽은 페이지만 파일 캐시에 올라오고 메모리가 부족하면 OS가 회수한다.
  CPU가 읽는 PLE n-gram 테이블(17.9 GB)은 실제로 읽은 페이지만 파일 캐시에 올라오고, 메모리가 부족하면 OS가 비운다.
- **KV**: 레인 × 컨텍스트 전체를 예약하지만 쓴 위치만 실제 메모리를 차지한다 (64k 토큰을 다 채우면 레인당 약 1.8 GB).
- **footprint**: 프로세스에 귀속되는 메모리 = FP8 재양자화 사본 + 쓰인 KV + 상태(재귀 상태, 추측 디코딩 체크포인트, 캐시 스냅샷) + 스크래치.
- **system**: Activity Monitor 기준 used / file cache / available과 메모리 압력.

**메모리가 부족할 때.** GPU에 매핑된 32 GB 가중치는 wired 메모리가 아니라 파일 페이지다. 다른 앱이 나머지 RAM을
가져가면 macOS가 그중 일부를 내보내고, 그 페이지를 다시 올리지 못한 GPU 패스는 실패한다
(`kIOGPUCommandBufferCallbackErrorOutOfMemory`). 그러면 서버는 엔진과 프롬프트 캐시를 리셋하고(메모리 줄과 함께
`[fq] GPU error: ...`로 기록, `/metrics`의 `gpu_errors_total`), 아직 아무것도 보내지 않았으면 2초 뒤 요청을 한 번 다시
시도하며, 아니면 그 요청만 503으로 실패시킨다(스트리밍이면 `error` 이벤트). 서버는 계속 동작한다. 64 GB Mac에서는 모델
외에 ~8 GB의 여유(Activity Monitor 메모리 압력 녹색)를 남겨 두자.

**메모리를 더 줄이기: `--expert-cache GB`.** 라우팅 전문가(FP8 32 GB)가 모델의 대부분이지만, 토큰 하나는 층마다
256개 중 8개만 쓴다. `--expert-cache 24`로 실행하면 그중 24 GB만 메모리에 두고(LRU), 나머지는 router가 고를 때
디스크에서 읽는다. 커널과 가중치가 같으므로 출력은 바뀌지 않는다(logits 비트 단위로 동일). 처음 실행할 때 전문가
가중치를 `~/Library/Caches/fastqwen`에 복사해 두므로(33 GB, 약 30초; 위치는 `--expert-cache-dir`, `none`이면 모델
샤드에서 직접 읽음) 모델이 외장 디스크에 있어도 캐시에 없는 전문가는 내장 SSD에서 3 MB 한 번으로 읽는다. M5 Pro,
모델은 외장 USB SSD, `--draft mtp`, greedy로 같은 요청 8개(짧은 대화 3개, 37k 토큰 문서 질문, 다시 짧은 대화 4개)를
연달아 측정한 값:

| | 전문가 전부 메모리 | `--expert-cache 24` |
|---|---|---|
| 37k 토큰 프롬프트에서 메모리 (footprint + GPU 매핑) | 39.8 GB (5.1 + 34.7) | 30.9 GB (29.2 + 1.7) |
| 모델 로드 | 25 s | 0.6 s |
| prefill, 37k 토큰 | 36–39 s (970–1,040 tok/s) | 37 s (1,000–1,020 tok/s) |
| prefill, 짧은 프롬프트 (40–48 토큰) | ~200 tok/s | ~55 tok/s |
| 디코드, 짧은 대화 | 61–81 tok/s | 38–45 tok/s |
| 37k 프롬프트 뒤 디코드 | 64–68 tok/s | 39 tok/s |
| 출력 | | 동일 (답변 8개 모두 바이트 단위) |

메모리를 약 9 GB 덜 쓰는 대신 디코드는 55–65% 속도이고, 긴 prefill은 그대로다.

디코드는 MoE 층에서 GPU→CPU 왕복(CPU가 router가 고른 전문가를 올림, 한 번에 약 0.3 ms)과 캐시 미스 비용을 치른다.
워밍업 뒤에는 층의 절반 정도를 고정(전문가 전부 보관)해 왕복을 건너뛰고, 다음 층이 고를 만한 전문가를 미리 읽는다.
prefill 중에는 GPU가 현재 층을 계산하는 동안 다음 층 전문가를 미리 읽는다.

## 성능

M5 Pro, `--draft mtp` 기본 설정.

| 프롬프트 처리 | 8k | 32k |
|---|---|---|
| 초기 구현 (simdgroup float GEMM) | 407 tok/s | 413 tok/s |
| + Metal 4 텐서 연산 GEMM | 715 | 617 |
| + 전문가별 그룹 MoE | 898 | 763–837 |
| + 청크 DeltaNet + 행렬곱 어텐션 (현재) | **1 097** | **1 077** |

| 생성 | tok/s |
|---|---|
| draft 없음 | 54–58 (토큰당 4.7 GB 읽기, 대역폭 한계) |
| MTP + 룩업, 일반 대화 | ~77 |
| MTP + 룩업, 툴 호출 | ~92 |
| 64k 컨텍스트 뒤 | ~52 (draft 없음) |

생성 속도는 메모리 대역폭에 묶여 있어 FP8을 유지하는 한 더 올릴 여지가 거의 없다.
프롬프트 처리 8k 기준 토큰당 0.91 ms의 구성은 MoE 0.33, DeltaNet 0.26, 어텐션 0.15, hyper-connection 0.15 ms다.
최적화 과정과 측정 상세는 [구현 노트](docs/implementation.ko.md)에 있다.

## 테스트와 벤치마크

| 스크립트 | 내용 |
|---|---|
| `tests/tiny_check.sh` | 작은 랜덤 체크포인트(`ref/tiny*`)에서 엔진 로짓을 NumPy 레퍼런스와 비교 (디코드·청크 프리필, 10케이스) |
| `tests/server_test.py --url URL [--needle] [--vision]` | 실행 중인 서버에 대해 프롬프트 캐시 6가지 상황, 동시 요청, 연결 끊김, 잘못된 입력, 44k 토큰 needle-in-a-haystack, 이미지 입력(색과 위치, 다시 보낸 이미지의 캐시 적중, 메시지당 이미지 2개) |
| `ref/vision_ref.py DIR PREFIX` | Metal 엔진의 비전 타워 출력(`fastqwen-cpp --vision-dump IMAGE PREFIX`)을 레퍼런스의 NumPy 이식과 비교 |
| `bench/toolcall_bench.py --url URL` | thinking off, 30회 연속 툴 호출 에이전트 루프의 정확도와 턴 지연 |

```bash
tests/tiny_check.sh
```

```bash
python3 tests/server_test.py --url http://127.0.0.1:8080 --needle --vision
```

```bash
python3 bench/toolcall_bench.py --url http://127.0.0.1:8080 --runs 3 --temperature 1.0 --out bench_logs/toolcall.json
```

`tiny_check.sh`는 `ref/.venv`의 Python(NumPy)을 쓴다. 서버 테스트와 벤치는 표준 라이브러리만 쓴다.
작은 검증용 체크포인트는 용량 때문에 저장소에 넣지 않았다(설정 `ref/tiny*/config.json`만 포함). `ref/make_tiny.py`로 만들고
(`TINY_OVERRIDE`에 config의 차원을 JSON으로 지정), 참조 로짓은 `ref/qwen4_ref.py`로 계산한다. 없는 모델은 건너뛴다.
실제 모델의 품질은 640토큰 퍼플렉시티로 확인했다 (FP8 경로 4.39–4.47, BF16 원본 4.42).

## 개발

개발용 드라이버 `fastqwen-cpp`(같은 빌드에서 생성)와 Swift 엔진 `fastqwen-swift`가 있다. 로짓 덤프, 긴 컨텍스트 벤치, CPU 백엔드 비교에 쓴다.

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -p "한국의 수도는?" --effort off --mtp
```

```bash
cd swift && swift build -c release
```

- `metal/kernels.metal`을 고친 뒤에는 `scripts/gen_shaders.sh`로 Swift의 `Shaders.swift`를 다시 만든다 (C++은 빌드 때 자동 임베드).
- 디버그 환경 변수(`FQ_PROF`, `FQ_TIMING`, 최적화 경로를 하나씩 끄는 `FQ_GEMM_TC=0` 등)는 [구현 노트](docs/implementation.ko.md#디버그-환경-변수)에 정리되어 있다.

## 프로젝트 구조

```
cpp/src/
  fastqwen.cpp      CLI / HTTP 서버 (serve, run)
  generate.cpp      프롬프트 캐시, 생성 루프, MTP + 룩업 추측 디코딩
  metal_model.mm    Metal 엔진 (가중치 매핑, forward, 스냅샷, 캐시 레인)
  model.cpp         CPU 엔진 (검증용 기준)
  chat.cpp          chat template, 툴 호출 파싱
  vision.mm         이미지 디코딩 / 리사이즈 → 패치, 이미지 가져오기, 인코딩된 이미지 저장소
  vision_ane.mm     Neural Engine 비전 타워 (Core ML, 실험 기능)
  http.cpp json.h   최소 HTTP 서버 / JSON
  tokenizer.cpp     tiktoken 호환 BPE
  iopool.h          n-gram 테이블 병렬 읽기
  main.cpp          개발용 드라이버 (fastqwen-cpp)
metal/kernels.metal 모든 GPU 커널 (C++ / Swift 공유)
swift/              Swift + Metal 엔진
tests/              회귀 테스트
bench/              툴 호출 벤치
ref/                NumPy 레퍼런스(qwen4_ref.py, vision_ref.py), 검증용 체크포인트 생성기와 설정
scripts/            모델 다운로드, 셰이더 생성, 정렬 어긋난 체크포인트 생성, Core ML 비전 패키지
docs/               구현 노트 (영어 / 한국어)
```

## 제한 사항

- 모델 하나(Qwen4-35B-A3B-FP8) 전용, macOS / Apple Silicon 전용. 텍스트와 이미지만(비디오·오디오 없음). Swift 엔진은 텍스트 전용.
- 단일 시퀀스 엔진이라 요청은 한 번에 하나씩 처리한다 (나머지는 대기). 배치 처리는 없다.
- 프롬프트 캐시는 스냅샷 위치 단위로만 되돌아갈 수 있다. 프롬프트 중간(마지막 메시지 이전)이 바뀌면 그 앞의 가장 가까운 스냅샷부터 다시 계산한다.
- 저비트 양자화는 지원하지 않는다 (FP8 전용).

## 라이선스

[Apache License 2.0](LICENSE). 모델 가중치는 Qwen 팀이 자체 라이선스로 따로 배포한다.
