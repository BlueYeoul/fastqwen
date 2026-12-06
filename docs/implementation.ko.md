# FastQwen 구현 노트

[English](implementation.md) | **한국어**

README가 사용법을 다룬다면, 이 문서는 엔진 내부 설계, 최적화 과정, 측정 기록과 검증 방법을 모아 둔 것이다.
숫자는 모두 M5 Pro (GPU 20코어, 64 GB, 메모리 대역폭 약 295 GB/s)에서 측정했다.

## 엔진 구성

| 엔진 | 위치 | 연산 장치 |
|---|---|---|
| `fastqwen` / `fastqwen-cpp` | `cpp/` | 기본 **Metal GPU** (Objective-C++) / 개발용 `--backend cpu`: NEON FP8 + Accelerate(SME2) + 18코어 스레드풀 |
| `fastqwen-swift` | `swift/` | **Metal GPU** (같은 커널, Metal 3.1로 컴파일 → 텐서 연산 GEMM 없음) |

Metal 커널은 하나의 소스 `metal/kernels.metal`을 두 엔진이 공유한다.
C++은 CMake가 문자열로 임베드하고, Swift는 `scripts/gen_shaders.sh`로 `Shaders.swift`를 재생성한다(커널 수정 후 실행).

## 서빙 동작

- 단일 시퀀스 엔진: 요청은 순서대로 하나씩 처리 (대기 요청 수는 `/health` 의 `requests_waiting`). 클라이언트가 끊으면 생성 중단.
- 프리픽스 캐시: [프롬프트 캐시 구현](#프롬프트-캐시-구현) 참고.
- 짧은 청크(≤64 토큰)는 GPU 라우팅 배치 MoE 커널로 처리 → 짧은 프롬프트 처리 33토큰 73→132 tok/s, 64토큰 119→186 tok/s.


## 프롬프트 캐시 구현

DeltaNet 30층의 재귀 상태(S, conv)와 PLE conv 상태는 되감을 수 없다. 그래서 이전 위치로 돌아가는 유일한 방법은 그 위치에서 찍어 둔
스냅샷이다(약 68 MB). 어텐션 K/V와 QSA 인덱서 캐시는 위치 인덱스라 복사가 필요 없고, 그 위치 앞의 캐시 내용이 바뀌지 않았다면 그대로 쓸 수 있다.

- **스냅샷 슬롯** (`Engine::save_snapshot(slot)` / `restore_snapshot(slot)`, `--cache-slots`, 기본 6): 프리필 중
  (a) 프롬프트 끝, (b) 마지막 메시지가 시작하는 위치(뒤에서 두 번째 `<|im_start|>`, 이 지점에서 청크를 한 번 더 끊는다),
  (c) 긴 프롬프트에서 8192 토큰마다 저장한다. 슬롯이 차면 가장 오래 안 쓴 것부터 버린다.
  스냅샷은 항상 그 레인에 캐시된 토큰의 접두사로 유지되며, 새 프롬프트가 그 레인의 접두사를 덮어쓰기 직전에 맞지 않는 스냅샷을 버린다.
- **재사용 선택** (`Generator::prefill`): 현재 캐시(직전 프롬프트+생성 토큰)를 그대로 연장하는 경우와, 프롬프트의 접두사인 스냅샷 중 가장 긴 것을 고른다.
  프롬프트 끝 스냅샷은 마지막 로짓도 저장하므로 같은 프롬프트를 다시 보내면 forward 없이 바로 생성한다.
- **캐시 레인** (`Engine::set_lane`, `--cache-lanes`, 기본 2): 어텐션 캐시를 레인 수만큼 영역으로 나눈다(커널에는 버퍼 오프셋만 다르게 바인딩).
  어떤 레인과도 64토큰 이상 겹치지 않는 프롬프트는 가장 오래 안 쓴 레인으로 간다. 그래서 채팅 UI가 턴 사이에 보내는 제목/태그 생성 요청이
  대화 캐시를 지우지 않는다. 재귀 상태는 하나라서 레인을 바꿀 때는 그 레인의 스냅샷을 복원한다.
- **지연 할당 KV**: K/V/인덱서 캐시는 익명 mmap을 `newBufferWithBytesNoCopy`로 감싼다. 0으로 채워진 페이지가 처음 쓸 때 할당되므로
  레인 × 컨텍스트 전체를 예약해도 실제 메모리는 쓴 위치만큼만 든다. 시작 시 프로세스 footprint가 6.0 GB(1레인, 선할당)에서 4.4 GB(2레인)로 줄었다.
- 측정 (`tests/server_test.py`, 11k 토큰 대화):

  | 상황 | 이전 (스냅샷 1개, 1레인) | 지금 |
  |---|---|---|
  | 후속 턴 | 0.5 s (캐시 11 177) | 0.5 s (캐시 11 177) |
  | 마지막 메시지 수정 | 11 s (전체 재계산) | 0.7 s (캐시 11 180) |
  | 같은 요청 재생성 | 0.6 s | 0.6 s (forward 없음) |
  | 이전 분기로 복귀 | 11 s | 0.5 s |
  | 짧은 다른 요청 뒤 대화 재개 | 10.8 s (캐시 13) | 0.35 s (캐시 11 198) |

  캐시 경로의 greedy 출력은 캐시 없이 처음 계산할 때와 같다. 전체 재계산은 청크 경계가 달라져 부동소수점 합산 순서가 바뀌므로 드물게 다른 토큰이 나올 수 있다.

## 툴 호출 벤치 상세

`bench/toolcall_bench.py`는 OpenAI 호환 서버에 대해 **thinking off, 연속 30회 툴 호출** 에이전트 루프를 돌린다 (표준 라이브러리만 사용).
도시 10곳을 체인으로 순회: `get_weather(city)` → `convert_temperature(value, "C", "F")` → `record_reading(city, temp_f)`,
각 호출의 인자는 직전 결과에 의존(다음 도시는 날씨 결과의 `next_city`). 끝나면 가장 더운 도시를 답한다.
모든 호출을 기대 시퀀스(이름+인자)와 비교하고, 모의 툴은 요청대로 실행해 모델이 실수에서 복구할 수 있게 한다.

```bash
fastqwen serve -m Qwen4-35B-A3B-FP8 --draft mtp --port 8080
```

```bash
python3 bench/toolcall_bench.py --url http://127.0.0.1:8080 --runs 3 --temperature 1.0 --out bench_logs/toolcall.json
```

옵션: `--cities N` (호출 3N개), `--runs`, `--seed`, `--temperature`, `--max-tokens` (턴당), `--draft-max N` / `--draft-p-min P` (요청별 draft 설정), `-q` (호출별 로그 생략), `--out` (전체 JSON 리포트).
출력: PASS/FAIL, 정답 호출 수/편차(잘못된 툴·인자·JSON), 턴 지연(mean/p50/max), 프리픽스 캐시 적중률, 프롬프트/생성 tok/s, draft 수락률.

결과 (프리필 최적화 이전 측정, 30 호출 + 최종 답 = 31턴, 최종 컨텍스트 약 2.5k 토큰):

| 설정 (temp 0) | 결과 | 총 시간 | 턴 p50 | 생성 tok/s | 토큰/스텝 |
|---|---|---|---|---|---|
| draft 없음 | 30/30 PASS | 30.3 s | 896 ms | 57.1 | 1 |
| MTP, draft-max 1 | 30/30 PASS | 24.0 s | 687 ms | 80.3 | 1.98 |
| MTP + 룩업, draft-max 2 | 30/30 PASS | 21.7 s | 625 ms | 91.5 | 2.68 |
| **MTP + 룩업, draft-max 3 (기본)** | 30/30 PASS | **21.2 s** | **588 ms** | **94.5** | 3.23 |
| MTP + 룩업, draft-max 4 / 6 | 30/30 PASS | 22.6 / 23.6 s | 623 / 673 ms | 88.6 / 79.5 | 3.81 / 4.21 |
| MTP 연쇄 (p_min 0), draft-max 3 | 30/30 PASS | 27.8 s | 832 ms | 63.0 | 2.61 |

temp 1.0 × 3 seeds (기본 설정): 90/90 PASS, 평균 24.8 s (깊이 1 때 27.5 s), 87.7–92.4 tok/s.

- greedy 출력은 draft 설정과 무관하게 비트 단위 동일 (1226 토큰, 같은 답) — 무손실 확인.
- 깊이 1 MTP는 툴 호출에서 수락률 100% (스텝당 2토큰 상한). 그 이상은 MTP 자기 연쇄보다 프롬프트 룩업이 훨씬 정확
  (툴 호출 포맷, 함수/파라미터 이름, 이전 결과에서 복사되는 값이 반복됨).
- 턴당 새 프롬프트는 약 22–38 토큰(직전 `<|im_end|>` + 툴 결과)뿐이고 나머지는 캐시. 턴 시간의 약 25–35%가 이 짧은 프리필.

이후 프리필 최적화(텐서 연산 GEMM 등)와 프롬프트 캐시 개선 뒤 기본 설정 temp 0: 30/30 PASS, 18.9–20.7 s, 프리픽스 캐시 적중 97%.

## 이미지 (비전)

- **전처리** (`vision.mm`, Qwen2-VL 이미지 프로세서와 같은 규칙): ImageIO로 디코딩하고 EXIF 회전을 적용한 뒤, 가로세로가
  32(패치 16 × merge 2)의 배수이고 [64, `--image-max-tokens`] × 32² 픽셀 안에 들도록 CoreGraphics로 리사이즈(고품질
  보간, 흰 배경)하고 [-1, 1]로 바꿔 16×16 패치로 자른다. 패치마다 시간 슬롯 2개로 복제(3·2·16·16 = 1536값)하고 2×2
  merge 블록 순서로 놓는다.
- **비전 타워** (`MetalModel::encode_image`, BF16 가중치 0.9 GB, 이미 GPU 매핑된 샤드에 있음): 3D conv 패치 임베딩은
  1536 → 1152 GEMM, 학습된 48×48 위치 격자는 CPU에서 bilinear 보간(align corners). 이어서 pre-LN 블록 27개(16헤드
  어텐션 + 2D 로터리 임베딩: 주파수 0..17은 패치 행, 18..35는 열 / gelu-tanh MLP)와 merger(LayerNorm, 2×2 블록을
  4608 벡터 하나로, GEMM, GELU, GEMM → 2048). GEMM은 언어 모델 것을 쓰고, 어텐션(`vis_attn`: 이미지 안 양방향, head
  dim 72, simdgroup 8×8 행렬곱 + online softmax)과 bias / LayerNorm / rope 커널을 새로 넣었다. 400토큰 이미지(패치
  1600개) 인코딩 약 0.3 s, 1024토큰(패치 4096개)은 약 1.2 s(어텐션이 패치 수의 제곱).
- **프롬프트 안의 이미지 토큰**: 이미지 파트는 `<|vision_start|><|image_pad|><|vision_end|>`로 렌더링되고 pad는 merge된
  패치당 토큰 하나로 늘어난다. 이 토큰들은 vocab 크기 이상의 *가상 id* `[base, base + n)`를 갖고, base는 이미지 내용
  해시에서 정한다(`ImageStore`). 그래서 프리픽스 캐시가 이미지를 텍스트처럼 비교한다: 같은 이미지는 일치하고 다른
  이미지는 일치하지 않는다. 엔진은 n-gram 임베딩(PLE)과 MTP 헤드에는 가상 id를 `<|image_pad|>`로 되돌리고, 토큰
  임베딩은 비전 특징으로 바꾼다(`embed_override`). 프롬프트 룩업 draft는 이 토큰을 제안하지 않는다.
- **Interleaved M-RoPE**: 캐시 위치마다 (T, H, W) rope 위치를 둔다(`ropeBuf_`, 위치·레인당 uint32 3개). 텍스트는
  (p, p, p), 텍스트 위치 s 자리에서 시작하는 너비 w 격자의 k번째 이미지 토큰은 (s, s + k / w, s + k % w), 그 뒤
  텍스트는 max + 1부터 이어진다. 로터리 주파수 32개 중 j % 3 == 1 (j < 33)은 H, j % 3 == 2 (j < 30)는 W, 나머지는 T
  (`mrope_section` [11, 11, 10]). 어텐션, QSA 인덱서와 압축 키(그룹 첫 토큰의 위치), MTP 층이 모두 같은 버퍼를 읽는다.
  텍스트만 있으면 1D RoPE와 결과가 같다.
- **저장소**: 인코딩은 내용 해시로 512 MB까지 보관(LRU, 현재 요청의 이미지는 내보내지 않음)하므로 이미지를 다시 보내는
  대화는 비전 타워와 이미지 토큰 프리필을 모두 건너뛴다.

### Neural Engine 백엔드 (실험 기능, `--vision-backend ane|auto`)

목표: 다른 GPU 작업도 도는 머신에서 비전 타워를 GPU에서 빼고, 엔진이 이전 요청을 디코딩하는 동안 다음 요청이 이미지를
인코딩하게 하는 것. GPU보다 빠르지는 않다.

- **패키지** (`scripts/build_vision_ane.py`): 같은 그래프를 coremltools MIL 빌더로 safetensors에서 직접 작성(PyTorch,
  모델 저장소 코드 없음). FP16, 정적 shape. 버킷(64 / 256 / 576 / 1024 토큰 = 256 .. 4096 패치)마다 함수 하나씩, 가중치를
  공유하는 멀티 함수 패키지 하나. 이미지는 다음 버킷으로 패딩하고 패딩은 어텐션에서 마스킹(-1e4)한다. 입력은 Metal
  경로처럼 CPU에서 계산: 패치, 보간한 위치 그리드, rope cos / sin, 마스크.
- **ANE의 FP16**: residual이 ~1e4까지 커져 LayerNorm에서 제곱이 FP16을 넘친다. 그래서 x / 64를 정규화한다(결과 동일,
  epsilon 스케일). 어텐션은 512행 쿼리 블록으로 나눈다: 4096 패치가 softmax 하나로는 4.6초, 블록으로는 1.75초.
  효과가 있을 법했던 변형들은 차이가 없었다: rotate_half를 슬라이스 대신 추가 projection으로 접기, 쿼리 블록 256 / 512는
  비트 단위로 같은 결과에 같은 속도로 컴파일된다. 블록 1024는 2배 느리다.
- **배치** (`MLComputePlan`): 모든 연산이 ANE(지원 장치는 CPU와 ANE뿐), CPU는 놀고 있음. 연산별 비용: linear 36%,
  softmax 23%, matmul 15%, add 13%, slice 6%.
- **런타임** (`vision_ane.mm`): 패키지는 `.mlmodelc`로 한 번 컴파일(패키지가 더 새로우면 다시)하고, 버킷마다
  `functionName`과 `CPUAndNeuralEngine`으로 `MLModel`을 만들어 시작 시 백그라운드 스레드에서 로드한다. 첫 로드는 ANE용
  컴파일(버킷 넷이 10 / 17 / 32 / 54초), macOS가 결과를 캐시해 이후 로드는 0.2초. 예측은 직렬화한다. 컴파일된 모델은
  패키지 옆이 아니라 `~/Library/Caches/fastqwen/`에 둔다: Core ML은 exFAT 볼륨에서 읽은 멀티 함수 모델에 `functionName`을
  거부한다(같은 바이트가 APFS에서는 잘 로드됨).
- **서버**: 요청의 이미지를 디코딩한 뒤, 엔진 락을 기다리기 전에 저장소에 없는 이미지를 ANE에서 인코딩한다
  (`encode_ahead`). `auto`면 그 순간 엔진이 바쁠 때만. 특징값은 GPU 경로처럼 락 안에서 저장소에 넣는다. `ImageStore`는
  미리 확인할 수 있게 내부 락을 갖는다. 가장 큰 버킷보다 큰 이미지, 아직 로드 안 된 버킷, ANE 오류는 GPU로 넘어간다.
- **정확도** (float64 레퍼런스와 일치하는 Metal 인코더 대비): 448 패치 rel 4e-2, 코사인 중앙값 0.999, 최소 0.975(노름이
  작은 토큰). 4096 패치 rel 7e-2, 중앙값 0.9987, 최소 0.906. 도움이 안 된 변형: LayerNorm을 x/16이나 x/256으로(더 나쁨),
  LayerNorm과 softmax를 원소별 연산으로 풀어 쓰기, softmax 정규화를 PV 곱 뒤로 미루기. 종단 간(greedy): 이미지 설명과
  영수증 OCR은 GPU와 같았지만(한 단어 차이) 빨간 원 / 파란 사각형 테스트는 "red red"로 읽는다. GPU 서버에 ANE 특징값을
  넣어도 같은 답이 나오므로 서버 경로가 아니라 특징값 정밀도 문제다.
- **동시성** (요청 A가 900토큰 디코딩, 3초 후 새 1024토큰 이미지를 담은 요청 B): `gpu`면 B는 기다렸다가 인코딩(1.25초)과
  프리필을 해서 A가 끝나고 2.55초 뒤 첫 토큰. `ane`면 B가 ANE에서 인코딩(1.9초)하는 2초 동안 A는 ~65 대신 45–50 tok/s,
  B의 첫 토큰은 A가 끝나고 1.0–1.4초 뒤. 버킷 넷을 로드한 상태의 시스템 메모리: +0.2–0.4 GB.
- **Core AI** (macOS 27, `coreai-core`): 첫 시도(표준 레이아웃, `batch_matmul` projection, `reduce_mean` LayerNorm)는
  `--preferred-compute neural-engine`으로 컴파일해도 Neural Engine 영역이 **0개**였다(이 옵션은 힌트일 뿐이고,
  `reduce_mean`의 cast 때문에 그래프 일부가 FP32로 계산됨). 그래서 GPU에서 돌았다: 4096 패치 0.27초, 디코딩 정지.
  apple/coreai-models의 Neural Engine 규칙대로 다시 작성하면(BC1S `[1, C, 1, S]` 레이아웃, 1×1 `conv2d` projection,
  LayerNorm 통계를 1×1 conv로, rotate_half를 가중치에 접기, softmax를 키 축으로, FP16 상수만) Neural Engine 영역으로
  컴파일되고(MPSGraph 델리게이트 번들 안에 들어감, 델리게이트 이름이 GPU를 뜻하지 않음) Core ML과 같은 속도(540 패치
  0.089초 대 0.085초), 같은 오차(rel 3.3% 대 3.0%)로 돈다. 여기서는 Core ML보다 나은 점이 없다.
- **ANE 오차의 출처**: 같은 그래프의 ANE와 GPU 결과가 블록당 어텐션 없이 0.6%, 어텐션 포함 1% 다르다. GELU를 sigmoid로
  쓰거나 softmax를 풀어 써도 그대로다. 이것이 27블록에 걸쳐 쌓인다. LayerNorm 사전 스케일은 FP16 GPU에서는 중요하지만
  ANE에서는 아니다: 고정 x / 64는 초반 블록의 작은 값을 잃는다(residual이 블록 8까지 ≤ 25, 블록 9부터 ~700, 블록 26 뒤
  ~11000). LayerNorm마다 입력이 ~64까지 오도록 2의 거듭제곱 스케일을 주면 Core AI GPU 실행이 rel 0.53에서 5e-3이 되지만
  ANE는 3%에 머문다.

## 개발용 실행

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -p "한국의 수도는?" --effort off
```

```bash
swift/.build/release/fastqwen-swift -m Qwen4-35B-A3B-FP8 -p "한국의 수도는?" --fp8-dense main
```

주요 옵션 (두 엔진 공통):
- `--effort off|low|high|xhigh` 추론 강도 (chat template의 system 줄), `--system`, `--raw`
- `--temp 1.0 --top-k 20 --top-p 0.95 --presence 0 --seed N` (`--temp 0` = greedy)
- `--fp8-dense none|main|all` — BF16 가중치를 128×128 블록 FP8로 로드 시 재양자화
- `--mtp` MTP 헤드로 추측 디코딩 (Metal, 출력 분포 동일 — greedy 출력은 비트 단위 동일)
- `--bench N` 디코드 속도 측정, `--test-ids a,b,c --dump f.bin [--prefill]` 로짓 덤프(검증용)
- `--ctx N` (Metal KV 용량, 기본 16384 — 64k 컨텍스트는 `--ctx 70000` 등), `--chunk N` (프리필 청크, 기본 4096)
- `-f FILE` 프롬프트를 파일에서, `--prompt-tokens N` 프롬프트 토큰을 N개로 반복/절단 (긴 컨텍스트 벤치), `--report N` N 토큰마다 속도 출력
- C++: `--backend metal|cpu`, `--threads N`, Swift: `--tokenize FILE`

긴 컨텍스트 벤치 예:

```bash
./cpp/build/fastqwen-cpp -m Qwen4-35B-A3B-FP8 -f some.txt --raw --prompt-tokens 65536 --ctx 70000 --bench 1024 --report 8192 --fp8-dense main
```

## 모델 구조 요약
40층 (DeltaNet 30 + full attention 10, 매 4번째), hidden 2048, hyper-connection 4 스트림,
MoE (top-8 + shared expert, FP8 E4M3 128×128 블록 스케일), QSA 인덱서(top-512 그룹 희소 어텐션),
층 1의 PLE(n-gram 해시 임베딩), vocab 248 320.

## 속도를 위한 설계
**하드웨어 특성**
- 디코드는 메모리 대역폭 한계 → 가중치는 mmap 그대로(복사 0), Metal은 `bytesNoCopy` 버퍼로 통합 메모리 공유.
- GPU GEMV: 행당 simdgroup 1개, uint4(16 B) 벡터 로드, 최대 T=4 토큰 동시 → lm_head에서 ~294 GB/s (피크 근접).
- 프리필: GPU는 Metal 4 텐서 연산(`matmul2d`, M5 GPU 코어의 Neural Accelerator)으로 GEMM을 돌린다(`gemm_tc`).
  타일은 32×64, K 64씩. 입력을 half로 threadgroup 메모리에 올리고 누산은 float로 한다.
  같은 크기 GEMM에서 이전 `simdgroup_matrix` float 커널은 4.2 TFLOPS, 텐서 연산은 약 12 TFLOPS가 나온다.
  Metal 4를 못 쓰거나 R % 32 ≠ 0 / K % 8 ≠ 0이면 이전 `gemm_w`로 돌아가고, `FQ_GEMM_TC=0`으로 끌 수 있다.
  CPU는 FP8→f32 슬랩 디퀀트 후 Accelerate sgemm (SME2 사용).
  - MoE 프리필은 그룹 디스패치 3개로 처리한다(`moe_gu_tc` → `moe_dn_tc` → `moe_combine`, `FQ_MOE_GROUPED=0`이면 끔).
    청크 전체 토큰을 전문가 순으로 정렬해, 한 타일(≤ 32행, 한 전문가)씩 gate/up/SiLU를 한 커널, down을 한 커널로 돌린다.
    결과는 토큰별 슬롯 순서대로 더해서 결정성을 유지한다. 중간 버퍼는 MoE 단계에서 쓰지 않는 PLE scratch를 재사용하므로 추가 메모리가 없다.
    down 출력이 그 안에 다 들어가지 않으면 down을 여러 번에 나눠 돌린다(4096 청크에서 2회).
    이전 방식은 전문가마다 dispatch 6개, 층당 약 1500개였다.
  - DeltaNet 재귀는 프리필에서 16토큰 청크 형식(`dn_chunk16`, `FQ_DN_CHUNK=0`이면 이전 순차 커널)으로 돈다.
    청크 안에서는 상태 S와의 곱을 `simdgroup_matrix`(float)로 하고, (I + A)⁻¹ 삼각 시스템은 lane별 전진 대입으로 푼다.
    S는 레지스터에 두고, 헤드당 열을 4블록으로 나눠 스레드그룹 128개로 돈다. gated RMSNorm은 `dn_norm_gate`로 분리했다.
    순차 커널과 오차 수준이 같다(tiny 6.8e-5). 재귀 비용은 0.096 → 0.062 ms/token.
    k/q는 qkv 버퍼에서 바로 읽고 정규화는 곱 결과에 곱한다(`dn_chunk16`). 32토큰 청크는 청크 수가 절반이지만
    lane별 삼각 풀이와 Gram 행렬이 L²로 커져 더 느리다(DeltaNet 0.256 → 0.343 ms/token, 8k 1110 → 1013 tok/s).
  - GQA 어텐션 프리필은 `attn_gqa_mma`가 맡는다(`FQ_ATTN_MMA=0`이면 끔). 스레드그룹 하나가 kv 헤드를 공유하는 query 헤드 8개를 한 번에 처리한다.
    키 32개 블록마다 Q·Kᵀ(float q × half k)와 P·V를 8×8 행렬곱으로 계산하고, softmax는 블록 단위 online 방식이다.
    이전 커널은 키마다 `simd_sum`과 `exp`를 했다. 어텐션 커널 비용은 0.28 → 0.09 ms/token.
  - 측정 (`--fp8-dense main`, 메모리 여유 있는 상태):

    | 프롬프트 | 시작 (simdgroup float) | + 텐서 연산 GEMM | + 그룹 MoE | + 청크 DeltaNet + 행렬 어텐션 |
    |---|---|---|---|---|
    | 8k | 407 tok/s | 715 | 898 | **1 097 tok/s** |
    | 32k | 413 tok/s | 617 | 763–837 | **1 077 tok/s** |

    8k에서 토큰당 0.91 ms: MoE 0.33 / DeltaNet 0.26 (프로젝션 0.20 + 재귀 0.06) / Attention 0.15 / HC 0.15
    (`FQ_PROF=prefill`로 구간별 실제 경과 시간 측정, `FQ_ATTN_SKIP=1|2|4`로 QSA 점수 / 선택 / 어텐션을 건너뛰어 시간 측정).
    툴 호출 벤치(temperature 0)는 30/30, 18.9 s(이전 21.2 s).
  - 정밀도: half 입력 때문에 로짓이 float GEMM과 조금 다르다. 다만 그 차이(KL 5e-3)는 같은 float 경로끼리의 프리필↔디코드 차이(KL 3.7e-3)와 같은 수준이다.
    640토큰 퍼플렉시티는 float GEMM 4.470, 텐서 연산 4.387, BF16 원본 4.420. tiny 레퍼런스는 모두 argmax 100%이고,
    tiny2 FP8-main에서는 라우팅 근소 동점 1건이 뒤집혀 이후 위치에 7e-2 차이가 생긴다.
- 디코드 1토큰 = Metal 명령 버퍼 1개 (MoE 라우팅까지 GPU에서, CPU 동기화 없음). 인코딩 0.16 ms.
- CPU: 16 KB 페이지 정렬 mmap, 스핀 스레드풀(성능/효율 코어 18개), NEON 다중 토큰 내적.

**모델 특성**
- A3B MoE: 활성 전문가 8개만 읽음. 디코드는 gate+up+SiLU를 한 커널로 융합, down은 8개 전문가 가중합을 한 커널에서.
- DeltaNet: 상태 128×128을 레지스터/스레드그룹에서 갱신 (재귀를 한 패스로), conv 상태 롤링.
- QSA: 4토큰 그룹 압축 키 + 이진탐색 임계값으로 top-512 선택 → 긴 문맥에서 어텐션 비용 고정.
- Hyper-connection mix/inject, RMSNorm 등은 융합 커널.

**n-gram 테이블 SSD 스트리밍** (PLE, 17.9 GB, CPU에서 mmap으로 읽음)
- 테이블 전체를 메모리에 올리지 않는다. 읽힌 페이지만 파일 캐시에 올라오고, 메모리가 부족하면 OS가 다시 비운다.
- 토큰당 16곳을 무작위로 읽는다(곳당 128 B). 메모리에 없는 페이지를 한 스레드에서 차례로 기다리면 SSD 왕복 시간이 그대로 쌓인다.
  그래서 I/O 스레드 32개(`iopool.h`)가 행을 동시에 읽는다. 생성 단계에서는 mincore로 해당 페이지가 메모리에 있는지 먼저 확인하고, 모두 있으면 호출한 스레드에서 바로 읽는다.
- 프리필에서는 GPU가 청크 i를 처리하는 동안 청크 i+1에 필요한 행을 백그라운드에서 미리 읽어 둔다(`Engine::prefetch`).
- 측정 (32k 프롬프트, 실행마다 처음 보는 무작위 단어 텍스트 → 콜드, `FQ_PLE_STAT=1`):

  | n-gram 읽기 | 프리필 | n-gram 대기 | major fault |
  |---|---|---|---|
  | 순차 (이전 방식, `FQ_PLE_IO=0 FQ_NO_PREFETCH=1`) | 195.2 tok/s (168 s) | 88.3 s | 351 506 |
  | 병렬 32 | 347.2 tok/s (94 s) | 15.0 s | 338 130 |
  | 병렬 + 다음 청크 미리 읽기 (기본) | 412.6 tok/s (79 s) | 3.1 s | 46 170 |
  | 같은 텍스트 재실행 (웜) | 415.9 tok/s (79 s) | 3.6 s | 54 317 |

  콜드에서도 웜과 거의 같은 속도. greedy 출력은 순차 방식과 동일하다. `FQ_PLE_IO=N`으로 I/O 스레드 수를 바꿀 수 있다(0 = 순차).

**FP8**
- E4M3 → fp16 비트 트릭: `h = (b&0x7F)<<7 | (b&0x80)<<8` 은 정확히 `값·2⁻⁸` (서브노멀 포함). 2⁸은 블록 스케일에 접어 넣음 → 디퀀트가 시프트 2번 + 곱 1번.
- `--fp8-dense main|all`: 원본의 BF16 프로젝션(어텐션/DeltaNet/shared expert 등)을 블록 FP8로 재양자화(amax/448, RNE).
  토큰당 읽는 바이트 ~5.6 GB → ~3.3 GB. GPU 양자화기는 CPU와 비트 단위 동일 (safe math 컴파일).

## MTP 추측 디코딩 (`--mtp`)
체크포인트의 `mtp.*` 헤드(0.9 GB: fc_embedding/fc_hidden + full-attention MoE 층 1개 + 자체 hyper-connection mixer)를
초안 모델로 사용. 참조 구현이 없어 구조는 가중치 형태로 추론했고, 검증은 본 모델이 하므로 출력은 항상 손실 없음.
- MTP 입력 (위치 i): 본 모델 최종 4-스트림 H_i (스트림별 RMSNorm, (1+w)) → `fc_hidden`, 다음 토큰 x_{i+1} 임베딩 (RMSNorm) → `fc_embedding`, 합 → MTP 층 → mixer → 공유 lm_head ⇒ x_{i+2} 예측.
  (1+w) 대신 w 를 쓰면 정확도 0% — 정규화 규약 확인됨. MTP 층은 자체 KV/인덱서 캐시를 가짐.
- 루프 (depth 1): 초안 d 생성 → 본 모델이 [c, d] 를 한 번에 (T=2) 처리 → 본 모델의 샘플 s1 == d 면 수락(+보너스 토큰 s2), 아니면 롤백.
  수락 판정은 본 모델이 그 위치에서 뽑은 토큰과의 일치 → 샘플링 분포도 정확히 보존.
- 롤백: DeltaNet 상태·conv 상태·PLE conv 상태를 커널 안에서 첫 토큰 직후 체크포인트(`dn_recurrent_reg`/`dn_conv`/`ple_conv`), 거절 시 버퍼 스왑만. KV/인덱서는 위치 기반이라 덮어쓰기로 자동 복구.
- T=2..4 를 위한 GPU 경로: 다중 토큰 `router_topk`/`moe_gate_up`/`moe_down`, 다중 토큰 융합 hyper-connection (`hc_down`/`hc_up_mix` grid y = 토큰) → 검증 forward 도 CPU 동기화 없음.
- 검증: 실제 모델 3개 프롬프트(영어/한국어/코드)에서 `--mtp` 유무의 greedy 256 토큰이 **완전히 동일** (C++/Swift 모두, Swift == C++).
  tiny 모델에서 오라클 초안(100% 수락)·섞인 수락/거절·작은 청크 프리필로 롤백 경로 검증. `FQ_MTP_EVAL=1` 은 teacher-forced 초안 정확도 출력.

| 실제 모델, greedy 256 토큰 | 기본 | `--mtp` | 수락률 | 토큰/스텝 |
|---|---|---|---|---|
| C++ `--fp8-dense main` | 59.7 tok/s | **76.0 tok/s** | 79.6% | 1.80 |
| C++ `--fp8-dense all` | 61.7 tok/s | **78.6 tok/s** | 80.9% | 1.82 |
| Swift `--fp8-dense main` | 59.3 tok/s | **75.0 tok/s** | 79.6% | 1.80 |

프롬프트에 따라 수락률 74–96% (코드가 가장 높음). temp 1.0 샘플링에서는 ~51%.
스텝 비용: 초안 2.8 ms + 검증(T=2) ~21 ms (1토큰 forward 16.6 ms; 두 번째 토큰의 전문가 8개 추가 읽기가 대부분).

### 다단계 draft (`--draft-max`, 기본 3)

- 검증 패스가 매 스텝 이후의 재귀 상태(DeltaNet S·conv, PLE conv)를 체크포인트로 남긴다 (`dn_conv`/`dn_recurrent_reg`/`ple_conv`
  가 스텝 ck..T-2 마다 기록). k개 중 a개만 수락되면 체크포인트 a를 다음 GPU 패스 시작에 GPU 복사로 복원 (CPU 동기화 없음).
  모든 T(2..7), 모든 수락 개수에서 롤백 후 로짓이 단일 디코드와 비트 단위 동일함을 확인.
- draft 1 = MTP 헤드, draft 2..k = 프롬프트 룩업: 캐시된 토큰 + (cur, d1) 의 마지막 4/3/2-gram 과 일치하는 가장 최근 위치의 뒤를 제안.
- MTP 자기 연쇄(출력 hc 상태를 다음 행의 hidden 으로)도 구현 (`--draft-p-min > 0`): teacher-forced 정확도 d1 85%, d2|d1 45–53%,
  d3|d1d2 27–32% 로 검증 비용(행당 약 4 ms)을 넘지 못해 기본은 룩업.
- **비트 동일성 수정**: 어텐션 flash-decoding 분할 수가 청크 전체(pos0+T)로 정해져 검증 청크 안의 행이 단일 디코드와 다른 합산
  순서를 쓸 수 있었다 (64의 배수 경계 근처에서 greedy 토큰이 드물게 바뀜). 이제 각 행이 자기 키 개수로 분할 수를 정한다
  (`split_count`, 남는 분할은 빈 partial). 검증 청크 ≤ 7 토큰은 모든 경로가 토큰별 커널(GEMV, 융합 HC ≤ 8, 배치 MoE)이라
  단일 디코드와 비트 단위 동일.
- 일반 채팅 (4 프롬프트, greedy): 없음 57.9 / 깊이1 76.9 / 깊이2 78.7 / 깊이3 77.4 / 깊이4 73.4 tok/s — 출력 전부 동일.

## 전문가 캐시 (`--expert-cache GB`)

라우팅 전문가는 GPU에 매핑하지 않는다. 가중치(gate, up, down: 전문가당 FP8 1 MB × 3)는 고정 크기 슬롯 풀(약 1 GB짜리
no-copy 버퍼의 익명 메모리, 슬롯이 채워질 때 커밋)에 두고, 블록 스케일(전문가당 768 B, 전체 8 MB)은 메모리에 상주시킨다.
층별 전문가 포인터 테이블과 전문가 `Lin`이 풀을 가리킨다.

- **디코드 / 작은 청크** (GPU 라우팅, `moeDecode`): `router_topk` 뒤에 커맨드 버퍼가 `MTLSharedEvent`를 signal하고
  기다린다. CPU(`wait()` → `xcServe`)가 고른 id를 읽고, 없는 전문가를 올리고, 테이블을 고친 뒤 signal을 돌려준다.
  MoE 층마다 왕복 한 번으로, 이 모드의 주 비용이다: 마이크로벤치마크에서 ~130 us, 디코드 스텝 안에서는 ~300 us
  (전문가가 전부 메모리에 있을 때 스텝당 동기화 40번은 31.7 ms, 2번은 17.9 ms). CPU가 쓴 플래그를 GPU 커널이 spin하며
  기다리는 방식은 동작하지 않고(커맨드 버퍼 안에서는 양쪽 모두 상대의 쓰기를 못 봄), GPU가 메모리에 쓴 플래그도
  이벤트보다 빠르지 않았으며, 인코더마다 `useResources` 대신 `MTLResidencySet`(큐 또는 커맨드 버퍼마다)을 쓰면 훨씬
  느렸다.
- **다음 층 예측**: 동기화 때 GPU는 다음 층의 라우터를 이 층의 MoE 입력에도 적용해 두고(`xcPredictEnc`, `bIdsP`),
  CPU는 signal을 돌려준 뒤 그 전문가들을 백그라운드에서 읽기 시작한다(`xcPrefetchIds`). 디코드의 대기 로드가 절반으로
  준다(`FQ_XC_NO_PREDICT=1`로 끔).
- **고정(pinned) 층**: 디코드 MoE 호출 4096번의 워밍업 뒤 미스가 가장 많았던 층들을 고정한다. 그 층의 전문가 256개를
  전부 두고(백그라운드에서 동기화마다 12개씩 채움) 내보내지 않으며, 다 차면 그 층의 MoE는 왕복 없이 돈다. 층 수는
  나머지 층마다 전문가 절반씩을 LRU 몫으로 남기는 만큼(24 GB에서 41층 중 18–19층, `FQ_XC_PIN=N`으로 지정).
  라우팅 기록 시뮬레이션에서 미스 순 선택이 앞쪽·등간격·무작위 층보다 나았다. 디코드에서 층별로 쓰이는 전문가가
  256개 중 219–253개라, 다른 층의 미스가 조금 늘어나는 대신 동기화가 ~45% 준다.
- **prefill** (CPU 라우팅, `moePrefill`): 층의 커널을 인코딩하기 전에 청크에 필요한 전문가를 올리고, GPU가 이 층을
  계산하는 동안 다음 층 전문가 전부를 백그라운드에서 읽는다(`xcPrefetch`, 별도 스레드 풀). 내장 SSD에서는 읽기가
  계산 뒤로 숨는다.
- **교체 정책**: 디코드 크기 호출은 LRU, prefill 호출은 가장 최근에 쓴 것부터 내보낸다(풀보다 큰 전체 전문가를 층마다
  훑으면 LRU는 매번 미스). 라우팅 기록으로 시뮬레이션한 결과 디코드에서는 LRU가 LFU·감쇠 빈도 방식보다 나았다.
- **전문가 파일**: 처음 쓸 때 전문가 가중치를 `--expert-cache-dir`(기본 `~/Library/Caches/fastqwen`)의
  `experts-<hash>.bin`(슬롯 크기 레코드, 본 층 + MTP 층, 33 GB)에 복사한다. 미스는 `F_NOCACHE`로 1 MB 세 번을 병렬로
  읽는다. 측정: 내장 SSD 단일 스레드 5 GB/s, 동시 3개 이상 13.5 GB/s, 외장 USB SSD 0.9 GB/s(디코드 미스와 prefill
  재로드 모두 읽기에 묶였던 원인).
- 설계 근거가 된 라우팅 통계(`FQ_EXPERT_LOG`, 37k 프롬프트 + 생성 1.7k 토큰): 37k 프롬프트는 전문가의 99.3%를 쓰고,
  답변 하나는 53–73%. 가장 적게 쓰인 10%를 지우면 (토큰, 층) 라우팅의 13–49%가 바뀌므로 전문가 삭제는 불가. 24 GB
  LRU 풀은 디코드 조회의 98–99%를 맞춘다.

## 검증
- `ref/qwen4_ref.py`: NumPy 전체 시퀀스 레퍼런스 (`FP8_DENSE=main|all` 로 FP8 재양자화 에뮬레이션).
- `ref/make_tiny.py`: 같은 레이아웃의 작은 랜덤 체크포인트 (`ref/tiny`; `ref/tiny2` = head dim 128·shared=routed inter 로 융합 경로 검증; 실제 차원 4층 `ref/bench4`).
- `ref/tiny3` = head_dim 256·GQA 8 (실제 어텐션 형태), `scripts/misalign.py` 로 실제 체크포인트처럼 8바이트 어긋난 사본(`tiny2m`, `tiny3m`) 생성해 검증.
- 65 536 위치 긴 컨텍스트: Metal(C++/Swift) vs CPU 엔진 — 중앙값 상대오차 2.6e-6, argmax 100% (QSA top-k 근소 동점 4건만 국소 차이).
- 실제 모델: C++ Metal / Swift / C++ CPU 로짓 상대오차 ≤ 3.2e-5, argmax 100%.
- 결정성: 같은 입력은 매 실행 비트 단위 동일 (`--fp8-dense main/all` 에서 재양자화 버퍼를 `useResources` 로 상주시키도록 수정 —
  전문가 포인터 테이블로만 접근되는 shared expert 가중치가 비상주라 긴 디코드에서 비결정적이던 버그). 95 토큰 디코드에서 CPU 엔진과 비교:
  융합 경로 끔(`FQ_NOFUSE`) 시 max rel 5.9e-5, 융합 경로는 한 위치의 라우팅 근소 동점이 뒤집혀 이후 위치 차이(argmax 98.9%) — 수치 잡음 수준.
- `ref/compare.py ref.npy engine.bin`: 120 토큰에서 두 엔진 모두 디코드/청크 프리필/FP8-dense 전부 max rel ≈ 2e-4, argmax 100% 일치.
- 토크나이저: tiktoken과 3개 파일(3 493 토큰 포함) 완전 일치.
- 비전 타워: `ref/vision_ref.py`(`Qwen4MoeVisionModel`의 NumPy 이식, float64)와 실제 가중치의 Metal 인코더 비교:
  상대 오차 1.0e-3 / 1.5e-3 (112, 418토큰), 토큰별 코사인 최소 0.99992. 전체 경로에서 이미지 속 글자를 정확히 읽고
  (영수증 OCR) 좌우와 색도 맞힌다(`tests/server_test.py --vision`).

## 벤치마크 (ref/bench4: 실제 차원, 4층)

초기 개발 단계의 측정이다. 현재 프리필 수치는 [속도를 위한 설계](#속도를-위한-설계)의 표를 본다.

| 디코드 tok/s | BF16 원본 | `--fp8-dense main` | `--fp8-dense all` |
|---|---|---|---|
| C++ Metal (기본) | 167 | 270 | 280 |
| Swift Metal | 164 | 262 | 270 |
| C++ CPU (`--backend cpu`) | 115 | 144 | 147 |

프리필 (~400 토큰): Metal ≈ 1150 tok/s (BF16) / 1450 tok/s (FP8), CPU ≈ 860–890 tok/s.

40층 디코드 GPU 시간 (`FQ_BENCH_LAYERS=40`, 층당): BF16 455 µs, main 335 µs, all 305 µs.
→ 실제 40층 모델 추정 ≈ 13.4 ms + lm_head 1.7 ms ≈ **66 tok/s (main) / 72 tok/s (all)**.

### 실제 모델 디코드 한계
1토큰 디코드 GPU 시간 15.9 ms (`FQ_TIMING=1`), 토큰당 읽기 ≈ 3.68 GB(dense, main) + 1.0 GB(전문가 8개) ⇒ **≈295 GB/s, 메모리 대역폭 한계**.
더 빠르려면 읽는 바이트를 줄여야 함 (`--fp8-dense all`, MTP).

### 실제 모델 64k 컨텍스트 (프롬프트 65 536 토큰 + 디코드 1024, 프리필 최적화 이전 측정)
| | 프리필 | 64k 이후 디코드 |
|---|---|---|
| C++ `--fp8-dense none` | 371 tok/s (177 s) | 39.9 tok/s |
| C++ `--fp8-dense main` | 275 tok/s (238 s, 첫 실행 — 외장 디스크 콜드 페이지) | 52.5 tok/s |
| Swift `--fp8-dense main` | 365 tok/s (180 s) | 51.8 tok/s |

64k 토큰 생성 (C++ main, MTP 없음, 36토큰 프롬프트, 8192토큰마다 측정 — 57k에서 중단):

| 누적 생성 (컨텍스트) | 구간 tok/s | 평균 tok/s |
|---|---|---|
| 8k | 43.3 | 43.3 |
| 16k | 45.2 | 44.2 |
| 24k | 51.3 | 46.4 |
| 32k | 55.2 | 48.3 |
| 40k | 57.6 | 49.9 |
| 49k | 57.2 | 51.0 |
| 57k | 56.8 | 51.8 |

초반 구간이 느린 것은 시스템 부하/발열 영향이며, 컨텍스트가 길어져도 속도는 거의 일정합니다
(DeltaNet 30층은 상태 크기 고정, full-attention 10층은 QSA로 top-k 토큰만 어텐션).

### 긴 컨텍스트 (Metal)
- **QSA 점수 병렬화** (`qsa_score`): (그룹 블록 × 쿼리) 그리드, 쿼리 헤드는 threadgroup 메모리. 1024 쿼리 단위 서브배치로 점수 버퍼 크기 고정.
- **Radix top-k** (`qsa_select`): 4패스 8비트 히스토그램 + simdgroup prefix scan (기존 32회 이진탐색 대체), 동점은 낮은 인덱스.
- **GQA 공유 어텐션** (`attn_gqa`): (t, kv head, split) 스레드그룹, 16토큰 K/V 타일을 한 번 로드해 8개 쿼리 헤드가 공유.
- **Flash-decoding split**: 디코드 시 선택된 ~2k 키를 최대 32개 스레드그룹으로 분할 후 `attn_combine` 으로 병합.
- RoPE는 `precise::sin/cos` (64k+ 위치에서 fast-math 범위 축소 오차 방지).
- 프리필 청크 기본 4096 (MoE 전문가 가중치 재사용 ↑).
- 실제 체크포인트 텐서는 8바이트 정렬뿐 → 가중치 벡터를 8바이트 2회 로드 (속도 차이 없음). 로드 중에는 샤드를 통째로 감싸고, FP8 재양자화 뒤 `compactWeights`가 GPU가 계속 읽는 텐서만 같은 매핑의 페이지 정렬 뷰로 다시 감싼다(뷰 156개, 41 GB → 34.7 GB). 가중치와 전문가 포인터 테이블을 새 뷰로 옮기고, 더 이상 쓰지 않는 BF16 원본은 `madvise`로 내보낸다. n-gram 테이블(20 GB)과 토큰 임베딩(BF16 1 GB, 패스마다 필요한 행만 CPU에서 작은 스테이징 버퍼로 복사)은 GPU에 매핑하지 않음.

### 디코드 최적화 (Metal)
- **Hyper-connection 융합**: RMSNorm을 선형성으로 GEMV에 접어 넣음 (`hc_down`: norm+down+inject+SiLU, `hc_up_mix`: up+sigmoid+mix) — 6 dispatch → 2.
- **Shared expert를 routed 슬롯 K로**: FP8 shared expert를 포인터 테이블 9번째 전문가로 → `moe_gate_up`/`moe_down` 한 번에 9개.
- **레지스터 상주 DeltaNet 재귀** (`dn_recurrent_reg`): 헤드당 1024 스레드, 상태를 호출당 1회 읽기/쓰기, q/k L2 norm 내장.
- **Split-K GEMV**: 출력 행이 적은 투영(라우터, HC down, k/v, shared)은 행당 스레드그룹 1개.
- **동시 디스패치**: 같은 입력을 읽는 투영(q/k/v/idx, qkv/z/b/a, router/shared gate)은 barrier 없이 겹쳐 실행.
- `moe_down` 포인터 테이블을 threadgroup 메모리에 캐시, 라우터 top-k는 simdgroup 리덕션.

## 디버그 환경 변수

| 변수 | 효과 |
|---|---|
| `FQ_TIMING=1` | 디코드 wall / 인코딩 / GPU 시간 (`--expert-cache`면 전문가 로드와 동기화도) |
| `FQ_PROF=1` | 단계별 GPU 시간 |
| `FQ_PROF=prefill` | 프리필 단계별 경과 시간 (토큰당) |
| `FQ_BENCH_LAYERS=N [FQ_BENCH_ONLY=hc\|dn\|moe\|...]` | 종료 시 디코드 N층(또는 한 단계만)의 GPU 시간 측정 |
| `FQ_NOFUSE=1`, `FQ_FUSE_OFF=hc,slot,dn,gqa`, `FQ_SERIAL=1` | 융합 디코드 경로 전부 / 일부 끄기, 동시 디스패치 대신 직렬 |
| `FQ_GEMM_TC=0`, `FQ_MOE_GROUPED=0`, `FQ_DN_CHUNK=0`, `FQ_ATTN_MMA=0` | 프리필 최적화를 하나씩 끔 (텐서 연산 GEMM, 그룹 MoE, 청크 DeltaNet, 행렬곱 어텐션) |
| `FQ_ATTN_SKIP=1\|2\|4` | QSA 점수 / 선택 / 어텐션 건너뛰기 (시간 측정용, 출력은 틀림) |
| `FQ_METAL3=1` | 커널을 Metal 3.1로 컴파일 (텐서 연산 없음) |
| `FQ_LOGIT_MB=N` | `--dump`에서 쓰는 all-logits 버퍼 상한 (기본 64) |
| `FQ_PLE_IO=N`, `FQ_NO_PREFETCH=1`, `FQ_PLE_STAT=1` | n-gram 테이블: I/O 스레드 수 (0 = 순차), 미리 읽기 끔, 읽기 통계 |
| `FQ_MTP_EVAL=1` | teacher-forced MTP 초안 정확도 |
| `FQ_EXPERT_LOG=FILE` | CPU 라우팅 MoE 호출마다 선택(층, T, id, 가중치)을 추가 기록. `FQ_MOE_DEC_T=0`이면 모든 호출 |
| `FQ_XC_PRELOAD=1` | `--expert-cache`: 로드 때 풀을 층 단위로 들어가는 만큼 채움 |
| `FQ_XC_PIN=N` | `--expert-cache`: 자동 선택 대신 고정(동기화 없는) 층 수. 0 = 없음 |
| `FQ_XC_NO_PREDICT=1` | `--expert-cache`: 디코드의 다음 층 예측 프리페치 끔 |
| `FQ_NO_COMPACT=1` | 샤드 전체를 GPU 뷰로 유지(`compactWeights` 생략), 메모리 비교용 |
| `FQ_FAIL_GPU=N[,M...]` | 기다린 GPU 커맨드 버퍼 중 N번째(M번째, ...)를 실패시켜 GPU 오류 복구 경로를 시험 |
