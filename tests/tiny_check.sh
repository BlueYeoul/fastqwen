#!/usr/bin/env bash
# Numerical regression check on the small random checkpoints (ref/tiny*): per-position logits of the Metal engine
# (decode and chunked prefill) against the NumPy reference (ref/qwen4_ref.py output, ref/<model>/ref120.npy).
# Tensor-op GEMMs are turned off (FQ_GEMM_TC=0): they stage activations in half precision, which flips routing in
# these tiny random models (not a bug; the real model is checked by perplexity instead).
#   tests/tiny_check.sh            # exit status 1 if any case exceeds rel 1e-2
set -uo pipefail
cd "$(dirname "$0")/.."
BIN=${BIN:-cpp/build/fastqwen-cpp}
PY=${PY:-ref/.venv/bin/python}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
IDS=$(cat ref/tiny/ids120.txt)
fail=0
for M in tiny tiny2 tiny3 tiny2m tiny3m; do
  if [ ! -f "ref/$M/model.safetensors.index.json" ]; then
    echo "$M: not generated, skipped (ref/make_tiny.py + ref/qwen4_ref.py)"
    continue
  fi
  for mode in decode prefill; do
    args=()
    [ "$mode" = prefill ] && args=(--prefill --chunk 37)
    FQ_GEMM_TC=0 "$BIN" -m "ref/$M" --test-ids "$IDS" --dump "$TMP/o.bin" ${args[@]+"${args[@]}"} 2>/dev/null
    ref="ref/$M/ref120.npy"
    [ -f "$ref" ] || ref="ref/$M/ref_logits.npy"
    out=$("$PY" ref/compare.py "$ref" "$TMP/o.bin") || fail=1
    printf '%-7s %-8s %s\n' "$M" "$mode" "$(echo "$out" | head -1 | sed 's/.*o.bin: //')"
  done
done
[ $fail = 0 ] && echo "tiny_check: all PASS" || echo "tiny_check: FAILED"
exit $fail
