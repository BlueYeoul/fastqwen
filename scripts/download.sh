#!/bin/bash
# Lock-free, resumable parallel download of Qwen/Qwen4-35B-A3B-FP8 (works on exFAT, where `hf download` hangs on file locks).
set -u
REPO="Qwen/Qwen4-35B-A3B-FP8"
DEST="${1:-$(dirname "$0")/../Qwen4-35B-A3B-FP8}"
JOBS="${JOBS:-6}"
mkdir -p "$DEST"
LIST=$(curl -sL "https://huggingface.co/api/models/$REPO/tree/main" | python3 -I -c "import json,sys; [print(f['path'], f.get('size',0)) for f in json.load(sys.stdin) if f['type']=='file']")
fetch() {
  local path="$1" size="$2" dest="$3" repo="$4"
  local out="$dest/$path"
  if [ -f "$out" ] && [ "$(stat -f %z "$out")" = "$size" ]; then echo "ok   $path"; return 0; fi
  for try in 1 2 3 4 5 6 7 8; do
    curl -sSL --fail -C - --retry 5 --retry-delay 3 -o "$out" "https://huggingface.co/$repo/resolve/main/$path" && \
      [ "$(stat -f %z "$out")" = "$size" ] && { echo "done $path"; return 0; }
    # curl -C - fails with 416 if file is already complete-but-wrong; restart that file
    [ -f "$out" ] && [ "$(stat -f %z "$out")" -gt "$size" ] && rm -f "$out"
    sleep 2
  done
  echo "FAIL $path"; return 1
}
export -f fetch
echo "$LIST" | xargs -P "$JOBS" -L 1 bash -c 'fetch "$0" "$1" "'"$DEST"'" "'"$REPO"'"'
echo "ALL FINISHED"
