#!/usr/bin/env python3
"""Test helper: copy a safetensors model dir, padding each shard header so tensor data starts at 8 (mod 16),
like the released Qwen4 checkpoint. usage: misalign.py SRC DST"""
import json, os, shutil, struct, sys
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if f.startswith('.'):
        continue
    sp, dp = os.path.join(src, f), os.path.join(dst, f)
    if not f.endswith('.safetensors'):
        shutil.copy(sp, dp)
        continue
    with open(sp, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]
        hdr = fh.read(n).rstrip(b' ')
        data = fh.read()
    pad = (8 - (8 + len(hdr)) % 16) % 16
    hdr += b' ' * pad
    assert (8 + len(hdr)) % 16 == 8
    with open(dp, 'wb') as fh:
        fh.write(struct.pack('<Q', len(hdr)) + hdr + data)
