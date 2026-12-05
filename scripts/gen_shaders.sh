#!/bin/sh
# Regenerate swift/Sources/FastQwenKit/Shaders.swift from metal/kernels.metal (the single shader source).
cd "$(dirname "$0")/.."
{ echo "// GENERATED from metal/kernels.metal by scripts/gen_shaders.sh — edit that file, not this one."
  echo 'let metalSource = #"""'; cat metal/kernels.metal; echo '"""#'; } > swift/Sources/FastQwenKit/Shaders.swift
