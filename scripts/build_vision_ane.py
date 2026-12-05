#!/usr/bin/env python3
"""Build the vision tower as a Core ML package for the Apple Neural Engine (experimental: fastqwen --vision-backend).

The graph is written directly with coremltools' MIL builder from the checkpoint's safetensors (no PyTorch, no model
repository code). FP16 throughout. One function per patch-count bucket, sharing the weights; images are padded to the
next bucket and the padding is masked out of the attention.

Inputs per function (computed on the CPU by fastqwen, like the Metal path):
  patches [N, 1536]   pos [N, 1152] (interpolated position grid)   cos, sin [N, 1, 72] (2D rope)
  mask [1, 1, N] (0 = patch, -1e4 = padding)
Output: feat [N/4, 2048]

coremltools needs Python <= 3.13:
  uv venv -p 3.12 /tmp/fq-coreml && uv pip install -p /tmp/fq-coreml coremltools numpy ml_dtypes
  /tmp/fq-coreml/bin/python scripts/build_vision_ane.py Qwen4-35B-A3B-FP8 Qwen4-35B-A3B-FP8/vision-ane.mlpackage
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from qwen4_ref import ST  # noqa: E402

D, NH, HD, PATCH_IN = 1152, 16, 72, 1536
LN_SCALE = 1.0 / 64  # LayerNorm of x/64: the residual stream reaches ~1e4, whose square overflows fp16


def build(st, N, qblock, rope_mode, depth):
    P = "model.visual."
    h16 = lambda k: st.f(P + k).astype(np.float16)
    # rotate_half as a linear map on a head: [x1, x2] -> [-x2, x1]
    R = np.zeros((HD, HD), np.float32)
    R[np.arange(HD // 2) + HD // 2, np.arange(HD // 2)] = -1
    R[np.arange(HD // 2), np.arange(HD // 2) + HD // 2] = 1

    def layernorm(x, w, b):
        xs = mb.mul(x=x, y=np.float16(LN_SCALE))
        return mb.layer_norm(x=xs, axes=[-1], gamma=w, beta=b, epsilon=np.float16(1e-7))

    def rot_weights(w, b):  # rows of one projection (q or k), [D_out = NH*HD, D_in]: rotate_half folded in
        wr = np.einsum("hjd,jk->hkd", w.reshape(NH, HD, -1).astype(np.float32), R).reshape(NH * HD, -1)
        br = (b.reshape(NH, HD).astype(np.float32) @ R).reshape(-1)
        return wr.astype(np.float16), br.astype(np.float16)

    specs = [mb.TensorSpec(shape=(N, PATCH_IN), dtype=types.fp16), mb.TensorSpec(shape=(N, D), dtype=types.fp16),
             mb.TensorSpec(shape=(N, 1, HD), dtype=types.fp16), mb.TensorSpec(shape=(N, 1, HD), dtype=types.fp16),
             mb.TensorSpec(shape=(1, 1, N), dtype=types.fp16)]

    @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
    def prog(patches, pos, cos, sin, mask):
        x = mb.linear(x=patches, weight=h16("patch_embed.proj.weight").reshape(D, -1),
                      bias=h16("patch_embed.proj.bias"))
        x = mb.add(x=x, y=pos)
        for i in range(depth):
            b = f"blocks.{i}."
            h = layernorm(x, h16(b + "norm1.weight"), h16(b + "norm1.bias"))
            W, B = h16(b + "attn.qkv.weight"), h16(b + "attn.qkv.bias")
            heads = lambda t: mb.reshape(x=t, shape=[N, NH, HD])
            if rope_mode == "fold":  # q, k, v, rot(q), rot(k) as five linears: no slicing of the activations
                q, k, v = (heads(mb.linear(x=h, weight=W[j * D:(j + 1) * D], bias=B[j * D:(j + 1) * D]))
                           for j in range(3))
                qr = heads(mb.linear(x=h, weight=rot_weights(W[:D], B[:D])[0], bias=rot_weights(W[:D], B[:D])[1]))
                kr = heads(mb.linear(x=h, weight=rot_weights(W[D:2 * D], B[D:2 * D])[0],
                                     bias=rot_weights(W[D:2 * D], B[D:2 * D])[1]))
                q = mb.add(x=mb.mul(x=q, y=cos), y=mb.mul(x=qr, y=sin))
                k = mb.add(x=mb.mul(x=k, y=cos), y=mb.mul(x=kr, y=sin))
            else:  # fused qkv, rotate_half by slicing
                qkv = mb.reshape(x=mb.linear(x=h, weight=W, bias=B), shape=[N, 3, NH, HD])
                part = lambda j: mb.squeeze(x=mb.slice_by_index(x=qkv, begin=[0, j, 0, 0], end=[N, j + 1, NH, HD]),
                                            axes=[1])
                q, k, v = part(0), part(1), part(2)

                def rope(t):
                    a = mb.slice_by_index(x=t, begin=[0, 0, 0], end=[N, NH, HD // 2])
                    c = mb.slice_by_index(x=t, begin=[0, 0, HD // 2], end=[N, NH, HD])
                    rot = mb.concat(values=[mb.mul(x=c, y=np.float16(-1)), a], axis=-1)
                    return mb.add(x=mb.mul(x=t, y=cos), y=mb.mul(x=rot, y=sin))
                q, k = rope(q), rope(k)
            q = mb.transpose(x=mb.mul(x=q, y=np.float16(1 / np.sqrt(HD))), perm=[1, 0, 2])  # [NH, N, HD]
            k = mb.transpose(x=k, perm=[1, 2, 0])  # [NH, HD, N]
            v = mb.transpose(x=v, perm=[1, 0, 2])
            outs = []
            for q0 in range(0, N, qblock or N):
                qb = q if not qblock or qblock >= N else mb.slice_by_index(x=q, begin=[0, q0, 0],
                                                                          end=[NH, min(N, q0 + qblock), HD])
                s = mb.add(x=mb.matmul(x=qb, y=k), y=mask)
                outs.append(mb.matmul(x=mb.softmax(x=s, axis=-1), y=v))
            o = outs[0] if len(outs) == 1 else mb.concat(values=outs, axis=1)
            o = mb.reshape(x=mb.transpose(x=o, perm=[1, 0, 2]), shape=[N, D])
            x = mb.add(x=x, y=mb.linear(x=o, weight=h16(b + "attn.proj.weight"), bias=h16(b + "attn.proj.bias")))
            h = layernorm(x, h16(b + "norm2.weight"), h16(b + "norm2.bias"))
            h = mb.gelu(x=mb.linear(x=h, weight=h16(b + "mlp.linear_fc1.weight"), bias=h16(b + "mlp.linear_fc1.bias")),
                        mode="TANH_APPROXIMATION")
            x = mb.add(x=x, y=mb.linear(x=h, weight=h16(b + "mlp.linear_fc2.weight"),
                                        bias=h16(b + "mlp.linear_fc2.bias")))
        h = mb.reshape(x=layernorm(x, h16("merger.norm.weight"), h16("merger.norm.bias")), shape=[N // 4, 4 * D])
        h = mb.gelu(x=mb.linear(x=h, weight=h16("merger.linear_fc1.weight"), bias=h16("merger.linear_fc1.bias")),
                    mode="EXACT")
        return mb.linear(x=h, weight=h16("merger.linear_fc2.weight"), bias=h16("merger.linear_fc2.bias"), name="feat")

    return ct.convert(prog, convert_to="mlprogram", minimum_deployment_target=ct.target.macOS15,
                      compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_AND_NE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out", help="output .mlpackage")
    ap.add_argument("--buckets", default="64,256,576,1024",
                    help="image tokens per bucket (patches = 4 x tokens); images above the last use the GPU")
    ap.add_argument("--qblock", type=int, default=512, help="attention query block (rows per softmax)")
    ap.add_argument("--rope", choices=["fold", "slice"], default="slice", help=argparse.SUPPRESS)
    ap.add_argument("--depth", type=int, default=27, help=argparse.SUPPRESS)
    a = ap.parse_args()
    st = ST(a.model)
    buckets = sorted(int(b) for b in a.buckets.split(","))
    tmp = tempfile.mkdtemp()
    try:
        paths = []
        for t in buckets:
            p = os.path.join(tmp, f"t{t}.mlpackage")
            build(st, 4 * t, a.qblock, a.rope, a.depth).save(p)
            paths.append((t, p))
            print(f"built bucket {t} tokens ({4 * t} patches)", flush=True)
        if len(paths) == 1:
            shutil.rmtree(a.out, ignore_errors=True)
            shutil.move(paths[0][1], a.out)
        else:  # one package, one function per bucket, weights shared
            desc = ct.utils.MultiFunctionDescriptor()
            for t, p in paths:
                desc.add_function(p, src_function_name="main", target_function_name=f"t{t}")
            desc.default_function_name = f"t{buckets[-1]}"
            shutil.rmtree(a.out, ignore_errors=True)
            ct.utils.save_multifunction(desc, a.out)
        print(f"saved {a.out}: buckets {buckets} tokens")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
