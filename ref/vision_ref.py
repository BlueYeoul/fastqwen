"""
NumPy reference for the Qwen4-MoE vision tower (patch embed + interpolated position grid + 27 ViT blocks with 2D
rotary attention + 2x2 patch merger), ported from transformers/models/qwen4_moe/modeling_qwen4_moe.py
(Qwen4MoeVisionModel). Validates the Metal encoder on the real checkpoint's BF16 vision weights.

usage:
  fastqwen-cpp -m DIR --vision-dump IMAGE /tmp/v      # writes /tmp/v.patches.bin and /tmp/v.feat.bin
  python vision_ref.py DIR /tmp/v
"""
import json, math, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_ref import ST  # noqa: E402


def layernorm(x, w, b, eps=1e-6):
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + eps) * w + b


def gelu_tanh(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_erf(x):
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2)))


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def main():
    d, prefix = sys.argv[1], sys.argv[2]
    cfg = json.load(open(os.path.join(d, "config.json")))["vision_config"]
    raw = np.fromfile(prefix + ".patches.bin", dtype=np.uint8)
    gh, gw = np.frombuffer(raw[:8], dtype=np.int32)
    px = np.frombuffer(raw[8:], dtype=np.float32).reshape(gh * gw, -1).astype(np.float64)
    got = np.fromfile(prefix + ".feat.bin", dtype=np.float32)
    st = ST(d)
    P = "model.visual."
    f = lambda k: st.f(P + k).astype(np.float64)
    D, nh, m = cfg["hidden_size"], cfg["num_heads"], cfg["spatial_merge_size"]
    hd = D // nh
    N = gh * gw

    # patch embed: Conv3d with kernel == stride == (temporal, patch, patch) is a linear map of the flattened patch
    x = px @ f("patch_embed.proj.weight").reshape(D, -1).T + f("patch_embed.proj.bias")

    # merge-block order of the (row, col) patch grid
    hpos = np.arange(gh)[:, None].repeat(gw, 1).reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)
    wpos = np.arange(gw)[None, :].repeat(gh, 0).reshape(gh // m, m, gw // m, m).transpose(0, 2, 1, 3).reshape(-1)

    # learned position grid, bilinear interpolation with align_corners=True
    side = int(cfg["num_position_embeddings"] ** 0.5)
    pe = f("pos_embed.weight").reshape(side, side, D)
    hs = np.linspace(0, side - 1, gh)
    ws = np.linspace(0, side - 1, gw)
    y0 = np.floor(hs).astype(int); x0 = np.floor(ws).astype(int)
    y1 = np.minimum(y0 + 1, side - 1); x1 = np.minimum(x0 + 1, side - 1)
    dy = (hs - y0)[:, None, None]; dx = (ws - x0)[None, :, None]
    grid = (pe[y0][:, x0] * (1 - dy) * (1 - dx) + pe[y0][:, x1] * (1 - dy) * dx +
            pe[y1][:, x0] * dy * (1 - dx) + pe[y1][:, x1] * dy * dx)  # [gh, gw, D]
    x = x + grid[hpos, wpos]

    # 2D axial rope: inv_freq over head_dim/2, angles = [h * inv, w * inv], duplicated over the two halves
    theta = (cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0)
    sd = hd // 2
    inv = 1.0 / theta ** (np.arange(0, sd, 2) / sd)
    ang = np.concatenate([hpos[:, None] * inv, wpos[:, None] * inv], -1)  # [N, hd/2]
    ang = np.concatenate([ang, ang], -1)
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]

    for i in range(cfg["depth"]):
        b = f"blocks.{i}."
        h = layernorm(x, f(b + "norm1.weight"), f(b + "norm1.bias"))
        qkv = (h @ f(b + "attn.qkv.weight").T + f(b + "attn.qkv.bias")).reshape(N, 3, nh, hd)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        o = np.empty((N, nh, hd))
        for hh in range(nh):
            s = q[:, hh] @ k[:, hh].T / math.sqrt(hd)
            s = np.exp(s - s.max(-1, keepdims=True))
            o[:, hh] = (s / s.sum(-1, keepdims=True)) @ v[:, hh]
        x = x + o.reshape(N, D) @ f(b + "attn.proj.weight").T + f(b + "attn.proj.bias")
        h = layernorm(x, f(b + "norm2.weight"), f(b + "norm2.bias"))
        h = gelu_tanh(h @ f(b + "mlp.linear_fc1.weight").T + f(b + "mlp.linear_fc1.bias"))
        x = x + h @ f(b + "mlp.linear_fc2.weight").T + f(b + "mlp.linear_fc2.bias")
        print(f"block {i}: |x| max {np.abs(x).max():.1f}", end="\r", flush=True)
    print()

    h = layernorm(x, f("merger.norm.weight"), f("merger.norm.bias")).reshape(N // (m * m), -1)
    h = gelu_erf(h @ f("merger.linear_fc1.weight").T + f("merger.linear_fc1.bias"))
    ref = h @ f("merger.linear_fc2.weight").T + f("merger.linear_fc2.bias")

    got = got.reshape(ref.shape)
    err = np.abs(got - ref)
    cs = (got * ref).sum(-1) / (np.linalg.norm(got, axis=-1) * np.linalg.norm(ref, axis=-1))
    print(f"grid {gh}x{gw} -> {ref.shape[0]} tokens x {ref.shape[1]}")
    print(f"max|ref| {np.abs(ref).max():.3f}  max|d| {err.max():.4e}  mean|d| {err.mean():.4e}  "
          f"rel(fro) {np.linalg.norm(got - ref) / np.linalg.norm(ref):.4e}  min cos {cs.min():.6f}")


if __name__ == "__main__":
    main()
