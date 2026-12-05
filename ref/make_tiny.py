"""Generate a tiny random Qwen4-MoE checkpoint with the exact tensor names/dtypes/layout of Qwen4-35B-A3B-FP8.
Dimensions deliberately include partial 128-blocks for the FP8 expert weights, and a short indexer budget so
sparse (QSA) selection is exercised within a few dozen tokens.

usage: python make_tiny.py <out_dir>
"""
import json, math, os, struct, sys
import numpy as np
import ml_dtypes

rng = np.random.default_rng(0)
out = sys.argv[1]
os.makedirs(out, exist_ok=True)

C = dict(
    hidden_size=256, hc_count=4, hc_lowrank=48, head_dim=64, num_attention_heads=4, num_key_value_heads=2,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=48,
    linear_conv_kernel_dim=4, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=160,
    shared_expert_intermediate_size=96, num_hidden_layers=8, full_attention_interval=4, vocab_size=512,
    eos_token_id=500, bos_token_id=500, rms_norm_eps=1e-6, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
    make_ngram_vocab_size_divisible_by=64, ple_embed_dim=256, ple_conv_kernel_size=4, ple_layer_ids=[2], seed=1234,
    split_ngram_parts=4, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=8,
    indexer_compress_ratio=4, output_gate_type="sigmoid", hidden_act="silu", norm_topk_prob=True,
    rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default",
                     "mrope_interleaved": True, "mrope_section": [11, 11, 10]},
    partial_rotary_factor=0.25, tie_word_embeddings=False, model_type="qwen4_moe_text",
)
if os.environ.get("TINY_OVERRIDE"):
    C.update(json.loads(os.environ["TINY_OVERRIDE"]))
C["layer_types"] = ["full_attention" if (i + 1) % C["full_attention_interval"] == 0 else "linear_attention"
                    for i in range(C["num_hidden_layers"])]

T = {}
hs, hc = C["hidden_size"], C["hc_count"]
P = "model.language_model."


def bf16(a):
    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)


def lin(name, o, i, scale=1.0):
    T[name] = bf16(rng.standard_normal((o, i), dtype=np.float32) * np.float32(scale / math.sqrt(i)))


def norm(name, n, s=0.1):
    T[name] = bf16(rng.standard_normal(n) * s)


def fp8_block(name, o, i):
    w = rng.standard_normal((o, i), dtype=np.float32) / np.float32(math.sqrt(i))
    bo, bi = math.ceil(o / 128), math.ceil(i / 128)
    wp = np.zeros((bo * 128, bi * 128), np.float32)
    wp[:o, :i] = w
    blk = wp.reshape(bo, 128, bi, 128)
    s = (np.abs(blk).max(axis=(1, 3)) / 448.0).astype(np.float32)
    s[s == 0] = 1
    q = (blk / s[:, None, :, None]).reshape(bo * 128, bi * 128)[:o, :i].astype(ml_dtypes.float8_e4m3fn)
    T[name + ".weight"] = q
    T[name + ".weight_scale_inv"] = s


def gated_residual(pre, combine=True):
    norm(pre + "hc_norm.weight", hc * hs)
    lin(pre + "input_mix_weight_down.weight", C["hc_lowrank"], hc * hs, 2.0)
    lin(pre + "input_mix_weight_up.weight", hc * hs, C["hc_lowrank"], 2.0)
    if combine:
        lin(pre + "block_inject_weight.weight", hc, hc * hs, 2.0)


# PLE helpers copied from the HF implementation
MASK64 = (1 << 64) - 1


def splitmix64(v):
    v = (v + 0x9E3779B97F4A7C15) & MASK64
    v = ((v ^ (v >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    v = ((v ^ (v >> 27)) * 0x94D049BB133111EB) & MASK64
    return (v ^ (v >> 31)) & MASK64


def multipliers(V, n, li, seed):
    mm = ((1 << 63) - 1) // max(V, 1)
    hb = max(1, mm // 2)
    base = seed + 10007 * li
    return [2 * (splitmix64((base + 0x9E3779B97F4A7C15 * (i + 1)) & MASK64) % hb) + 1 for i in range(n)]


def is_prime(v):
    if v < 2: return False
    if v % 2 == 0: return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


T[P + "embed_tokens.weight"] = bf16(rng.standard_normal((C["vocab_size"], hs)))
T["lm_head.weight"] = bf16(rng.standard_normal((C["vocab_size"], hs)) / math.sqrt(hs))
gated_residual(P + "hyper_connection_mixer.", combine=False)

for l in range(C["num_hidden_layers"]):
    L = P + f"layers.{l}."
    gated_residual(L + "attn_hyper_connection.")
    gated_residual(L + "mlp_hyper_connection.")
    if C["layer_types"][l] == "linear_attention":
        A = L + "linear_attn."
        kd = C["linear_num_key_heads"] * C["linear_key_head_dim"]
        vd = C["linear_num_value_heads"] * C["linear_value_head_dim"]
        lin(A + "in_proj_qkv.weight", 2 * kd + vd, hs)
        lin(A + "in_proj_z.weight", vd, hs)
        lin(A + "in_proj_b.weight", C["linear_num_value_heads"], hs)
        lin(A + "in_proj_a.weight", C["linear_num_value_heads"], hs)
        T[A + "conv1d.weight"] = bf16(rng.standard_normal((2 * kd + vd, 1, 4)) * 0.5)
        T[A + "A_log"] = bf16(np.log(rng.uniform(0.5, 8, C["linear_num_value_heads"])))
        T[A + "dt_bias"] = bf16(rng.uniform(-1, 1, C["linear_num_value_heads"]))
        T[A + "norm.weight"] = bf16(1 + 0.1 * rng.standard_normal(C["linear_value_head_dim"]))
        lin(A + "out_proj.weight", hs, vd)
    else:
        A = L + "self_attn."
        hd, nh, nkv = C["head_dim"], C["num_attention_heads"], C["num_key_value_heads"]
        lin(A + "q_proj.weight", nh * hd * 2, hs)
        lin(A + "k_proj.weight", nkv * hd, hs)
        lin(A + "v_proj.weight", nkv * hd, hs)
        lin(A + "o_proj.weight", hs, nh * hd)
        norm(A + "q_norm.weight", hd)
        norm(A + "k_norm.weight", hd)
        ih = C["indexer_head_dim"]
        lin(A + "indexer.index_qk_proj.weight", (C["indexer_n_heads"] + 1) * ih, hs)
        norm(A + "indexer.q_layernorm.weight", ih)
        norm(A + "indexer.k_layernorm.weight", ih)
    M = L + "mlp."
    lin(M + "gate.weight", C["num_experts"], hs, 3.0)
    for e in range(C["num_experts"]):
        fp8_block(M + f"experts.{e}.gate_proj", C["moe_intermediate_size"], hs)
        fp8_block(M + f"experts.{e}.up_proj", C["moe_intermediate_size"], hs)
        fp8_block(M + f"experts.{e}.down_proj", hs, C["moe_intermediate_size"])
    si = C["shared_expert_intermediate_size"]
    lin(M + "shared_expert.gate_proj.weight", si, hs)
    lin(M + "shared_expert.up_proj.weight", si, hs)
    lin(M + "shared_expert.down_proj.weight", hs, si)
    lin(M + "shared_expert_gate.weight", 1, hs)
    if (l + 1) in C["ple_layer_ids"]:
        E = L + "ple."
        pli = C["ple_layer_ids"].index(l + 1)
        nheads = (C["ngram_size"] - 1) * C["heads_per_ngram"]
        sizes, offs, tot = [], [], 0
        for h in range(nheads):
            s = nth_prime_after(C["ngram_vocab_size_base"] - 1, pli * nheads + h + 1)
            sizes.append(s); offs.append(tot); tot += s
        div = C["make_ngram_vocab_size_divisible_by"]
        padded = math.ceil(tot / div) * div
        parts = C["split_ngram_parts"]
        assert padded % parts == 0
        dim = C["ple_embed_dim"] // nheads
        emb = rng.standard_normal((padded, dim)).astype(np.float32)
        scale = np.abs(emb).max() / 448.0
        q = (emb / scale).astype(ml_dtypes.float8_e4m3fn)
        rows = padded // parts
        for i in range(parts):
            T[E + f"ple_embedding.ngram_embedding.shard_{i}.weight"] = q[i * rows:(i + 1) * rows]
        T[E + "ple_embedding.ngram_embedding.weight_scale"] = bf16([scale])
        T[E + "ple_embedding.layer_multipliers"] = np.array(
            [np.uint64(m).astype(np.int64) for m in multipliers(C["vocab_size"], C["ngram_size"], pli, C["seed"])], np.int64)
        T[E + "ple_embedding.ngram_heads_vocab_sizes"] = np.array(sizes, np.int64)
        T[E + "ple_embedding.ngram_heads_offsets"] = np.array(offs, np.int64)
        lin(E + "key_proj.weight", hc * hs, C["ple_embed_dim"])
        lin(E + "value_proj.weight", hs, C["ple_embed_dim"])
        norm(E + "norm_key.weight", hc * hs)
        norm(E + "norm_query.weight", hc * hs)
        norm(E + "norm_conv.weight", hc * hs)
        T[E + "conv1d.weight"] = bf16(rng.standard_normal((hc * hs, 1, C["ple_conv_kernel_size"])) * 0.5)

NAME = {ml_dtypes.bfloat16: "BF16", np.float32: "F32", np.int64: "I64", ml_dtypes.float8_e4m3fn: "F8_E4M3"}
# split into 3 shard files to exercise multi-file loading
keys = sorted(T)
chunks = [keys[i::3] for i in range(3)]
wm = {}
for fi, ks in enumerate(chunks):
    fn = f"model-{fi + 1:05d}-of-00003.safetensors"
    hdr, off, blobs = {}, 0, []
    for k in ks:
        a = np.ascontiguousarray(T[k])
        b = a.tobytes()
        hdr[k] = {"dtype": NAME[a.dtype.type], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        b += b"\0" * ((16 - len(b) % 16) % 16)  # keep every tensor 16-byte aligned, like the real shards
        off += len(b); blobs.append(b); wm[k] = fn
    hb = json.dumps(hdr).encode()
    hb += b" " * ((16 - (len(hb) + 8) % 16) % 16)
    with open(os.path.join(out, fn), "wb") as f:
        f.write(struct.pack("<Q", len(hb))); f.write(hb)
        for b in blobs: f.write(b)
json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(out, "model.safetensors.index.json"), "w"))
cfg = {"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "text_config": C,
       "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128], "activation_scheme": "dynamic"}}
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
print("wrote", out, len(T), "tensors")
