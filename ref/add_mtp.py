"""Copy a tiny checkpoint and add random MTP-head tensors (mtp.*) in an extra shard (same names as the real model)."""
import json, math, os, shutil, struct, sys
import numpy as np, ml_dtypes

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".safetensors") or f.endswith(".json") or f.startswith("tok"):
        shutil.copy(os.path.join(src, f), os.path.join(out, f))
cfg = json.load(open(os.path.join(src, "config.json")))
C = cfg["text_config"]
rng = np.random.default_rng(7)
hs, hc = C["hidden_size"], C["hc_count"]
T = {}
bf16 = lambda a: np.asarray(a, np.float32).astype(ml_dtypes.bfloat16)
def lin(n, o, i, s=1.0): T[n] = bf16(rng.standard_normal((o, i), dtype=np.float32) * np.float32(s / math.sqrt(i)))
def norm(n, k, s=0.1): T[n] = bf16(rng.standard_normal(k) * s)
def fp8_block(name, o, i):
    w = rng.standard_normal((o, i), dtype=np.float32) / np.float32(math.sqrt(i))
    bo, bi = math.ceil(o / 128), math.ceil(i / 128)
    wp = np.zeros((bo * 128, bi * 128), np.float32); wp[:o, :i] = w
    blk = wp.reshape(bo, 128, bi, 128)
    s = (np.abs(blk).max(axis=(1, 3)) / 448.0).astype(np.float32); s[s == 0] = 1
    T[name + ".weight"] = (blk / s[:, None, :, None]).reshape(bo * 128, bi * 128)[:o, :i].astype(ml_dtypes.float8_e4m3fn)
    T[name + ".weight_scale_inv"] = s
def gres(pre, combine=True):
    norm(pre + "hc_norm.weight", hc * hs)
    lin(pre + "input_mix_weight_down.weight", C["hc_lowrank"], hc * hs, 2.0)
    lin(pre + "input_mix_weight_up.weight", hc * hs, C["hc_lowrank"], 2.0)
    if combine: lin(pre + "block_inject_weight.weight", hc, hc * hs, 2.0)
lin("mtp.fc_embedding.weight", hs, hs); lin("mtp.fc_hidden.weight", hs, hs)
norm("mtp.pre_fc_norm_embedding.weight", hs); norm("mtp.pre_fc_norm_hidden.weight", hc * hs)
gres("mtp.hyper_connection_mixer.", False)
L = "mtp.layers.0."
gres(L + "attn_hyper_connection."); gres(L + "mlp_hyper_connection.")
A = L + "self_attn."
hd, nh, nkv, ih = C["head_dim"], C["num_attention_heads"], C["num_key_value_heads"], C["indexer_head_dim"]
lin(A + "q_proj.weight", nh * hd * 2, hs); lin(A + "k_proj.weight", nkv * hd, hs); lin(A + "v_proj.weight", nkv * hd, hs)
lin(A + "o_proj.weight", hs, nh * hd); norm(A + "q_norm.weight", hd); norm(A + "k_norm.weight", hd)
lin(A + "indexer.index_qk_proj.weight", (C["indexer_n_heads"] + 1) * ih, hs)
norm(A + "indexer.q_layernorm.weight", ih); norm(A + "indexer.k_layernorm.weight", ih)
M = L + "mlp."
lin(M + "gate.weight", C["num_experts"], hs, 3.0)
for e in range(C["num_experts"]):
    fp8_block(M + f"experts.{e}.gate_proj", C["moe_intermediate_size"], hs)
    fp8_block(M + f"experts.{e}.up_proj", C["moe_intermediate_size"], hs)
    fp8_block(M + f"experts.{e}.down_proj", hs, C["moe_intermediate_size"])
si = C["shared_expert_intermediate_size"]
lin(M + "shared_expert.gate_proj.weight", si, hs); lin(M + "shared_expert.up_proj.weight", si, hs)
lin(M + "shared_expert.down_proj.weight", hs, si); lin(M + "shared_expert_gate.weight", 1, hs)
NAME = {ml_dtypes.bfloat16: "BF16", np.float32: "F32", ml_dtypes.float8_e4m3fn: "F8_E4M3"}
fn = "model-mtp.safetensors"
hdr, off, blobs = {}, 0, []
for k in sorted(T):
    b = np.ascontiguousarray(T[k]).tobytes()
    hdr[k] = {"dtype": NAME[T[k].dtype.type], "shape": list(T[k].shape), "data_offsets": [off, off + len(b)]}
    b += b"\0" * ((16 - len(b) % 16) % 16); off += len(b); blobs.append(b)
hb = json.dumps(hdr).encode(); hb += b" " * ((16 - (len(hb) + 8) % 16) % 16)
with open(os.path.join(out, fn), "wb") as f:
    f.write(struct.pack("<Q", len(hb))); f.write(hb); [f.write(b) for b in blobs]
idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
idx["weight_map"].update({k: fn for k in T})
json.dump(idx, open(os.path.join(out, "model.safetensors.index.json"), "w"))
print("wrote", out, len(T), "MTP tensors")
