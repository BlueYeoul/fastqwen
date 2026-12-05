"""
NumPy reference for the Qwen4-MoE text decoder (no cache, full-sequence forward), ported line-by-line from
transformers/models/qwen4_moe/modeling_qwen4_moe.py.  Used only to validate the C++ and Swift engines on a tiny
random checkpoint with the exact same tensor layout as Qwen/Qwen4-35B-A3B-FP8.

usage: python qwen4_ref.py <model_dir> <comma-separated token ids> <out.npy>
"""
import json, math, os, struct, sys
import numpy as np
import ml_dtypes

DT = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F16": np.float16, "I64": np.int64,
      "F8_E4M3": ml_dtypes.float8_e4m3fn, "I32": np.int32}


class ST:
    def __init__(self, d):
        self.d = d
        self.map = {}
        idx = os.path.join(d, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else \
            [f for f in os.listdir(d) if f.endswith(".safetensors")]
        for f in files:
            p = os.path.join(d, f)
            with open(p, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            h.pop("__metadata__", None)
            for k, v in h.items():
                self.map[k] = (p, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])

    def has(self, k):
        return k in self.map

    def raw(self, k):
        p, off, ln, dt, shape = self.map[k]
        a = np.memmap(p, dtype=np.uint8, mode="r", offset=off, shape=(ln,))
        return np.frombuffer(a, dtype=DT[dt]).reshape(shape)

    FP8_MAIN = ("lm_head.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                "self_attn.o_proj.weight", "in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight",
                "shared_expert.gate_proj.weight", "shared_expert.up_proj.weight", "shared_expert.down_proj.weight",
                "ple.key_proj.weight", "ple.value_proj.weight")
    FP8_ALL = FP8_MAIN + ("input_mix_weight_down.weight", "input_mix_weight_up.weight", "index_qk_proj.weight")

    def f(self, k):
        """Float32 tensor, FP8 block weights dequantized (optionally emulating --fp8-dense)."""
        a = self.raw(k)
        mode = os.environ.get("FP8_DENSE", "none")
        names = self.FP8_ALL if mode == "all" else self.FP8_MAIN if mode == "main" else ()
        if os.environ.get("FP8_ONLY"): names = tuple(os.environ["FP8_ONLY"].split(","))
        if a.dtype == ml_dtypes.bfloat16 and a.ndim == 2 and k.endswith(names):
            w = a.astype(np.float32)
            out = np.empty_like(w)
            for r0 in range(0, w.shape[0], 128):
                for c0 in range(0, w.shape[1], 128):
                    blk = w[r0:r0 + 128, c0:c0 + 128]
                    am = np.abs(blk).max()
                    sc = np.float32(am / np.float32(448.0)) if am > 0 else np.float32(1.0)
                    inv = np.float32(1.0) / sc
                    q = (blk * inv).astype(ml_dtypes.float8_e4m3fn).astype(np.float32)
                    out[r0:r0 + 128, c0:c0 + 128] = q * sc
            return out
        if a.dtype == ml_dtypes.float8_e4m3fn:
            w = a.astype(np.float32)
            sk = k[:-len("weight")] + "weight_scale_inv"
            s = self.raw(sk).astype(np.float32)
            rows, cols = w.shape
            s_full = np.repeat(np.repeat(s, 128, 0), 128, 1)[:rows, :cols]
            return w * s_full
        return a.astype(np.float32)


def rmsnorm1p(x, w, eps, group=None):
    shp = x.shape
    if group is not None:
        x = x.reshape(*shp[:-1], -1, group)
    out = x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + eps))
    out = out.reshape(shp)
    return out * (1.0 + w)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


class Ref:
    def __init__(self, d):
        cfg = json.load(open(os.path.join(d, "config.json")))
        self.c = cfg.get("text_config", cfg)
        self.st = ST(d)
        self.P = "model.language_model."

    def rope_cos_sin(self, pos, rot_dim):
        c = self.c
        theta = c["rope_parameters"]["rope_theta"]
        inv = 1.0 / (theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / rot_dim))
        f = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
        f = np.concatenate([f, f], -1)
        return np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)

    @staticmethod
    def apply_rope(x, cos, sin):
        # x [T, H, D]; cos/sin [T, R]
        R = cos.shape[-1]
        xr, xp = x[..., :R], x[..., R:]
        h = R // 2
        rot = np.concatenate([-xr[..., h:], xr[..., :h]], -1)
        xr = xr * cos[:, None, :] + rot * sin[:, None, :]
        return np.concatenate([xr, xp], -1)

    # ---------------- blocks ----------------
    def gated_residual(self, pre, H, use_combine=True):
        c = self.c
        hs, hc = c["hidden_size"], c["hc_count"]
        st = self.st
        Hn = rmsnorm1p(H, st.f(pre + "hc_norm.weight"), c["rms_norm_eps"], group=hs)
        a = silu(Hn @ st.f(pre + "input_mix_weight_down.weight").T / hc)
        m = sigmoid(a @ st.f(pre + "input_mix_weight_up.weight").T)
        T = H.shape[0]
        mixed = (m.reshape(T, hc, hs) * Hn.reshape(T, hc, hs)).mean(1)
        if not use_combine:
            return mixed
        inj = 2.0 * sigmoid(Hn @ st.f(pre + "block_inject_weight.weight").T / hc)
        return mixed, H, inj

    def deltanet(self, pre, x):
        c, st = self.c, self.st
        T = x.shape[0]
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        kd, vd = nk * dk, nv * dv
        qkv = x @ st.f(pre + "in_proj_qkv.weight").T  # [T, 2kd+vd]
        z = (x @ st.f(pre + "in_proj_z.weight").T).reshape(T, nv, dv)
        b = x @ st.f(pre + "in_proj_b.weight").T
        a = x @ st.f(pre + "in_proj_a.weight").T
        w = st.f(pre + "conv1d.weight")[:, 0, :]  # [C, K]
        K = w.shape[1]
        pad = np.concatenate([np.zeros((K - 1, qkv.shape[1]), np.float32), qkv], 0)
        conv = np.zeros_like(qkv)
        for j in range(K):
            conv += pad[j:j + T] * w[:, j][None, :]
        conv = silu(conv)
        q = conv[:, :kd].reshape(T, nk, dk)
        k = conv[:, kd:2 * kd].reshape(T, nk, dk)
        v = conv[:, 2 * kd:].reshape(T, nv, dv)
        beta = sigmoid(b)
        g = -np.exp(st.f(pre + "A_log")) * softplus(a + st.f(pre + "dt_bias"))
        rep = nv // nk
        q = np.repeat(q, rep, axis=1)
        k = np.repeat(k, rep, axis=1)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + 1e-6)
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + 1e-6)
        q = q / math.sqrt(dk)
        S = np.zeros((nv, dk, dv), np.float32)
        out = np.zeros((T, nv, dv), np.float32)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            kv = (S * k[t][:, :, None]).sum(1)
            delta = (v[t] - kv) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            out[t] = (S * q[t][:, :, None]).sum(1)
        # gated rms norm (weight multiplies directly, not 1+w)
        nw = st.f(pre + "norm.weight")
        o = out * (1.0 / np.sqrt((out * out).mean(-1, keepdims=True) + c["rms_norm_eps"]))
        o = nw * o * sigmoid(z)
        return o.reshape(T, vd) @ st.f(pre + "out_proj.weight").T

    def indexer_select(self, pre, x, pos):
        """Returns list of selected kv indices per query (absolute positions), exactly like QSA (no padding)."""
        c, st = self.c, self.st
        T = x.shape[0]
        nh, hd, G, budget = c["indexer_n_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"], c["indexer_budget"]
        rot = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
        qk = x @ st.f(pre + "index_qk_proj.weight").T
        q = qk[:, :nh * hd].reshape(T, nh, hd)
        k = qk[:, nh * hd:]  # [T, hd] (one kv head)
        q = rmsnorm1p(q, st.f(pre + "q_layernorm.weight"), c["rms_norm_eps"])
        cos, sin = self.rope_cos_sin(pos, rot)
        q = self.apply_rope(q, cos, sin)
        ngroups = T // G
        kc = np.zeros((ngroups, hd), np.float32)
        for g_ in range(ngroups):
            kc[g_] = k[g_ * G:(g_ + 1) * G].mean(0)
        kc = rmsnorm1p(kc, st.f(pre + "k_layernorm.weight"), c["rms_norm_eps"])
        if ngroups:
            gc, gs = self.rope_cos_sin([g_ * G for g_ in range(ngroups)], rot)
            kc = self.apply_rope(kc[:, None, :], gc, gs)[:, 0, :]
        sel = []
        for t in range(T):
            cg = (t + 1) // G
            chosen = []
            if cg > 0:
                sc = np.maximum(q[t] @ kc[:cg].T, 0).sum(0) / math.sqrt(hd)  # [cg]
                gb = budget // G
                order = np.argsort(-sc, kind="stable")[:gb]
                for g_ in order:
                    chosen += list(range(g_ * G, g_ * G + G))
            chosen += [i for i in range(cg * G, cg * G + G - 1) if i <= t]
            sel.append(sorted(chosen))
        return sel

    def attention(self, pre, x, pos):
        c, st = self.c, self.st
        T = x.shape[0]
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rot = int(hd * c["rope_parameters"]["partial_rotary_factor"])
        qg = (x @ st.f(pre + "q_proj.weight").T).reshape(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, nh * hd)
        q = rmsnorm1p(q, st.f(pre + "q_norm.weight"), c["rms_norm_eps"])
        k = rmsnorm1p((x @ st.f(pre + "k_proj.weight").T).reshape(T, nkv, hd), st.f(pre + "k_norm.weight"), c["rms_norm_eps"])
        v = (x @ st.f(pre + "v_proj.weight").T).reshape(T, nkv, hd)
        cos, sin = self.rope_cos_sin(pos, rot)
        q = self.apply_rope(q, cos, sin)
        k = self.apply_rope(k, cos, sin)
        sel = self.indexer_select(pre + "indexer.", x, pos)
        out = np.zeros((T, nh, hd), np.float32)
        rep = nh // nkv
        for t in range(T):
            idx = np.array(sel[t])
            for h in range(nh):
                kh = k[idx, h // rep]
                s = kh @ q[t, h] / math.sqrt(hd)
                s = np.exp(s - s.max())
                s /= s.sum()
                out[t, h] = s @ v[idx, h // rep]
        out = out.reshape(T, nh * hd) * sigmoid(gate)
        return out @ st.f(pre + "o_proj.weight").T

    def moe(self, pre, x):
        c, st = self.c, self.st
        E, K = c["num_experts"], c["num_experts_per_tok"]
        logits = x @ st.f(pre + "gate.weight").T
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        out = np.zeros_like(x)
        for t in range(x.shape[0]):
            top = np.argsort(-p[t], kind="stable")[:K]
            wts = p[t, top] / p[t, top].sum()
            for e, wt in zip(top, wts):
                ep = pre + f"experts.{e}."
                h = silu(st.f(ep + "gate_proj.weight") @ x[t]) * (st.f(ep + "up_proj.weight") @ x[t])
                out[t] += wt * (st.f(ep + "down_proj.weight") @ h)
        sp = pre + "shared_expert."
        sh = silu(x @ st.f(sp + "gate_proj.weight").T) * (x @ st.f(sp + "up_proj.weight").T)
        sh = sh @ st.f(sp + "down_proj.weight").T
        sh = sigmoid(x @ st.f(pre + "shared_expert_gate.weight").T) * sh
        return out + sh

    def ngram_ids(self, pre, ids):
        c, st = self.c, self.st
        n = c["ngram_size"]
        hpn = c["heads_per_ngram"]
        eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
        mult = [int(v) for v in st.raw(pre + "layer_multipliers")]
        sizes = [int(v) for v in st.raw(pre + "ngram_heads_vocab_sizes")]
        offs = [int(v) for v in st.raw(pre + "ngram_heads_offsets")]
        T = len(ids)
        M = (1 << 64) - 1

        def tok(t, s):
            # token at t-s if no EOS in [t-s, t-1] and t-s >= 0, else eos
            if s == 0:
                return ids[t]
            if t - s < 0:
                return eos
            for j in range(t - s, t):
                if ids[j] == eos:
                    return eos
            return ids[t - s]

        def to_signed(v):
            v &= M
            return v - (1 << 64) if v >> 63 else v

        out = np.zeros((T, (n - 1) * hpn), np.int64)
        for t in range(T):
            col = 0
            for ng in range(2, n + 1):
                mixed = to_signed(tok(t, 0) * mult[0])
                for p_ in range(1, ng):
                    mixed = to_signed(mixed ^ to_signed(tok(t, p_) * mult[p_]))
                for h in range(hpn):
                    hi = (ng - 2) * hpn + h
                    out[t, col] = (mixed % sizes[hi]) + offs[hi]  # python % == torch.remainder
                    col += 1
        return out

    def ngram_embed(self, pre, ids):
        st = self.st
        nids = self.ngram_ids(pre, ids)
        shards = []
        i = 0
        while st.has(pre + f"ngram_embedding.shard_{i}.weight"):
            shards.append(st.raw(pre + f"ngram_embedding.shard_{i}.weight"))
            i += 1
        rows = shards[0].shape[0]
        scale = float(st.raw(pre + "ngram_embedding.weight_scale").astype(np.float32)[0])
        T, Hh = nids.shape
        out = []
        for t in range(T):
            parts = [shards[r // rows][r % rows].astype(np.float32) * scale for r in nids[t]]
            out.append(np.concatenate(parts))
        return np.stack(out)

    def ple(self, pre, H, ids):
        c, st = self.c, self.st
        hs, hc, eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        T = H.shape[0]
        e = self.ngram_embed(pre + "ple_embedding.", ids)
        key = rmsnorm1p(e @ st.f(pre + "key_proj.weight").T, st.f(pre + "norm_key.weight"), eps, group=hs).reshape(T, hc, hs)
        val = e @ st.f(pre + "value_proj.weight").T
        qn = rmsnorm1p(H, st.f(pre + "norm_query.weight"), eps, group=hs).reshape(T, hc, hs)
        gate = (key * qn).sum(-1, keepdims=True) / math.sqrt(hs)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = sigmoid(gate) * val[:, None, :]
        gvn = rmsnorm1p(gv.reshape(T, hc * hs), st.f(pre + "norm_conv.weight"), eps, group=hs)
        gv = gv.reshape(T, hc * hs)
        w = st.f(pre + "conv1d.weight")[:, 0, :]
        K, dil = w.shape[1], c["ngram_size"]
        P = (K - 1) * dil
        pad = np.concatenate([np.zeros((P, gvn.shape[1]), np.float32), gvn], 0)
        conv = np.zeros_like(gvn)
        for j in range(K):
            conv += pad[j * dil:j * dil + T] * w[:, j][None, :]
        return gv + silu(conv)

    def forward(self, ids):
        c, st, P = self.c, self.st, self.P
        T = len(ids)
        pos = list(range(T))
        x = st.f(P + "embed_tokens.weight")[np.array(ids)]
        H = np.tile(x, (1, c["hc_count"]))
        hs = c["hidden_size"]
        ple_ids = c.get("ple_layer_ids") or []
        for l in range(c["num_hidden_layers"]):
            L = P + f"layers.{l}."
            if (l + 1) in ple_ids:
                H = H + self.ple(L + "ple.", H, ids)
            mixed, hin, inj = self.gated_residual(L + "attn_hyper_connection.", H)
            if c["layer_types"][l] == "linear_attention":
                y = self.deltanet(L + "linear_attn.", mixed)
            else:
                y = self.attention(L + "self_attn.", mixed, pos)
            H = hin + (y[:, None, :] * inj[:, :, None]).reshape(T, -1)
            mixed, hin, inj = self.gated_residual(L + "mlp_hyper_connection.", H)
            y = self.moe(L + "mlp.", mixed)
            H = hin + (y[:, None, :] * inj[:, :, None]).reshape(T, -1)
        out = self.gated_residual(P + "hyper_connection_mixer.", H, use_combine=False)
        return out @ st.f("lm_head.weight").T


if __name__ == "__main__":
    d, ids, outp = sys.argv[1], [int(t) for t in sys.argv[2].split(",")], sys.argv[3]
    logits = Ref(d).forward(ids)
    np.save(outp, logits.astype(np.float32))
    print("ref logits", logits.shape, "argmax", logits.argmax(-1).tolist())
