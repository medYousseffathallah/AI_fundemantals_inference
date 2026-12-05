"""Lab 4 - KV cache: speed (NumPy attention) and memory (real model shapes).

Part A generates 50 / 200 / 400 tokens after a 200-token prompt with a
single-layer causal self-attention, with and without a KV cache, asserts the
outputs are numerically identical and records the speedup.

Part B computes FP16 KV-cache bytes/token = 2 (K,V) x layers x kv_heads x
head_dim x 2 bytes, and models how many concurrent FinTech analysts fit in
the RX 7600S's 8 GiB alongside the model weights.
"""
from __future__ import annotations

import time

import numpy as np

from common import RESULTS, list_tags, model_metadata, now_iso, save_json, update_summary

D_MODEL = 512
PROMPT_LEN = 200
GEN_LENS = (50, 200, 400)

# Architecture from the model cards; ``ollama_tag`` is used to read the real
# on-disk weight size from /api/tags (nominal size used only if not installed).
KV_MODELS = {
    "Llama-3.1-8B / Finance-Llama-8B": {"layers": 32, "kv_heads": 8, "head_dim": 128,
                                        "ollama_tag": "martain7r/finance-llama-8b:q4_k_m", "nominal_weights_gb": 4.9},
    "Qwen-2.5-3B": {"layers": 36, "kv_heads": 2, "head_dim": 128,
                    "ollama_tag": "qwen2.5:3b-instruct-q4_K_M", "nominal_weights_gb": 1.93},
    "Llama-3.2-1B": {"layers": 16, "kv_heads": 8, "head_dim": 64,
                     "ollama_tag": "llama3.2:1b", "nominal_weights_gb": 1.32},
}
CONTEXTS = (4096, 8192, 32768, 131072)
USERS = (1, 10, 100)
VRAM_GIB = 8.0


class Attention:
    """Single-head causal self-attention with a tied next-token projection."""

    def __init__(self, d: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        s = 1 / np.sqrt(d)
        self.wq, self.wk, self.wv, self.wo = (rng.standard_normal((d, d)) * s for _ in range(4))
        self.d = d

    def _attend(self, q, k, v):
        scores = q @ k.T / np.sqrt(self.d)
        scores -= scores.max(axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= w.sum(axis=-1, keepdims=True)
        return (w @ v) @ self.wo

    def step_no_cache(self, x_all: np.ndarray) -> np.ndarray:
        """Recompute K and V for the whole sequence, return last position output."""
        k, v = x_all @ self.wk, x_all @ self.wv
        q = x_all[-1:] @ self.wq
        return self._attend(q, k, v)[0]

    def step_cached(self, x_new: np.ndarray, cache: dict) -> np.ndarray:
        """Project only the new token into a preallocated K/V buffer, attend over it."""
        n = cache["len"]
        cache["k"][n] = x_new @ self.wk
        cache["v"][n] = x_new @ self.wv
        cache["len"] = n + 1
        return self._attend(x_new[None, :] @ self.wq, cache["k"][: n + 1], cache["v"][: n + 1])[0]


def _next_input(out: np.ndarray) -> np.ndarray:
    """Deterministic feedback: normalised output becomes the next token embedding."""
    return out / (np.linalg.norm(out) + 1e-9)


def generate(attn: Attention, prompt: np.ndarray, n_new: int, use_cache: bool) -> tuple[np.ndarray, float]:
    """Autoregressively produce ``n_new`` vectors; return outputs and wall seconds.

    Both paths use preallocated buffers, so the only difference measured is
    whether K/V for past tokens are recomputed every step.
    """
    p, d = prompt.shape
    t0 = time.perf_counter()
    outs = np.empty((n_new, d))
    if use_cache:
        cache = {"k": np.empty((p + n_new, d)), "v": np.empty((p + n_new, d)), "len": p}
        cache["k"][:p], cache["v"][:p] = prompt @ attn.wk, prompt @ attn.wv  # prefill
        out = attn._attend(prompt[-1:] @ attn.wq, cache["k"][:p], cache["v"][:p])[0]
        for i in range(n_new):
            outs[i] = out
            out = attn.step_cached(_next_input(out), cache)
    else:
        seq = np.empty((p + n_new, d))
        seq[:p] = prompt
        out = attn.step_no_cache(seq[:p])
        for i in range(n_new):
            outs[i] = out
            seq[p + i] = _next_input(out)
            out = attn.step_no_cache(seq[: p + i + 1])
    return outs, time.perf_counter() - t0


def part_a(repeats: int = 3) -> list[dict]:
    """Time cached vs uncached generation and check numerical equivalence."""
    attn = Attention(D_MODEL)
    prompt = np.random.default_rng(1).standard_normal((PROMPT_LEN, D_MODEL))
    rows = []
    for n in GEN_LENS:
        nc_t, c_t = [], []
        for _ in range(repeats):
            o_nc, t_nc = generate(attn, prompt, n, use_cache=False)
            o_c, t_c = generate(attn, prompt, n, use_cache=True)
            nc_t.append(t_nc)
            c_t.append(t_c)
        assert np.allclose(o_nc, o_c, atol=1e-8), "KV cache changed the outputs!"
        nc, c = float(np.median(nc_t)), float(np.median(c_t))
        rows.append({"prompt_tokens": PROMPT_LEN, "new_tokens": n,
                     "no_cache_s": round(nc, 4), "cache_s": round(c, 4),
                     "speedup": round(nc / c, 2), "allclose": True,
                     "max_abs_diff": float(np.max(np.abs(o_nc - o_c)))})
        print(f"gen={n:>4}: no-cache {nc:7.3f}s | cache {c:7.3f}s | speedup {nc / c:5.2f}x | allclose=True")
    return rows


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_el: int = 2) -> int:
    """FP16 K+V bytes stored per token across all layers."""
    return 2 * layers * kv_heads * head_dim * bytes_per_el


def part_b() -> dict:
    """KV memory per token, per context, and concurrent-user capacity on 8 GiB."""
    try:
        tags = list_tags()
    except OSError:
        tags = {}
    out = {}
    for name, m in KV_MODELS.items():
        bpt = kv_bytes_per_token(m["layers"], m["kv_heads"], m["head_dim"])
        meta = model_metadata(m["ollama_tag"], tags)
        weights_gb = meta["size_gb"] if meta.get("installed") else m["nominal_weights_gb"]
        m = {**m, "weights_gb": weights_gb, "weights_source": "ollama /api/tags" if meta.get("installed") else "nominal",
             "quantization_level": meta.get("quantization_level")}
        free_gib = VRAM_GIB - weights_gb * 1e9 / 2**30
        grid = []
        for ctx in CONTEXTS:
            per_user_gib = bpt * ctx / 2**30
            for u in USERS:
                total = per_user_gib * u
                grid.append({"context": ctx, "users": u, "kv_gib": round(total, 3),
                             "fits_8gib_with_weights": bool(total <= free_gib)})
        out[name] = {**m, "kv_bytes_per_token": bpt, "kv_kib_per_token": bpt / 1024,
                     "free_vram_gib_after_weights": round(free_gib, 2),
                     "max_users_on_8gib": {str(c): int(free_gib // (bpt * c / 2**30)) for c in CONTEXTS},
                     "grid": grid}
        print(f"{name:<34} {bpt / 1024:6.0f} KiB/token | max users @4K={out[name]['max_users_on_8gib']['4096']}, "
              f"@32K={out[name]['max_users_on_8gib']['32768']}")
    return out


def main() -> dict:
    a = part_a()
    b = part_b()
    result = {"run_at": now_iso(), "d_model": D_MODEL, "part_a_speed": a, "part_b_memory": b,
              "vram_gib": VRAM_GIB}
    save_json(RESULTS / "lab4_kv_cache.json", result)
    update_summary("lab4_kv_cache", result)
    return result


if __name__ == "__main__":
    main()
