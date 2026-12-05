"""Lab 3 - Decoding: temperature, greedy, top-k and top-p (nucleus) sampling.

Part A reproduces the Session 4 distribution shift on a toy next-token
vocabulary (T = 0.2 / 0.7 / 1.5, top_k = 3, top_p = 0.9).

Part B is a FinTech compliance scenario: the model must continue
"Report cash deposits above the CTR threshold of $" where the correct token is
"10,000". We sample 5,000 times per temperature and measure how often a wrong
(hallucinated) threshold is emitted, and how often a JSON risk label breaks.
"""
from __future__ import annotations

import numpy as np

from common import RESULTS, now_iso, save_json, update_summary

TOY_VOCAB = ["Paris", "London", "Berlin", "Madrid", "Rome", "Tokyo", "banana", "the"]
TOY_LOGITS = np.array([5.0, 3.5, 3.0, 2.0, 1.5, 0.5, -1.0, -2.0])

# Next-token logits after "...CTR threshold of $" (US BSA currency transaction report).
CTR_VOCAB = ["10,000", "5,000", "3,000", "15,000", "1,000", "100,000"]
CTR_LOGITS = np.array([6.0, 3.2, 2.8, 2.4, 1.8, 1.2])
# Next-token logits for the JSON "risk_level" value of a structuring alert.
RISK_VOCAB = ['"HIGH_RISK"', '"MEDIUM_RISK"', '"LOW_RISK"', '"high"', "null", '"maybe"']
RISK_LOGITS = np.array([5.5, 3.0, 1.0, 1.5, 0.5, 0.2])
VALID_RISK = {'"HIGH_RISK"', '"MEDIUM_RISK"', '"LOW_RISK"'}


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Temperature-scaled, numerically stable softmax. T<=0 returns one-hot argmax."""
    if temperature <= 0:
        p = np.zeros_like(logits, dtype=float)
        p[np.argmax(logits)] = 1.0
        return p
    z = logits / temperature
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def top_k_filter(p: np.ndarray, k: int) -> np.ndarray:
    """Keep the ``k`` most likely tokens and renormalise."""
    out = np.zeros_like(p)
    idx = np.argsort(p)[::-1][:k]
    out[idx] = p[idx]
    return out / out.sum()


def top_p_filter(p: np.ndarray, top_p: float) -> np.ndarray:
    """Keep the smallest prefix of tokens whose cumulative mass >= ``top_p``."""
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    keep = order[: int(np.searchsorted(cum, top_p) + 1)]
    out = np.zeros_like(p)
    out[keep] = p[keep]
    return out / out.sum()


def sample(logits: np.ndarray, temperature: float = 1.0, top_k: int | None = None,
           top_p: float | None = None, rng: np.random.Generator | None = None, n: int = 1) -> np.ndarray:
    """Draw ``n`` token ids with the given decoding settings (greedy if T==0)."""
    rng = rng or np.random.default_rng()
    p = softmax(logits, temperature)
    if top_k:
        p = top_k_filter(p, top_k)
    if top_p:
        p = top_p_filter(p, top_p)
    return rng.choice(len(p), size=n, p=p)


def part_a() -> dict:
    """Probability tables for the Session 4 toy distribution."""
    dists = {f"T={t}": softmax(TOY_LOGITS, t) for t in (0.2, 0.7, 1.0, 1.5)}
    dists["greedy (T=0)"] = softmax(TOY_LOGITS, 0)
    dists["top_k=3 (T=1)"] = top_k_filter(softmax(TOY_LOGITS, 1.0), 3)
    dists["top_p=0.9 (T=1)"] = top_p_filter(softmax(TOY_LOGITS, 1.0), 0.9)
    table = {k: [round(float(x), 4) for x in v] for k, v in dists.items()}
    entropy = {k: round(float(-(v[v > 0] * np.log2(v[v > 0])).sum()), 3) for k, v in dists.items()}
    nucleus = int((top_p_filter(softmax(TOY_LOGITS, 1.0), 0.9) > 0).sum())
    return {"vocab": TOY_VOCAB, "logits": TOY_LOGITS.tolist(), "probabilities": table,
            "entropy_bits": entropy, "top_p_0.9_nucleus_size": nucleus}


def part_b(n: int = 5000, seed: int = 42) -> dict:
    """Hallucination / schema-break rates vs temperature for FinTech outputs."""
    rng = np.random.default_rng(seed)
    rows = []
    for t in (0.0, 0.1, 0.2, 0.7, 1.0, 1.5):
        ctr = sample(CTR_LOGITS, t, rng=rng, n=n)
        risk = sample(RISK_LOGITS, t, rng=rng, n=n)
        ctr_wrong = float(np.mean(ctr != 0) * 100)
        risk_invalid = float(np.mean([RISK_VOCAB[i] not in VALID_RISK for i in risk]) * 100)
        risk_not_high = float(np.mean(risk != 0) * 100)
        rows.append({"temperature": t, "p_correct_threshold": round(float(softmax(CTR_LOGITS, t)[0]), 4),
                     "wrong_threshold_pct": round(ctr_wrong, 2),
                     "invalid_json_label_pct": round(risk_invalid, 2),
                     "misclassified_risk_pct": round(risk_not_high, 2)})
        print(f"T={t:<4} wrong CTR threshold {ctr_wrong:6.2f}% | invalid JSON label {risk_invalid:6.2f}% "
              f"| not HIGH_RISK {risk_not_high:6.2f}%")
    tp = top_p_filter(softmax(CTR_LOGITS, 1.0), 0.9)
    return {"samples_per_temperature": n, "seed": seed,
            "ctr_vocab": CTR_VOCAB, "ctr_logits": CTR_LOGITS.tolist(),
            "risk_vocab": RISK_VOCAB, "risk_logits": RISK_LOGITS.tolist(),
            "rows": rows,
            "top_p_0.9_at_T1_kept_tokens": [CTR_VOCAB[i] for i in np.nonzero(tp)[0]],
            "recommendation": ("Use T=0.0-0.2 for AML triage labels, JSON extraction and regulatory "
                               "thresholds; reserve T=0.7+ for drafting customer-facing prose.")}


def main() -> dict:
    a = part_a()
    print("Session 4 toy distribution (P(token)):")
    print(f"{'setting':<18}" + "".join(f"{v:>8}" for v in TOY_VOCAB))
    for k, v in a["probabilities"].items():
        print(f"{k:<18}" + "".join(f"{x:>8.3f}" for x in v))
    print("\nFinTech compliance scenario:")
    b = part_b()
    result = {"run_at": now_iso(), "part_a_session4": a, "part_b_fintech": b}
    save_json(RESULTS / "lab3_sampling.json", result)
    update_summary("lab3_sampling", result)
    return result


if __name__ == "__main__":
    main()
