"""Generate the 7 publication-grade (300 DPI) charts in ``results/charts/``.

Reads ONLY ``results/benchmark_summary.json`` and
``results/fintech_eval_20q_details.json`` - every plotted value is a measured
or computed result saved by the lab scripts.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import CHARTS, RESULTS, SUMMARY_PATH, load_json  # noqa: E402

NAVY, SLATE, TEAL, BLUE, AMBER, CORAL = "#0F172A", "#334155", "#0D9488", "#2563EB", "#D97706", "#DC2626"
GRID, MUTED, BG = "#E2E8F0", "#64748B", "#FFFFFF"
MODEL_COLORS = [TEAL, BLUE, AMBER, CORAL, SLATE, NAVY]
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": NAVY, "axes.labelcolor": SLATE, "axes.edgecolor": "#CBD5E1", "axes.linewidth": 0.8,
    "xtick.color": SLATE, "ytick.color": SLATE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
})


def short(model: str) -> str:
    """Compact display label for an Ollama tag."""
    return {"llama3.2:1b": "Llama-3.2-1B\nQ8_0", "qwen2.5:3b-instruct-q4_K_M": "Qwen2.5-3B\nQ4_K_M",
            "qwen2.5:3b-instruct-q8_0": "Qwen2.5-3B\nQ8_0", "martain7r/finance-llama-8b:q4_k_m":
            "Finance-Llama-8B\nQ4_K_M", "fintech-analyst": "fintech-analyst\n(8B Q4_K_M)"}.get(model, model)


def frame(fig, title: str, subtitle: str, top: float = 0.80, bottom: float = 0.12, note: str | None = None):
    """Left-aligned title + subtitle band and an optional source note."""
    fig.subplots_adjust(top=top, bottom=bottom, left=0.07, right=0.98, wspace=0.28)
    fig.text(0.015, 0.965, title, fontsize=15, fontweight="bold", color=NAVY, va="top")
    fig.text(0.015, 0.965 - 0.075 * (6 / fig.get_figheight()), subtitle, fontsize=10, color=MUTED, va="top")
    if note:
        fig.text(0.015, 0.018, note, fontsize=7.5, color=MUTED, va="bottom")


def bar_labels(ax, bars, fmt="{:.1f}", pad=3, color=NAVY, fontsize=8.5, inside=False):
    """Direct data labels on bars (vertical)."""
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h), xytext=(0, -pad - 9 if inside else pad),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fontsize,
                    color="white" if inside else color, fontweight="bold" if inside else "normal")


def save(fig, name: str) -> str:
    CHARTS.mkdir(parents=True, exist_ok=True)
    path = CHARTS / name
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"saved {path.relative_to(RESULTS.parent)}")
    return str(path)


# ---------------------------------------------------------------------------
def chart1(s: dict) -> str:
    d = s["lab1_latency_batching"]
    rows = d["rows"]
    bs = [r["batch_size"] for r in rows]
    x = np.arange(len(bs))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6))
    w = 0.38
    b1 = a1.bar(x - w / 2, [r["train_ms"] for r in rows], w, color=SLATE, label="Training step (fwd+bwd+SGD)")
    b2 = a1.bar(x + w / 2, [r["infer_ms"] for r in rows], w, color=TEAL, label="Inference step (inference_mode)")
    bar_labels(a1, b1, "{:.1f}", fontsize=7.5)
    bar_labels(a1, b2, "{:.1f}", fontsize=7.5)
    a1.set_xticks(x, [str(b) for b in bs])
    a1.set_xlabel("Batch size")
    a1.set_ylabel("Median step latency (ms)")
    a1.set_title("Training costs 3-6x an inference step", loc="left")
    a1.legend(loc="upper left")
    a1.set_ylim(0, max(r["train_ms"] for r in rows) * 1.18)

    thr = [r["infer_throughput_inputs_s"] for r in rows]
    a2.plot(bs, thr, "-o", color=BLUE, lw=2.2, ms=6, label="Throughput (inputs/s)")
    a2.set_xscale("log", base=2)
    a2.set_xticks(bs, [str(b) for b in bs])
    a2.set_xlabel("Batch size (log2)")
    a2.set_ylabel("Inference throughput (inputs/s)", color=BLUE)
    for b, t in zip(bs, thr, strict=True):
        a2.annotate(f"{t:,.0f}/s", (b, t), xytext=(-8, 8), textcoords="offset points", ha="right",
                    fontsize=8.5, color=BLUE, fontweight="bold")
    a2.set_ylim(0, max(thr) * 1.25)
    sla = d["fintech_sla"]
    a2.set_title(f"Batch 256 gives {sla['throughput_gain_bs256_vs_bs1']}x throughput but "
                 f"{sla['latency_cost_bs256_vs_bs1']}x latency", loc="left")
    a2.text(1, max(thr) * 1.13, "Real-time card\nfraud scoring", fontsize=8, color=TEAL, ha="left", va="top")
    a2.text(256, max(thr) * 0.55, "Overnight AML\nbatch screening", fontsize=8, color=TEAL, ha="right")
    frame(fig, "Lab 1 - Latency vs throughput on CPU",
          f"{d['parameters_millions']}M-parameter MLP, torch.set_num_threads({d['torch_threads']}), "
          f"median of {d['iters']} runs - Ryzen 9 7940HS",
          note="Source: results/benchmark_summary.json (lab1_latency_batching)")
    return save(fig, "01_latency_vs_throughput.png")


def chart2(s: dict) -> str:
    d = s["lab2_quantization"]
    a = d["part_a_numpy"]
    b = d["part_b_torch_dynamic_int8"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    labels = [r["format"].replace(", GGUF-style", "").replace(" (", "\n(") for r in a]
    colors = [SLATE, BLUE, TEAL, CORAL, AMBER]
    y = np.arange(len(a))[::-1]
    a1, a2, a3 = axes
    bars = a1.barh(y, [r["size_mb"] for r in a], color=colors, height=0.62)
    a1.set_yticks(y, labels)
    for bar, r in zip(bars, a, strict=True):
        a1.text(bar.get_width() + 1, bar.get_y() + bar.get_height() / 2,
                f"{r['size_mb']:.1f} MB  ({r['compression_vs_fp32']:.1f}x)", va="center", fontsize=8.5, color=NAVY)
    a1.set_xlim(0, max(r["size_mb"] for r in a) * 1.45)
    a1.set_xlabel("Storage for 4096x4096 weights (MB)")
    a1.set_title("Memory footprint", loc="left")
    a1.grid(axis="y", visible=False)

    errs = [max(r["rel_l2_error_pct"], 1e-3) for r in a]
    bars = a2.barh(y, errs, color=colors, height=0.62)
    a2.set_xscale("log")
    a2.set_yticks(y, [""] * len(a))
    for bar, r in zip(bars, a, strict=True):
        txt = "exact" if r["rel_l2_error_pct"] == 0 else f"{r['rel_l2_error_pct']:.3g}%  (MAE {r['mae_pct']:.3g}%)"
        a2.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.5, color=NAVY)
    a2.set_xlim(1e-3, 2000)
    a2.set_xlabel("Relative L2 reconstruction error (%, log)")
    a2.set_title("Block-wise scales cut INT4 error by >2x", loc="left")
    a2.grid(axis="y", visible=False)

    x = np.arange(2)
    sz = a3.bar(x - 0.2, [b["fp32_size_mb"], b["int8_size_mb"]], 0.38, color=[SLATE, TEAL], label="Size (MB)")
    bar_labels(a3, sz, "{:.1f} MB", fontsize=8)
    a3.set_ylabel("Serialized size (MB)")
    a4 = a3.twinx()
    lt = a4.bar(x + 0.2, [b["fp32_latency_ms"], b["int8_latency_ms"]], 0.38, color=[SLATE, TEAL], alpha=0.45,
                hatch="//", edgecolor="white", label="Latency (ms)")
    bar_labels(a4, lt, "{:.2f} ms", fontsize=8)
    a4.set_ylabel("CPU latency, batch 16 (ms)")
    a4.grid(False)
    a4.spines["right"].set_visible(True)
    a3.set_ylim(0, b["fp32_size_mb"] * 1.3)
    a4.set_ylim(0, b["fp32_latency_ms"] * 1.3)
    a3.set_xticks(x, ["FP32", "Dynamic INT8"])
    a3.set_title(f"PyTorch INT8: {b['size_reduction']}x smaller,\n{b['speedup']}x faster, "
                 f"{b['mean_relative_output_diff_pct']:.2f}% drift", loc="left")
    a3.legend([sz[0], lt[0]], ["Size (solid)", "Latency (hatched)"], loc="upper right")
    frame(fig, "Lab 2 - Quantization trades bits for error",
          "Part A: NumPy N(0,1) 4096x4096 matrix | Part B: torch.ao quantize_dynamic on the 25M MLP (2 threads)",
          bottom=0.13, note="Source: results/benchmark_summary.json (lab2_quantization). "
                            "INT4 block-32 stores one FP16 scale per 32 weights (4.5 bits/weight), as in GGUF Q4 formats.")
    fig.subplots_adjust(left=0.09, right=0.95, wspace=0.42)
    return save(fig, "02_quantization_size_vs_error.png")


def chart3(s: dict) -> str:
    d = s["lab3_sampling"]
    a, b = d["part_a_session4"], d["part_b_fintech"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6), gridspec_kw={"width_ratios": [1.25, 1]})
    vocab = a["vocab"]
    keys = ["T=0.2", "T=0.7", "T=1.5", "top_k=3 (T=1)", "top_p=0.9 (T=1)"]
    cols = [NAVY, TEAL, CORAL, BLUE, AMBER]
    x = np.arange(len(vocab))
    w = 0.16
    for i, (k, c) in enumerate(zip(keys, cols, strict=True)):
        a1.bar(x + (i - 2) * w, a["probabilities"][k], w, color=c, label=f"{k}  (H={a['entropy_bits'][k]:.2f} bits)")
    a1.set_xticks(x, vocab)
    a1.set_ylabel("P(next token)")
    a1.set_ylim(0, 1.1)
    a1.set_title('Session 4: "The capital of France is ..."', loc="left")
    a1.legend(loc="upper right", fontsize=8)

    rows = b["rows"]
    t = [r["temperature"] for r in rows]
    for key, c, lab in [("wrong_threshold_pct", CORAL, "Wrong CTR threshold (not $10,000)"),
                        ("misclassified_risk_pct", AMBER, "Structuring alert not HIGH_RISK"),
                        ("invalid_json_label_pct", BLUE, "Invalid JSON risk label")]:
        vals = [r[key] for r in rows]
        a2.plot(t, vals, "-o", color=c, lw=2.2, ms=5, label=lab)
        a2.annotate(f"{vals[-1]:.1f}%", (t[-1], vals[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8.5, color=c, fontweight="bold")
    a2.axvspan(-0.03, 0.22, color=TEAL, alpha=0.10)
    a2.text(0.02, 34, "Safe zone\nT = 0.0-0.2", color=TEAL, fontsize=8.5, va="top", fontweight="bold")
    a2.set_xlim(-0.05, 1.75)
    a2.set_ylim(0, 37)
    a2.set_xlabel("Temperature")
    a2.set_ylabel(f"Error rate over {b['samples_per_temperature']:,} samples (%)")
    a2.set_title("FinTech: hallucination risk rises with temperature", loc="left")
    a2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.82), fontsize=8)
    frame(fig, "Lab 3 - Sampling: temperature, top-k and top-p",
          "Softmax(logits / T), then optional top-k / nucleus filtering - NumPy, seed 42",
          note="Source: results/benchmark_summary.json (lab3_sampling). CTR = US currency transaction report threshold.")
    return save(fig, "03_sampling_distributions.png")


def chart4(s: dict) -> str:
    d = s["lab4_kv_cache"]
    sp, mem = d["part_a_speed"], d["part_b_memory"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
    x = np.arange(len(sp))
    w = 0.38
    b1 = a1.bar(x - w / 2, [r["no_cache_s"] * 1000 for r in sp], w, color=SLATE, label="Without KV cache")
    b2 = a1.bar(x + w / 2, [r["cache_s"] * 1000 for r in sp], w, color=TEAL, label="With KV cache")
    bar_labels(a1, b1, "{:.0f} ms", fontsize=8)
    bar_labels(a1, b2, "{:.0f} ms", fontsize=8)
    for i, r in enumerate(sp):
        top = max(r["no_cache_s"] for r in sp) * 1000
        a1.text(i, r["no_cache_s"] * 1000 + top * 0.09, f"{r['speedup']:.1f}x faster", ha="center",
                fontsize=9, fontweight="bold", color=BLUE)
    a1.set_xticks(x, [f"{r['new_tokens']} new tokens" for r in sp])
    a1.set_ylabel("Generation time (ms)")
    a1.set_ylim(0, max(r["no_cache_s"] for r in sp) * 1000 * 1.32)
    a1.set_title(f"Same outputs (np.allclose), {sp[-1]['speedup']:.1f}x faster at 400 tokens", loc="left")
    a1.legend(loc="upper left")

    ctx = [4096, 8192, 32768, 131072]
    for (name, m), c, dy in zip(mem.items(), [CORAL, BLUE, TEAL], [6, 8, -24], strict=True):
        gib = [m["kv_bytes_per_token"] * cx / 2**30 for cx in ctx]
        a2.plot(ctx, gib, "-o", color=c, lw=2.2, ms=5,
                label=f"{name}: {m['kv_kib_per_token']:.0f} KiB/token | max users @4K: "
                      f"{m['max_users_on_8gib']['4096']}")
        a2.annotate(f"{gib[-1]:.1f} GiB", (ctx[-1], gib[-1]), xytext=(-8, dy), textcoords="offset points",
                    ha="right", fontsize=8, color=c, fontweight="bold")
    free8b = list(mem.values())[0]["free_vram_gib_after_weights"]
    a2.axhline(free8b, color=CORAL, ls="--", lw=1)
    a2.text(4300, free8b * 1.12, f"VRAM left after 8B weights: {free8b:.1f} GiB", color=CORAL, fontsize=8)
    a2.set_xscale("log", base=2)
    a2.set_yscale("log")
    a2.set_xticks(ctx, ["4K", "8K", "32K", "128K"])
    a2.set_xlabel("Context length per user (tokens)")
    a2.set_ylabel("FP16 KV cache per user (GiB, log)")
    a2.set_title("KV cache memory grows linearly with context", loc="left")
    a2.legend(loc="upper left", fontsize=7.8)
    a2.set_ylim(0.05, 60)
    frame(fig, "Lab 4 - KV cache: speed and memory",
          f"Left: NumPy single-layer attention, 200-token prompt, d_model={d['d_model']}. "
          "Right: 2 x layers x kv_heads x head_dim x 2 bytes (GQA)",
          note="Source: results/benchmark_summary.json (lab4_kv_cache). Capacity on the 8 GiB RX 7600S after model weights.")
    return save(fig, "04_kv_cache_speed_and_memory.png")


def chart5(s: dict) -> str:
    d = s["lab5_ollama"]
    rows = d["table"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1, 0.9]})
    x = np.arange(len(rows))
    w = 0.38
    roof = a1.bar(x - w / 2, [r["theoretical_max_tok_s"] for r in rows], w, color=GRID, edgecolor=SLATE,
                  lw=0.8, label="Bandwidth ceiling (256 GB/s / size)")
    meas = a1.bar(x + w / 2, [r["gen_tok_s"] for r in rows], w, color=MODEL_COLORS[:len(rows)],
                  label="Measured decode")
    bar_labels(a1, roof, "{:.0f}", fontsize=8, color=SLATE)
    for b, r in zip(meas, rows, strict=True):
        a1.annotate(f"{r['gen_tok_s']:.1f}\n({r['bandwidth_efficiency_pct']:.0f}%)",
                    (b.get_x() + b.get_width() / 2, b.get_height()), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=NAVY, fontweight="bold")
    a1.set_xticks(x, [f"{short(r['model'])}\n{r['size_gb']:.2f} GB" for r in rows], fontsize=8)
    a1.set_ylabel("Decode speed (tokens/s)")
    a1.set_ylim(0, max(r["theoretical_max_tok_s"] for r in rows) * 1.22)
    a1.set_title("Decode is memory-bandwidth bound", loc="left")
    a1.legend(loc="upper right", fontsize=8)

    lp = [r for r in rows if r.get("long_prompt_ttft_s")]
    xl = np.arange(len(lp))
    b1 = a2.bar(xl - w / 2, [r["ttft_s"] for r in lp], w, color=TEAL, label="Standard prompt")
    b2 = a2.bar(xl + w / 2, [r["long_prompt_ttft_s"] for r in lp], w, color=NAVY, label="1,700-word prospectus")
    bar_labels(a2, b1, "{:.2f}s", fontsize=8)
    bar_labels(a2, b2, "{:.2f}s", fontsize=8)
    for i, r in enumerate(lp):
        a2.text(i + w / 2, r["long_prompt_ttft_s"] * 0.5, f"{r['long_prompt_tokens']:,}\ntokens",
                ha="center", fontsize=7.5, color="white")
    a2.set_xticks(xl, [short(r["model"]) for r in lp], fontsize=8)
    a2.set_ylabel("Time to first token (s)")
    a2.set_ylim(0, max(r["long_prompt_ttft_s"] for r in lp) * 1.25)
    a2.set_title("TTFT scales with prompt length", loc="left")
    a2.legend(loc="upper left", fontsize=8)

    bl = a3.barh(x[::-1], [r["cold_load_s"] for r in rows], color=MODEL_COLORS[:len(rows)], height=0.6)
    for b, r in zip(bl, rows, strict=True):
        a3.text(b.get_width() + 0.15, b.get_y() + b.get_height() / 2,
                f"{r['cold_load_s']:.1f}s | {r['processor']}", va="center", fontsize=8, color=NAVY)
    a3.set_yticks(x[::-1], [short(r["model"]).replace("\n", " ") for r in rows], fontsize=8)
    a3.set_xlim(0, max(r["cold_load_s"] for r in rows) * 1.9)
    a3.set_xlabel("Cold load time (s)")
    a3.set_title("Cold start & placement", loc="left")
    a3.grid(axis="y", visible=False)
    frame(fig, "Lab 5 - Local FinTech LLM inference on the RX 7600S (Ollama)",
          f"AML alert prompt, num_predict 160, temperature 0.1, num_ctx {d['num_ctx']}, median of 2 runs; "
          "models unloaded between runs (keep_alive 0)", bottom=0.17,
          note="Source: results/benchmark_summary.json (lab5_ollama). Efficiency = measured / (bandwidth / weights size).")
    fig.subplots_adjust(left=0.05, wspace=0.42)
    return save(fig, "05_ollama_fintech_benchmarks.png")


def chart6(s: dict, ev: dict) -> str:
    models = ev["models"]
    names = list(models)
    domains = list(ev["domains"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.8), gridspec_kw={"width_ratios": [1, 1.15]})
    offsets = {}
    for i, n in enumerate(names):
        sm = models[n]["summary"]
        size = models[n]["metadata"].get("size_gb") or 1
        custom = n == "fintech-analyst"  # same weights as the base 8B: draw as a ring so both stay visible
        a1.scatter(sm["median_gen_tok_s"], sm["accuracy_pct"], s=size * (300 if custom else 160),
                   facecolor="none" if custom else MODEL_COLORS[i % 6], edgecolor=MODEL_COLORS[i % 6] if custom
                   else "white", lw=2.5 if custom else 1.5, alpha=0.9, zorder=3 if custom else 2)
        key = round(sm["accuracy_pct"])
        r_pt = (size * 300) ** 0.5 / 2 + 4  # radius (points) of the largest marker at this spot, plus a gap
        below = offsets.get(key, 0) > 0
        offsets[key] = offsets.get(key, 0) + 1
        a1.annotate(f"{short(n).replace(chr(10), ' ')}\n{sm['correct']}/20 | {sm['median_gen_tok_s']:.0f} tok/s",
                    (sm["median_gen_tok_s"], sm["accuracy_pct"]), xytext=(0, -r_pt if below else r_pt),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    fontsize=8, color=NAVY)
    a1.set_xlabel("Median decode speed (tokens/s, measured during eval)")
    a1.set_ylabel("Accuracy on 20 FinTech questions (%)")
    a1.set_ylim(30, 100)
    a1.set_xlim(20, 165)
    a1.set_title("Bigger is not automatically better", loc="left")
    a1.text(0.99, 0.02, "Bubble area ~ model size (GB)", transform=a1.transAxes, ha="right", fontsize=7.5,
            color=MUTED)

    mat = np.array([[models[n]["summary"]["by_domain"][dm]["accuracy_pct"] for dm in domains] for n in names])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ft", ["#FEE2E2", "#FEF3C7", "#CCFBF1", TEAL])
    a2.imshow(mat, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    a2.set_xticks(range(len(domains)), [ev["domains"][dm].replace(" & ", " &\n").replace(" ", "\n", 1)
                                        if len(ev["domains"][dm]) > 14 else ev["domains"][dm] for dm in domains],
                  fontsize=8)
    a2.set_yticks(range(len(names)), [short(n).replace("\n", " ") for n in names], fontsize=8)
    for i in range(len(names)):
        for j in range(len(domains)):
            c = models[names[i]]["summary"]["by_domain"][domains[j]]
            a2.text(j, i, f"{c['correct']}/{c['total']}", ha="center", va="center", fontsize=9.5,
                    fontweight="bold", color=NAVY)
    a2.grid(False)
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.tick_params(length=0)
    a2.set_title("Correct answers by domain (4 questions each)", loc="left")
    frame(fig, "FinTech 20Q evaluation - accuracy vs speed",
          f"Greedy decoding (temperature {ev['options']['temperature']}, num_predict {ev['options']['num_predict']}), "
          "automatic graders: numeric tolerance, exact labels, keyword rubric, strict JSON schema",
          bottom=0.15, note="Source: results/fintech_eval_20q_details.json")
    fig.subplots_adjust(left=0.06, wspace=0.42)
    return save(fig, "06_fintech_20q_accuracy_vs_speed.png")


def chart7(s: dict) -> str:
    d = s["lab6_cost_energy"]
    rows = d["rows"]
    kind_color = {"measured": TEAL, "estimated": BLUE, "reference": SLATE, "list price": CORAL}
    lab = [r["scenario"].replace("Laptop RX 7600S - ", "Laptop: ").replace("martain7r/", "")
           .replace("qwen2.5:3b-instruct-", "qwen2.5-3b-") for r in rows]
    y = np.arange(len(rows))[::-1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw={"width_ratios": [1.1, 1]})
    bars = a1.barh(y, [r["total_usd_per_1m"] for r in rows], color=[kind_color[r["kind"]] for r in rows], height=0.62)
    a1.set_xscale("log")
    a1.set_yticks(y, lab, fontsize=8)
    for b, r in zip(bars, rows, strict=True):
        extra = f" | {r['j_per_token']:.2f} J/tok" if r["j_per_token"] else ""
        a1.text(b.get_width() * 1.12, b.get_y() + b.get_height() / 2, f"${r['total_usd_per_1m']:.2f}{extra}",
                va="center", fontsize=8, color=NAVY)
    a1.set_xlim(0.05, 400)
    a1.set_xlabel("Cost per 1M output tokens at full utilisation (USD, log)")
    a1.set_title("Marginal cost per 1M tokens", loc="left")
    a1.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in kind_color.values()]
    a1.legend(handles, [k.capitalize() for k in kind_color], loc="lower right", fontsize=8)

    bars = a2.barh(y, [r["monthly_tco_usd"] for r in rows], color=[kind_color[r["kind"]] for r in rows], height=0.62)
    a2.set_yticks(y, [""] * len(rows))
    for b, r in zip(bars, rows, strict=True):
        hrs = f" | {r['compute_hours_per_month']:.0f} h busy" if r["compute_hours_per_month"] else ""
        a2.text(b.get_width() + 2, b.get_y() + b.get_height() / 2, f"${r['monthly_tco_usd']:.2f}{hrs}",
                va="center", fontsize=8, color=NAVY)
    a2.set_xlim(0, max(r["monthly_tco_usd"] for r in rows) * 1.45)
    a2.set_xlabel("Monthly cost for 10M tokens (USD)")
    a2.set_title("10M tokens / month FinTech assistant TCO", loc="left")
    a2.grid(axis="y", visible=False)
    asm = d["assumptions"]
    frame(fig, "Lab 6 - Cost & energy: local vs cloud for a FinTech assistant",
          f"J/token = W / (tok/s); electricity \${asm['electricity_usd_per_kwh']}/kWh; laptop {asm['laptop_gpu_active_w']:.0f} W "
          f"GPU; owned hardware amortised over {asm['amortization_years']} years; H100 \${asm['h100_rate_usd_per_hour']}/h",
          bottom=0.13, note="Source: results/benchmark_summary.json (lab6_cost_energy). Laptop rows use Lab 5 measured speeds; "
                            "estimated rows apply the measured bandwidth efficiency to published GPU bandwidth.")
    fig.subplots_adjust(left=0.24, wspace=0.08)
    return save(fig, "07_cost_energy_fintech_roi.png")


def main() -> list[str]:
    s = load_json(SUMMARY_PATH)
    ev = load_json(RESULTS / "fintech_eval_20q_details.json")
    if not s or not ev:
        raise SystemExit("Missing results JSON - run the labs first.")
    return [chart1(s), chart2(s), chart3(s), chart4(s), chart5(s), chart6(s, ev), chart7(s)]


if __name__ == "__main__":
    main()
