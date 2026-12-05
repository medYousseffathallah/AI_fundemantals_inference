"""Lab 5 - Local LLM inference benchmark against Ollama (stdlib only).

For each model:
  1. unload everything (``keep_alive: 0``) so the 8 GiB RX 7600S starts clean;
  2. cold warm-up request (records real load time) then ``/api/ps`` placement;
  3. N measured iterations of a ~180-token AML alert prompt (``num_predict``
     160, ``temperature`` 0.1); a unique request id is prepended so Ollama's
     prompt-prefix cache cannot skip prefill;
  4. (selected models) a ~1,700-word prospectus prompt to show TTFT scaling;
  5. compare decode tok/s with the bandwidth ceiling: bandwidth / weights size;
  6. unload the model again.
Results merge per model into ``results/lab5_ollama_benchmark.json``.
"""
from __future__ import annotations

import argparse
import statistics
import uuid

from common import (BENCHMARK_MODELS, CPU_BANDWIDTH_GBS, GPU_BANDWIDTH_GBS, RESULTS, generate,
                    list_tags, load_json, loaded_status, model_architecture, model_metadata,
                    now_iso, save_json, unload_all, unload_model, update_summary)
from fintech_prompts import LONG_PROMPT, STANDARD_PROMPT, word_count

OUT = RESULTS / "lab5_ollama_benchmark.json"
LONG_PROMPT_MODELS = ("qwen2.5:3b-instruct-q4_K_M", "martain7r/finance-llama-8b:q4_k_m")
NUM_CTX = 8192
STD_OPTIONS = {"num_predict": 160, "temperature": 0.1, "seed": 42, "num_ctx": NUM_CTX}
LONG_OPTIONS = {"num_predict": 160, "temperature": 0.1, "seed": 42, "num_ctx": NUM_CTX}


def _nonce_prompt(prompt: str) -> str:
    return f"[request-id {uuid.uuid4().hex[:8]}]\n{prompt}"


def _median(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.median(vals), 3) if vals else None


def bandwidth_check(gen_tok_s: float, weights_gb: float, placement: dict) -> dict:
    """Compare measured decode speed with the memory-bandwidth roofline."""
    gpu_frac = placement["gpu_pct"] / 100.0
    if gpu_frac >= 0.999:
        bw, basis = GPU_BANDWIDTH_GBS, "RX 7600S GDDR6 (100% GPU)"
    else:
        # Time per token = GPU part / GPU bw + CPU part / DDR5 bw (layers run sequentially).
        t = weights_gb * gpu_frac / GPU_BANDWIDTH_GBS + weights_gb * (1 - gpu_frac) / CPU_BANDWIDTH_GBS
        bw, basis = weights_gb / t, f"split {placement['processor']} (harmonic GPU/DDR5)"
    ceiling = bw / weights_gb
    return {"bandwidth_gbs": round(bw, 1), "basis": basis, "weights_gb": weights_gb,
            "theoretical_max_tok_s": round(ceiling, 1),
            "efficiency_pct": round(100 * gen_tok_s / ceiling, 1),
            "effective_bandwidth_gbs": round(gen_tok_s * weights_gb, 1)}


def bench_model(name: str, iters: int, tags: dict) -> dict:
    """Run the full Lab 5 protocol for one model and return its record."""
    meta = model_metadata(name, tags)
    if not meta["installed"]:
        raise SystemExit(f"model {name} is not installed in Ollama")
    print(f"\n=== {name} ({meta['parameter_size']}, {meta['quantization_level']}, {meta['size_gb']} GB) ===")
    unload_all()
    warm = generate(name, "Reply with the single word READY.", {"num_predict": 8, "temperature": 0.0,
                                                                "num_ctx": NUM_CTX})
    placement = loaded_status(name)
    print(f"cold load {warm['metrics']['load_duration_s']:.2f}s | placement {placement['processor']} "
          f"(VRAM {placement['size_vram_gb']} / {placement['size_gb']} GB)")
    runs = []
    for i in range(iters):
        r = generate(name, _nonce_prompt(STANDARD_PROMPT), STD_OPTIONS)
        m = r["metrics"]
        runs.append({**m, "iteration": i + 1, "response_preview": r["response"][:400]})
        print(f"  iter {i + 1}: prompt {m['prompt_eval_count']} tok @ {m['prompt_tok_s']} tok/s, "
              f"TTFT {m['ttft_s']}s | decode {m['eval_count']} tok @ {m['gen_tok_s']} tok/s "
              f"(TPOT {m['tpot_ms']} ms)")
    gen_med = _median(runs, "gen_tok_s")
    record = {
        "model": name, "metadata": meta, "architecture": model_architecture(name),
        "placement": placement, "cold_load_s": warm["metrics"]["load_duration_s"],
        "options": STD_OPTIONS, "standard_prompt_words": word_count(STANDARD_PROMPT),
        "iterations": runs,
        "summary": {k: _median(runs, k) for k in ("ttft_s", "prompt_tok_s", "gen_tok_s", "tpot_ms",
                                                   "prompt_eval_count", "eval_count", "load_duration_s")},
        "bandwidth_check": bandwidth_check(gen_med, meta["size_gb"], placement),
    }
    if name in LONG_PROMPT_MODELS:
        r = generate(name, _nonce_prompt(LONG_PROMPT), LONG_OPTIONS)
        m = r["metrics"]
        record["long_prompt"] = {**m, "prompt_words": word_count(LONG_PROMPT),
                                 "ttft_ratio_vs_standard": round(m["ttft_s"] / record["summary"]["ttft_s"], 2),
                                 "response_preview": r["response"][:600]}
        print(f"  LONG: {m['prompt_eval_count']} prompt tok, TTFT {m['ttft_s']}s "
              f"({m['prompt_tok_s']} tok/s prefill), decode {m['gen_tok_s']} tok/s")
    bc = record["bandwidth_check"]
    print(f"  roofline {bc['theoretical_max_tok_s']} tok/s ({bc['basis']}) -> efficiency {bc['efficiency_pct']}%")
    unload_model(name)
    return record


def summarize(results: dict) -> dict:
    """Compact per-model table for the consolidated summary."""
    rows = []
    for name in BENCHMARK_MODELS + [m for m in results if m not in BENCHMARK_MODELS]:
        rec = results.get(name)
        if not rec:
            continue
        s, md, bc = rec["summary"], rec["metadata"], rec["bandwidth_check"]
        rows.append({"model": name, "parameter_size": md["parameter_size"],
                     "quantization_level": md["quantization_level"], "size_gb": md["size_gb"],
                     "context_length": md["context_length"], "processor": rec["placement"]["processor"],
                     "gpu_pct": rec["placement"]["gpu_pct"], "cold_load_s": rec["cold_load_s"],
                     "ttft_s": s["ttft_s"], "prompt_tok_s": s["prompt_tok_s"], "gen_tok_s": s["gen_tok_s"],
                     "tpot_ms": s["tpot_ms"], "theoretical_max_tok_s": bc["theoretical_max_tok_s"],
                     "bandwidth_efficiency_pct": bc["efficiency_pct"],
                     "long_prompt_tokens": rec.get("long_prompt", {}).get("prompt_eval_count"),
                     "long_prompt_ttft_s": rec.get("long_prompt", {}).get("ttft_s"),
                     "long_prompt_prefill_tok_s": rec.get("long_prompt", {}).get("prompt_tok_s")})
    return {"rows": rows}


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=BENCHMARK_MODELS)
    ap.add_argument("--iters", type=int, default=2)
    args = ap.parse_args()
    tags = list_tags()
    data = load_json(OUT, {}) or {}
    results = data.get("models", {})
    for name in args.models:
        results[name] = bench_model(name, args.iters, tags)
        data = {"run_at": now_iso(), "num_ctx": NUM_CTX, "models": results}
        save_json(OUT, data)  # persist after every model
    data["table"] = summarize(results)["rows"]
    save_json(OUT, data)
    update_summary("lab5_ollama", {"run_at": data["run_at"], "num_ctx": NUM_CTX, "table": data["table"]})
    print("\nmodel                                  quant   GB    proc        TTFT s  prefill t/s  decode t/s  eff%")
    for r in data["table"]:
        print(f"{r['model']:<38} {r['quantization_level']:<7}{r['size_gb']:<6}{r['processor']:<12}"
              f"{r['ttft_s']:<8}{r['prompt_tok_s']:<13}{r['gen_tok_s']:<12}{r['bandwidth_efficiency_pct']}")
    return data


if __name__ == "__main__":
    main()
