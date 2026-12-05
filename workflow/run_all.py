"""End-to-end orchestrator for the Session 4 inference labs.

Runs, in order: hardware probe, Labs 1-4 (CPU/NumPy), Lab 5 (Ollama benchmark),
FinTech 20Q eval, Lab 6 (cost/energy from Lab 5 speeds), Lab 7 (Ollama
concurrency), the fintech-analyst assistant smoke test and chart generation.
Each step writes its own JSON and merges into ``results/benchmark_summary.json``.

Usage (repo root):
  python workflow/run_all.py                 # everything
  python workflow/run_all.py --skip-ollama   # Labs 1-4 + charts only (no LLM server needed)
  python workflow/run_all.py --only lab5 lab6
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from common import FINTECH_MODEL, SUMMARY_PATH, list_tags, load_json, now_iso, ollama_alive, save_json  # noqa: E402

STEPS = [
    ("hardware", ["hardware_info.py"], False),
    ("lab1", ["lab1_latency_batching.py"], False),
    ("lab2", ["lab2_quantization.py"], False),
    ("lab3", ["lab3_sampling.py"], False),
    ("lab4", ["lab4_kv_cache.py"], False),
    ("lab5", ["lab5_ollama_benchmark.py"], True),
    ("eval20q", ["fintech_eval_20q.py", "--include-fintech-analyst"], True),
    ("lab6", ["lab6_cost_energy.py"], True),
    ("lab7", ["lab7_bonus_vllm_throughput.py", "--backend", "ollama", "--concurrency", "1", "4", "8"], True),
    ("assistant", ["fintech_assistant.py", "--demo"], True),
    ("charts", ["generate_charts.py"], False),
]


def run_step(name: str, argv: list[str]) -> dict:
    """Run one script as a subprocess from the repo root and time it."""
    print(f"\n{'=' * 72}\n>>> {name}: python scripts/{' '.join(argv)}\n{'=' * 72}", flush=True)
    t0 = time.perf_counter()
    rc = subprocess.run([sys.executable, str(SCRIPTS / argv[0]), *argv[1:]], cwd=ROOT).returncode
    return {"step": name, "returncode": rc, "seconds": round(time.perf_counter() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-ollama", action="store_true")
    ap.add_argument("--only", nargs="+", choices=[s[0] for s in STEPS])
    args = ap.parse_args()

    needs_llm = not args.skip_ollama
    if needs_llm and not ollama_alive():
        print("Ollama is not reachable at http://127.0.0.1:11434 - run workflow/setup.ps1 or use --skip-ollama")
        return 1
    if needs_llm and f"{FINTECH_MODEL}:latest" not in list_tags():
        print(f"'{FINTECH_MODEL}' missing: ollama create {FINTECH_MODEL} -f workflow/Modelfile.fintech")
        return 1

    log = []
    for name, argv, llm in STEPS:
        if args.only and name not in args.only:
            continue
        if llm and args.skip_ollama:
            continue
        res = run_step(name, argv)
        log.append(res)
        if res["returncode"] != 0:
            print(f"!! step {name} failed (rc={res['returncode']})")
            break

    summary = load_json(SUMMARY_PATH, {}) or {}
    summary["run_all"] = {"finished_at": now_iso(), "steps": log}
    save_json(SUMMARY_PATH, summary)
    print("\nStep timings:")
    for r in log:
        print(f"  {r['step']:<10} rc={r['returncode']}  {r['seconds']:>7.1f}s")
    return 0 if all(r["returncode"] == 0 for r in log) else 1


if __name__ == "__main__":
    sys.exit(main())
