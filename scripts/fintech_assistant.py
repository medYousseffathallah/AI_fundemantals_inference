"""Local FinTech AI assistant CLI on top of Ollama (default model: fintech-analyst).

Modes:
  triage   - AML / fraud alert -> JSON {risk_level, red_flags, justification, next_step}
  qa       - compliance / regulation question -> concise prose answer
  extract  - free-text dispute / payment -> strict JSON fields

Prints the answer plus live telemetry: TTFT (prefill), prompt and decode
tok/s, and an energy estimate (active power x inference time).

Examples:
  python scripts/fintech_assistant.py --mode triage --input "6 cash deposits of $9,800 ..."
  python scripts/fintech_assistant.py --demo          # run 3 sample queries, save results/assistant_samples.*
"""
from __future__ import annotations

import argparse
import json

from common import (CPU_ACTIVE_W, FINTECH_MODEL, GPU_ACTIVE_W, RESULTS, generate, loaded_status,
                    now_iso, save_json, unload_model)

PROMPTS = {
    "triage": ("Triage this AML/fraud alert. Return ONLY a JSON object with keys: risk_level (one of "
               "HIGH_RISK, MEDIUM_RISK, LOW_RISK), red_flags (array of short strings), justification "
               "(one sentence), next_step (one sentence).\n\nAlert: {input}"),
    "qa": "Answer this banking compliance question in at most 5 sentences.\n\nQuestion: {input}",
    "extract": ("Extract the payment/dispute details from the text. Return ONLY a JSON object with keys: "
                "customer_name, amount (number), currency (ISO-4217), merchant, transaction_date (ISO-8601), "
                "card_last4, request_type.\n\nText: {input}"),
}
JSON_MODES = {"triage", "extract"}

SAMPLES = {
    "triage": ("Customer onboarded 3 weeks ago as a freelance designer (expected turnover EUR 3,000/month). "
               "In 5 days the account received 17 SEPA instant transfers of EUR 450-990 from unrelated "
               "individuals, total EUR 12,940; 95% was forwarded within 2 hours to a crypto-asset exchange. "
               "Login IPs rotate between 3 countries."),
    "qa": ("Under PSD2, when is strong customer authentication required for an online card payment, and "
           "name two exemptions a bank may apply."),
    "extract": ("Hi, this is Daniel Okafor. My card ending 9031 was charged GBP 1,249.00 by 'SkyHigh Travel' "
                "on 3 February 2025 for a flight that was cancelled, and I never got a refund. I want to "
                "dispute this charge."),
}


def ask(mode: str, text: str, model: str = FINTECH_MODEL) -> dict:
    """Run one assistant query and return answer + telemetry."""
    r = generate(model, PROMPTS[mode].format(input=text), {"num_predict": 300},
                 fmt="json" if mode in JSON_MODES else None)
    m = r["metrics"]
    placement = loaded_status(model) or {"gpu_pct": 0.0, "processor": "unknown"}
    watts = GPU_ACTIVE_W if placement["gpu_pct"] >= 50 else CPU_ACTIVE_W
    infer_s = m["ttft_s"] + (r["raw"].get("eval_duration", 0) / 1e9)
    parsed = None
    if mode in JSON_MODES:
        try:
            parsed = json.loads(r["response"])
        except json.JSONDecodeError:
            parsed = None
    return {"mode": mode, "model": model, "input": text, "response": r["response"].strip(),
            "parsed_json": parsed, "json_valid": parsed is not None if mode in JSON_MODES else None,
            "telemetry": {**m, "processor": placement["processor"], "assumed_power_w": watts,
                          "inference_s": round(infer_s, 3), "energy_j_est": round(watts * infer_s, 1)}}


def show(res: dict) -> None:
    """Pretty-print an answer and its telemetry."""
    t = res["telemetry"]
    print(f"\n[{res['mode'].upper()}] {res['model']}  ({t['processor']})")
    print("-" * 72)
    print(json.dumps(res["parsed_json"], indent=2, ensure_ascii=False) if res["parsed_json"] else res["response"])
    print("-" * 72)
    print(f"TTFT {t['ttft_s']:.3f}s | prompt {t['prompt_eval_count']} tok @ {t['prompt_tok_s']} tok/s | "
          f"decode {t['eval_count']} tok @ {t['gen_tok_s']} tok/s | load {t['load_duration_s']:.2f}s | "
          f"~{t['energy_j_est']} J @ {t['assumed_power_w']:.0f} W")


def write_samples(samples: list[dict]) -> None:
    """Save demo outputs as JSON, plain text and Markdown."""
    save_json(RESULTS / "assistant_samples.json", {"run_at": now_iso(), "samples": samples})
    lines_md = ["# FinTech Assistant - sample outputs", "", f"Model: `{samples[0]['model']}`", ""]
    lines_txt = []
    for s in samples:
        t = s["telemetry"]
        body = json.dumps(s["parsed_json"], indent=2, ensure_ascii=False) if s["parsed_json"] else s["response"]
        tele = (f"TTFT {t['ttft_s']}s | decode {t['gen_tok_s']} tok/s | prompt {t['prompt_tok_s']} tok/s | "
                f"{t['eval_count']} tokens | ~{t['energy_j_est']} J | {t['processor']}")
        lines_md += [f"## Mode: `{s['mode']}`", "", f"**Input:** {s['input']}", "",
                     "```json" if s["parsed_json"] else "```", body, "```", "", f"*{tele}*", ""]
        lines_txt += [f"=== {s['mode'].upper()} ===", f"INPUT: {s['input']}", "", body, "", tele, ""]
    (RESULTS / "assistant_samples.md").write_text("\n".join(lines_md), encoding="utf-8")
    (RESULTS / "assistant_samples.txt").write_text("\n".join(lines_txt), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=FINTECH_MODEL)
    ap.add_argument("--mode", choices=list(PROMPTS), default="qa")
    ap.add_argument("--input", help="alert / question / text to process")
    ap.add_argument("--demo", action="store_true", help="run the 3 built-in samples and save them")
    ap.add_argument("--unload", action="store_true", help="unload the model when done")
    args = ap.parse_args()
    if args.demo:
        samples = [ask(mode, text, args.model) for mode, text in SAMPLES.items()]
        for s in samples:
            show(s)
        write_samples(samples)
        print(f"\nSaved {RESULTS / 'assistant_samples.json'} (+ .md, .txt)")
    else:
        if not args.input:
            ap.error("--input is required unless --demo is used")
        show(ask(args.mode, args.input, args.model))
    if args.demo or args.unload:
        unload_model(args.model)


if __name__ == "__main__":
    main()
