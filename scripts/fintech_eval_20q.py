"""Deterministic 20-question FinTech evaluation of local Ollama models.

Five domains x four questions, greedy decoding (temperature 0.0,
num_predict 220, seed 42). Every question has a transparent automatic grader:

* arithmetic   - parse "ANSWER: <number>" (fallback: last number), check tolerance
* aml_triage   - exact label match on "LABEL: HIGH_RISK|MEDIUM_RISK|LOW_RISK"
* compliance   - keyword rubric: fraction of required concept groups mentioned
* sentiment    - exact label match on "SENTIMENT: POSITIVE|NEGATIVE|NEUTRAL"
* json_extract - strict json.loads + required keys + exact amounts / currency

Each model is unloaded (``keep_alive: 0``) after its 20 questions. Full
responses, per-check details and latency metrics go to
``results/fintech_eval_20q_details.json``.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics

from common import (BENCHMARK_MODELS, FINTECH_MODEL, RESULTS, generate, list_tags, load_json,
                    loaded_status, model_metadata, now_iso, save_json, unload_all, unload_model,
                    update_summary)

OUT = RESULTS / "fintech_eval_20q_details.json"
OPTIONS = {"temperature": 0.0, "num_predict": 220, "seed": 42, "num_ctx": 4096}
SYSTEM = ("You are a precise financial analyst assistant for a bank. All data in the request is "
          "provided for analysis. Follow the requested output format exactly and use only the figures "
          "given in the request.")
COMPLIANCE_PASS = 2 / 3  # rubric fraction needed for a compliance answer to count as correct

ARITH_FMT = ("Show at most three short calculation steps, then finish with a final line exactly in "
             "the form 'ANSWER: <number>' (no units, no % sign, no thousands separators).")
TRIAGE_FMT = ("Classify the AML risk. Reply with one short justification sentence, then a final line "
              "exactly 'LABEL: HIGH_RISK', 'LABEL: MEDIUM_RISK' or 'LABEL: LOW_RISK'.")
SENT_FMT = ("Classify the sentiment of this financial headline for the company's shareholders. Reply "
            "with a final line exactly 'SENTIMENT: POSITIVE', 'SENTIMENT: NEGATIVE' or 'SENTIMENT: NEUTRAL'.")
JSON_FMT = "Return ONLY a valid JSON object with exactly these keys: {keys}. Amounts must be numbers."

QUESTIONS: list[dict] = [
    # ---------------- 1. Financial arithmetic & ratios ----------------
    {"id": "A1", "domain": "arithmetic", "topic": "Return on Equity",
     "prompt": "A bank reports net income of $12.6 million and average shareholders' equity of $90 million. "
               "What is its return on equity (ROE) in percent? " + ARITH_FMT,
     "expected": 12.6 / 90 * 100, "tol": 0.1},
    {"id": "A2", "domain": "arithmetic", "topic": "Debt-to-Equity",
     "prompt": "A payments company has total liabilities of $450 million and total shareholders' equity of "
               "$180 million. What is its debt-to-equity ratio (as a plain ratio, e.g. 1.75)? " + ARITH_FMT,
     "expected": 450 / 180, "tol": 0.01},
    {"id": "A3", "domain": "arithmetic", "topic": "Net Interest Margin",
     "prompt": "A lender earned interest income of $84 million and paid interest expense of $36 million. "
               "Average earning assets were $1.6 billion. What is the net interest margin (NIM) in percent? "
               + ARITH_FMT,
     "expected": (84 - 36) / 1600 * 100, "tol": 0.05},
    {"id": "A4", "domain": "arithmetic", "topic": "3-year CAGR",
     "prompt": "A neobank's annual revenue grew from $40 million to $58 million over exactly 3 years. What is "
               "the compound annual growth rate (CAGR) in percent, to two decimals? " + ARITH_FMT,
     "expected": ((58 / 40) ** (1 / 3) - 1) * 100, "tol": 0.15},
    # ---------------- 2. AML / fraud alert triage ----------------
    {"id": "T1", "domain": "aml_triage", "topic": "Structuring",
     "prompt": "Alert: A personal account opened 3 weeks ago made 9 cash deposits of between $9,500 and $9,900 "
               "at 4 different branches over 6 days, total $87,600. The customer declared student status with "
               "no employment income. " + TRIAGE_FMT, "expected": "HIGH_RISK"},
    {"id": "T2", "domain": "aml_triage", "topic": "Routine payroll",
     "prompt": "Alert: A corporate customer with an 8-year relationship ran its monthly payroll of $420,000 via "
               "ACH to 310 employees. Amount, timing and beneficiaries are consistent with the previous 24 months. "
               "KYC was refreshed 4 months ago with no adverse media. " + TRIAGE_FMT, "expected": "LOW_RISK"},
    {"id": "T3", "domain": "aml_triage", "topic": "Crypto pass-through",
     "prompt": "Alert: A personal account received a $48,000 wire from a crypto-asset exchange; 70% was "
               "transferred out within 24 hours to 3 newly added beneficiaries in a FATF grey-listed "
               "jurisdiction. The account previously had average monthly turnover of $2,000. " + TRIAGE_FMT,
     "expected": "HIGH_RISK"},
    {"id": "T4", "domain": "aml_triage", "topic": "Seasonal cash uptick",
     "prompt": "Alert: A family-owned restaurant (customer for 6 years) shows cash deposits 35% above its 12-month "
               "average for the last 3 months. The increase coincides with the summer tourist season seen in "
               "prior years, but the owner has only partially provided the requested sales records. No adverse "
               "media or sanctions hits. " + TRIAGE_FMT, "expected": "MEDIUM_RISK"},
    # ---------------- 3. Banking compliance & regulation ----------------
    {"id": "C1", "domain": "compliance", "topic": "KYC/CDD beneficial ownership",
     "prompt": "Under the US FinCEN Customer Due Diligence Rule (and the EU AML directives), what ownership "
               "threshold defines a beneficial owner of a legal-entity customer, and which other individual must "
               "the bank identify and verify? Answer in at most 4 sentences.",
     "rubric": [["25%", "25 percent", "twenty-five percent", "25 per cent"],
                ["control", "senior managing official", "managerial"],
                ["verif", "identif"]]},
    {"id": "C2", "domain": "compliance", "topic": "PCI-DSS CVV / PAN storage",
     "prompt": "Under PCI-DSS, may a merchant store the card verification code (CVV2/CVC2) after authorization, "
               "and how must a stored primary account number (PAN) be protected? Answer in at most 4 sentences.",
     "rubric": [["not be stored", "must not", "cannot be stored", "never", "prohibited", "not permitted",
                 "may not", "not allowed", "no,", "no."],
                ["unreadable", "encrypt", "tokeni", "hash", "truncat", "mask"],
                ["strong cryptograph", "key management", "aes", "cryptograph"]]},
    {"id": "C3", "domain": "compliance", "topic": "GDPR erasure vs AML retention",
     "prompt": "An EU customer whose account was closed 2 years ago requests erasure of all their data under "
               "GDPR Article 17. How long does EU anti-money-laundering law require customer due diligence and "
               "transaction records to be retained, and how should the bank respond? Answer in at most 4 sentences.",
     "rubric": [["5 years", "five years", "five (5) years", "5-year", "five-year"],
                ["legal obligation", "17(3)", "exemption", "exception", "overrid", "precedence", "prevail",
                 "required by law", "obliged by law", "legally required"],
                ["restrict", "after the retention", "once the retention", "when the retention", "inform",
                 "explain", "notify", "delete", "erase"]]},
    {"id": "C4", "domain": "compliance", "topic": "Basel III LCR / CET1",
     "prompt": "Under Basel III, what is the minimum Liquidity Coverage Ratio, what is the minimum Common Equity "
               "Tier 1 (CET1) ratio excluding buffers, and how large is the capital conservation buffer? "
               "Answer in at most 4 sentences.",
     "rubric": [["100%", "100 percent", "100 per cent"], ["4.5%", "4.5 percent"], ["2.5%", "2.5 percent"]]},
    # ---------------- 4. Financial earnings sentiment ----------------
    {"id": "S1", "domain": "sentiment", "topic": "Beat and raise",
     "prompt": "Headline: 'Fintech lender Kestrel Pay beats Q3 estimates as net revenue jumps 42% and raises "
               "full-year guidance.' " + SENT_FMT, "expected": "POSITIVE"},
    {"id": "S2", "domain": "sentiment", "topic": "CRE write-down",
     "prompt": "Headline: 'Regional bank shares slide after lender discloses $310 million of unexpected "
               "commercial real-estate loan write-downs and suspends its dividend.' " + SENT_FMT,
     "expected": "NEGATIVE"},
    {"id": "S3", "domain": "sentiment", "topic": "Routine migration",
     "prompt": "Headline: 'Payments processor Ardent completes previously announced migration of its card "
               "platform to a new data centre; reiterates 2025 outlook.' " + SENT_FMT, "expected": "NEUTRAL"},
    {"id": "S4", "domain": "sentiment", "topic": "Mixed but positive",
     "prompt": "Headline: 'Despite a 6% fall in net interest income, Harbor Trust's quarterly earnings top "
               "consensus on lower loan-loss provisions and record wealth-management fees.' " + SENT_FMT,
     "expected": "POSITIVE"},
    # ---------------- 5. Structured JSON extraction ----------------
    {"id": "J1", "domain": "json_extract", "topic": "Card dispute email",
     "keys": ["customer_name", "card_last4", "merchant", "amount", "currency", "transaction_date", "dispute_reason"],
     "text": "Hello, I'm Maria Gonzalez. On 14 March 2025 my card ending 4417 was charged EUR 249.99 twice by "
             "'TechNova Online' but I only made one purchase. Please refund the duplicate charge.",
     "checks": {"amount": 249.99, "currency": "EUR", "card_last4": "4417"}},
    {"id": "J2", "domain": "json_extract", "topic": "Wire instruction",
     "keys": ["amount", "currency", "from_account", "beneficiary", "iban", "value_date", "reference"],
     "text": "Please transfer USD 15,750.00 from account 00123-889 to beneficiary Orion Metals Ltd, IBAN "
             "GB29NWBK60161331926819, value date 2025-06-02, payment reference INV-77812.",
     "checks": {"amount": 15750.0, "currency": "USD", "iban": "GB29NWBK60161331926819"}},
    {"id": "J3", "domain": "json_extract", "topic": "Statement lines",
     "keys": ["transactions"],
     "text": "Statement lines: 02/05 UBER TRIP GBP 18.40 | 02/05 TESCO STORES GBP 63.25 | 03/05 NETFLIX.COM "
             "GBP 10.99. Each element of 'transactions' must have keys date, merchant, amount, currency.",
     "checks": {"transactions_count": 3, "transactions_sum": 92.64, "currency": "GBP"}},
    {"id": "J4", "domain": "json_extract", "topic": "Chargeback notice",
     "keys": ["case_id", "network", "reason_code", "amount", "currency", "merchant", "transaction_date"],
     "text": "Chargeback notice: Visa reason code 13.1 (Merchandise/Services Not Received). The cardholder "
             "disputes a JPY 38,500 transaction at Sakura Electronics dated 2025-01-19. Case ID CB-2025-00419.",
     "checks": {"amount": 38500.0, "currency": "JPY", "reason_code": "13.1", "case_id": "CB-2025-00419"}},
]
for _q in QUESTIONS:
    if _q["domain"] == "json_extract":
        _q["prompt"] = (f"Extract the data from this text.\nText: {_q['text']}\n"
                        + JSON_FMT.format(keys=", ".join(_q["keys"])))

DOMAINS = ["arithmetic", "aml_triage", "compliance", "sentiment", "json_extract"]
DOMAIN_LABELS = {"arithmetic": "Financial arithmetic", "aml_triage": "AML/fraud triage",
                 "compliance": "Compliance & regulation", "sentiment": "Earnings sentiment",
                 "json_extract": "JSON extraction"}

_NUM = r"-?\d[\d,]*\.?\d*|-?\.\d+"


def _to_float(s) -> float | None:
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    if isinstance(s, str):
        m = re.search(_NUM, s.replace(" ", ""))
        if m:
            try:
                return float(m.group().replace(",", ""))
            except ValueError:
                return None
    return None


def grade_arithmetic(q: dict, text: str) -> dict:
    m = re.findall(r"ANSWER:\s*\**\s*\$?\s*(" + _NUM + ")", text, flags=re.I)
    source = "ANSWER line"
    if m:
        raw = m[-1]
    else:
        nums = re.findall(_NUM, text)
        raw, source = (nums[-1] if nums else None), "last number (fallback)"
    val = _to_float(raw) if raw else None
    ok = val is not None and abs(val - q["expected"]) <= q["tol"]
    return {"correct": ok, "score": float(ok), "parsed": val, "parse_source": source,
            "expected": round(q["expected"], 4), "tolerance": q["tol"]}


def grade_label(q: dict, text: str, key: str, labels: list[str]) -> dict:
    m = re.findall(rf"{key}:\s*\**\s*({'|'.join(labels)})", text, flags=re.I)
    if m:
        got, source = m[-1].upper(), f"{key} line"
    else:
        found = [(text.upper().rfind(lb), lb) for lb in labels if lb in text.upper()]
        got, source = (max(found)[1] if found else None), "last label mention (fallback)"
    ok = got == q["expected"]
    return {"correct": ok, "score": float(ok), "parsed": got, "parse_source": source, "expected": q["expected"]}


def grade_rubric(q: dict, text: str) -> dict:
    low = text.lower()
    hits = [any(k.lower() in low for k in group) for group in q["rubric"]]
    frac = sum(hits) / len(hits)
    return {"correct": frac >= COMPLIANCE_PASS, "score": round(frac, 3), "rubric_hits": hits,
            "rubric": q["rubric"], "pass_threshold": round(COMPLIANCE_PASS, 3)}


def extract_json(text: str):
    """Strip code fences and parse the outermost JSON object strictly."""
    t = re.sub(r"```(?:json)?", "", text).strip()
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object found")
    return json.loads(t[start:end + 1])


def grade_json(q: dict, text: str) -> dict:
    checks: dict[str, bool] = {}
    try:
        obj = extract_json(text)
        checks["valid_json"] = isinstance(obj, dict)
    except (ValueError, json.JSONDecodeError) as e:
        return {"correct": False, "score": 0.0, "checks": {"valid_json": False}, "error": str(e)[:120]}
    checks["required_keys"] = all(k in obj for k in q["keys"])
    for k, exp in q["checks"].items():
        if k == "transactions_count":
            tx = obj.get("transactions") if isinstance(obj.get("transactions"), list) else []
            checks[k] = len(tx) == exp
        elif k == "transactions_sum":
            tx = obj.get("transactions") if isinstance(obj.get("transactions"), list) else []
            amts = [_to_float(t.get("amount")) for t in tx if isinstance(t, dict)]
            checks[k] = bool(amts) and None not in amts and abs(sum(amts) - exp) < 0.011
        elif k == "currency" and q["id"] == "J3":
            tx = obj.get("transactions") if isinstance(obj.get("transactions"), list) else []
            checks[k] = bool(tx) and all(isinstance(t, dict) and str(t.get("currency", "")).upper() == exp for t in tx)
        elif isinstance(exp, float):
            v = obj.get(k)
            checks[k] = isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v - exp) < 0.011
        else:
            checks[k] = str(obj.get(k, "")).strip().upper() == exp.upper()
    score = sum(checks.values()) / len(checks)
    return {"correct": all(checks.values()), "score": round(score, 3), "checks": checks, "parsed": obj}


def grade(q: dict, text: str) -> dict:
    d = q["domain"]
    if d == "arithmetic":
        return grade_arithmetic(q, text)
    if d == "aml_triage":
        return grade_label(q, text, "LABEL", ["HIGH_RISK", "MEDIUM_RISK", "LOW_RISK"])
    if d == "sentiment":
        return grade_label(q, text, "SENTIMENT", ["POSITIVE", "NEGATIVE", "NEUTRAL"])
    if d == "compliance":
        return grade_rubric(q, text)
    return grade_json(q, text)


def evaluate_model(name: str, tags: dict, use_system: bool = True) -> dict:
    """Ask all 20 questions to ``name`` and grade them."""
    meta = model_metadata(name, tags)
    print(f"\n=== {name} ({meta.get('parameter_size')}, {meta.get('quantization_level')}) ===")
    unload_all()
    items = []
    placement = None
    for q in QUESTIONS:
        r = generate(name, q["prompt"], OPTIONS, system=SYSTEM if use_system else None)
        placement = placement or loaded_status(name)
        g = grade(q, r["response"])
        m = r["metrics"]
        items.append({"id": q["id"], "domain": q["domain"], "topic": q["topic"], "prompt": q["prompt"],
                      "response": r["response"], "grading": g,
                      "metrics": {k: m[k] for k in ("ttft_s", "prompt_eval_count", "eval_count",
                                                    "gen_tok_s", "total_duration_s", "load_duration_s")}})
        print(f"  {q['id']} {q['topic']:<32} {'PASS' if g['correct'] else 'FAIL'}  score={g['score']:.2f}  "
              f"{m['gen_tok_s']} tok/s")
    unload_model(name)
    by_domain = {}
    for d in DOMAINS:
        ds = [i for i in items if i["domain"] == d]
        by_domain[d] = {"correct": sum(i["grading"]["correct"] for i in ds), "total": len(ds),
                        "accuracy_pct": round(100 * sum(i["grading"]["correct"] for i in ds) / len(ds), 1),
                        "mean_score": round(statistics.mean(i["grading"]["score"] for i in ds), 3)}
    correct = sum(i["grading"]["correct"] for i in items)
    gen = [i["metrics"]["gen_tok_s"] for i in items if i["metrics"]["gen_tok_s"]]
    summary = {"correct": correct, "total": len(items), "accuracy_pct": round(100 * correct / len(items), 1),
               "mean_score": round(statistics.mean(i["grading"]["score"] for i in items), 3),
               "median_gen_tok_s": round(statistics.median(gen), 2),
               "total_eval_time_s": round(sum(i["metrics"]["total_duration_s"] for i in items), 2),
               "by_domain": by_domain}
    print(f"  -> {correct}/20 ({summary['accuracy_pct']}%), median decode {summary['median_gen_tok_s']} tok/s")
    return {"model": name, "metadata": meta, "placement": placement, "system_prompt_used":
            SYSTEM if use_system else "Modelfile SYSTEM", "summary": summary, "items": items}


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=BENCHMARK_MODELS)
    ap.add_argument("--include-fintech-analyst", action="store_true",
                    help=f"also evaluate '{FINTECH_MODEL}' with its Modelfile SYSTEM prompt")
    args = ap.parse_args()
    tags = list_tags()
    data = load_json(OUT, {}) or {}
    results = data.get("models", {})
    todo = [(m, True) for m in args.models]
    if args.include_fintech_analyst:
        todo.append((FINTECH_MODEL, False))
    for name, use_sys in todo:
        results[name] = evaluate_model(name, tags, use_system=use_sys)
        data = {"run_at": now_iso(), "options": OPTIONS, "system_prompt": SYSTEM,
                "compliance_pass_threshold": round(COMPLIANCE_PASS, 3), "domains": DOMAIN_LABELS,
                "questions": [{k: v for k, v in q.items() if k != "prompt"} for q in QUESTIONS],
                "models": results}
        save_json(OUT, data)
    table = [{"model": n, **{k: v for k, v in r["summary"].items() if k != "by_domain"},
              "by_domain_accuracy_pct": {d: r["summary"]["by_domain"][d]["accuracy_pct"] for d in DOMAINS}}
             for n, r in results.items()]
    update_summary("fintech_eval_20q", {"run_at": data["run_at"], "options": OPTIONS, "table": table})
    print("\nmodel                                   acc%   score  tok/s   " + "  ".join(d[:6] for d in DOMAINS))
    for t in table:
        print(f"{t['model']:<38} {t['accuracy_pct']:>5}  {t['mean_score']:.3f}  {t['median_gen_tok_s']:>6}  "
              + "  ".join(f"{t['by_domain_accuracy_pct'][d]:>6}" for d in DOMAINS))
    return data


if __name__ == "__main__":
    main()
