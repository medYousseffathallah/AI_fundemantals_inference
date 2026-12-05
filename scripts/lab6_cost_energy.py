"""Lab 6 - Cost & energy per token, and a 10M tokens/month FinTech TCO.

Local rows use the REAL decode speeds measured in Lab 5 on this laptop.
Comparison rows are clearly labelled reference scenarios:
  * gaming GPU and H100 single-user speeds are *estimated* by applying the
    bandwidth efficiency measured here (Finance-Llama-8B on the RX 7600S) to
    their published memory bandwidth (roofline rule);
  * H100 64-user continuous batching uses a reference aggregate of 3,000 tok/s;
  * commercial APIs use list prices of $3 and $15 per 1M output tokens.

Formulas:  J/token = W / (tok/s);  kWh/1M = J/token x 1e6 / 3.6e6;
electricity $/1M = kWh/1M x $/kWh;  hardware $/1M = ($/hour) x hours per 1M tokens.
"""
from __future__ import annotations

from common import (CPU_ACTIVE_W, GPU_ACTIVE_W, RESULTS, load_json, now_iso, save_json,
                    update_summary)

PRICE_KWH = 0.30
MONTHLY_TOKENS = 10_000_000
HOURS_PER_YEAR = 365 * 24
# Ownership assumptions (straight-line, 3 years, 24/7 availability).
LAPTOP_COST_USD, LAPTOP_YEARS = 1600.0, 3
GAMING_PC_COST_USD, GAMING_YEARS = 2800.0, 3
GAMING_GPU_W, GAMING_GPU_BW_GBS = 350.0, 1008.0       # RTX 4090-class
H100_W, H100_BW_GBS, H100_RATE_HR = 700.0, 3350.0, 2.50  # H100 SXM, on-demand rental
H100_FP16_8B_GB = 16.06                               # Llama-3.1-8B BF16 weights
H100_BATCH_TOK_S = 3000.0                             # reference: 64 concurrent users, vLLM
API_PRICES = {"Cloud API (budget, $3/1M out)": 3.0, "Cloud API (frontier, $15/1M out)": 15.0}
REF_8B_MODEL = "martain7r/finance-llama-8b:q4_k_m"


def scenario(name: str, tok_s: float, watts: float, hw_per_hour: float, *, kind: str,
             source: str, electricity_included: bool = False, fixed_monthly: float = 0.0) -> dict:
    """Return per-token energy/cost metrics and the 10M tokens/month TCO."""
    j_tok = watts / tok_s
    kwh_1m = j_tok * 1e6 / 3.6e6
    hours_1m = 1e6 / tok_s / 3600
    elec_1m = 0.0 if electricity_included else kwh_1m * PRICE_KWH
    hw_1m = hw_per_hour * hours_1m
    hours_month = hours_1m * MONTHLY_TOKENS / 1e6
    # Owned hardware is a fixed monthly cost; rented hardware is paid per hour used.
    monthly = (fixed_monthly if fixed_monthly else hw_1m * MONTHLY_TOKENS / 1e6) + elec_1m * MONTHLY_TOKENS / 1e6
    return {"scenario": name, "kind": kind, "source": source, "tok_s": round(tok_s, 2), "power_w": watts,
            "j_per_token": round(j_tok, 4), "kwh_per_1m": round(kwh_1m, 4),
            "electricity_usd_per_1m": round(elec_1m, 4), "hardware_usd_per_1m": round(hw_1m, 4),
            "total_usd_per_1m": round(elec_1m + hw_1m, 4), "compute_hours_per_month": round(hours_month, 1),
            "fits_in_month": hours_month <= 730, "monthly_tco_usd": round(monthly, 2)}


def run() -> dict:
    lab5 = load_json(RESULTS / "lab5_ollama_benchmark.json")
    if not lab5 or "table" not in lab5:
        raise SystemExit("Run scripts/lab5_ollama_benchmark.py first (needs measured tok/s).")
    laptop_hr = LAPTOP_COST_USD / (LAPTOP_YEARS * HOURS_PER_YEAR)
    gaming_hr = GAMING_PC_COST_USD / (GAMING_YEARS * HOURS_PER_YEAR)
    rows = []
    eff = None
    for r in lab5["table"]:
        w = GPU_ACTIVE_W if r["gpu_pct"] >= 50 else CPU_ACTIVE_W
        rows.append(scenario(f"Laptop RX 7600S - {r['model']} ({r['quantization_level']})", r["gen_tok_s"], w,
                             laptop_hr, kind="measured", fixed_monthly=LAPTOP_COST_USD / (LAPTOP_YEARS * 12),
                             source=f"Lab 5 measured decode, {r['processor']}"))
        if r["model"] == REF_8B_MODEL:
            eff = r["bandwidth_efficiency_pct"] / 100
            q4_gb = r["size_gb"]
    if eff is None:  # 8B not benchmarked yet: fall back to the mean measured efficiency
        eff = sum(r["bandwidth_efficiency_pct"] for r in lab5["table"]) / len(lab5["table"]) / 100
        q4_gb = 4.92
    gaming_tok = GAMING_GPU_BW_GBS / q4_gb * eff
    h100_tok = H100_BW_GBS / H100_FP16_8B_GB * eff
    rows += [
        scenario("Gaming GPU 8B Q4 (350 W, owned)", gaming_tok, GAMING_GPU_W, gaming_hr, kind="estimated",
                 fixed_monthly=GAMING_PC_COST_USD / (GAMING_YEARS * 12),
                 source=f"{GAMING_GPU_BW_GBS:.0f} GB/s / {q4_gb} GB x measured efficiency {eff:.0%}"),
        scenario("Cloud H100 8B FP16 - 1 user ($2.50/h)", h100_tok, H100_W, H100_RATE_HR, kind="estimated",
                 electricity_included=True,
                 source=f"{H100_BW_GBS:.0f} GB/s / {H100_FP16_8B_GB} GB x measured efficiency {eff:.0%}"),
        scenario("Cloud H100 8B - 64 users, continuous batching", H100_BATCH_TOK_S, H100_W, H100_RATE_HR,
                 kind="reference", electricity_included=True, source="reference aggregate 3,000 tok/s (vLLM)"),
    ]
    for name, price in API_PRICES.items():
        rows.append({"scenario": name, "kind": "list price", "source": "per-token pricing", "tok_s": None,
                     "power_w": None, "j_per_token": None, "kwh_per_1m": None, "electricity_usd_per_1m": 0.0,
                     "hardware_usd_per_1m": price, "total_usd_per_1m": price, "compute_hours_per_month": None,
                     "fits_in_month": True, "monthly_tco_usd": round(price * MONTHLY_TOKENS / 1e6, 2)})
    return {"run_at": now_iso(), "assumptions": {
        "electricity_usd_per_kwh": PRICE_KWH, "monthly_tokens": MONTHLY_TOKENS,
        "laptop_gpu_active_w": GPU_ACTIVE_W, "laptop_cpu_active_w": CPU_ACTIVE_W,
        "laptop_cost_usd": LAPTOP_COST_USD, "gaming_pc_cost_usd": GAMING_PC_COST_USD, "amortization_years": 3,
        "h100_rate_usd_per_hour": H100_RATE_HR, "measured_bandwidth_efficiency_used": round(eff, 3),
        "monthly_tco_rule": "owned = fixed monthly amortization + electricity; rented = hourly rate x hours used; "
                            "API = price x tokens"}, "rows": rows}


def main() -> dict:
    result = run()
    save_json(RESULTS / "lab6_cost_energy.json", result)
    update_summary("lab6_cost_energy", result)
    print(f"{'scenario':<62}{'tok/s':>8}{'J/tok':>8}{'$/1M':>9}{'h/month':>9}{'$/month':>10}")
    for r in result["rows"]:
        print(f"{r['scenario']:<62}{r['tok_s'] or '-':>8}{r['j_per_token'] or '-':>8}"
              f"{r['total_usd_per_1m']:>9.3f}{r['compute_hours_per_month'] or '-':>9}{r['monthly_tco_usd']:>10.2f}")
    return result


if __name__ == "__main__":
    main()
