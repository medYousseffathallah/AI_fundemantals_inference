# Local LLM Inference & Quantization for FinTech: Technical Report

**AI Fundamentals, Session 4: Lab & Course Project** · AMD Ryzen 9 7940HS · Radeon RX 7600S 8 GB (ROCm `gfx1102`, 256 GB/s) · Ollama 0.40.19 · GGUF `Q4_K_M` / `Q8_0`
All figures are measured on this machine and read from `results/*.json` unless marked *assumed*, *estimated* or *reference*.

**Recommendation.** Deploy `qwen2.5:3b-instruct-q4_K_M` on-premises at temperature 0.0–0.1. It scored **17/20 (85%)** on our FinTech evaluation at **89.4 tok/s** with **1.93 GB** of weights, beating the finance-tuned 8B by **+20 pp** at **2.04×** its decode speed. Wrap it with a calculator tool, RAG and human sign-off.

---

## 1. Local FinTech AI assistant

| Component | What it does |
|---|---|
| [`workflow/Modelfile.fintech`](../workflow/Modelfile.fintech) | Builds `fintech-analyst` `FROM martain7r/finance-llama-8b:q4_k_m` with `temperature 0.1`, `top_p 0.9`, `num_ctx 4096` (weights + 0.5 GiB FP16 KV cache stay in VRAM) and a SYSTEM prompt that scopes it to KYC/AML triage, compliance Q&A, financial ratios and strict JSON. It forbids inventing figures and leaves final SAR or credit decisions to humans. |
| [`scripts/fintech_assistant.py`](../scripts/fintech_assistant.py) | CLI with three modes: `triage` (alert → `{risk_level, red_flags, justification, next_step}`), `qa` (≤5-sentence compliance answer) and `extract` (free text → ISO-4217/ISO-8601 JSON). It also prints live telemetry: TTFT, prompt and decode tok/s, and energy as *assumed* active power × time. |

Sample runs ([`results/assistant_samples.md`](../results/assistant_samples.md), 100% GPU):
- **Triage:** a mule-account alert was labelled `HIGH_RISK` with valid JSON. TTFT 0.65 s, 43.4 tok/s, 103 tokens.
- **Extract:** a card-dispute email became exact JSON (`amount: 1249`, `GBP`, `2025-02-03`) in 61 tokens.
- **QA, a failure we kept in the record:** asked about PSD2 strong customer authentication, the model produced a wrong €30 rule and then invented "exemptions" (lost, inactive, unverified cards) until it hit the 300-token cap. This is why we would not use `fintech-analyst` for free-form regulatory answers.

## 2. Measured hardware & Lab 5 inference benchmarks

**Protocol.** Each model was unloaded first (`keep_alive 0`), then cold-loaded. We ran an AML alert prompt (`num_predict 160`, T = 0.1, `num_ctx 8192`) and took the median of 2 runs, with a unique nonce per request to defeat prefix caching. `/api/ps` confirmed **100% GPU** placement for every model.

| Model | Weights | Cold load | TTFT | Prefill tok/s | Decode tok/s | Ceiling (256 GB/s ÷ size) | BW efficiency |
|---|---|---|---|---|---|---|---|
| `llama3.2:1b` (Q8_0) | 1.32 GB | 3.9 s | 0.04 s | 5,815 | **133.7** | 194 | 69.0% |
| `qwen2.5:3b-instruct-q4_K_M` | 1.93 GB | 4.4 s | 0.17 s | 1,659 | **89.4** | 133 | 67.4% |
| `qwen2.5:3b-instruct-q8_0` | 3.29 GB | 6.6 s | 0.11 s | 2,343 | **59.1** | 78 | 75.8% |
| `martain7r/finance-llama-8b:q4_k_m` | 4.92 GB | 8.4 s | 0.28 s | 1,883 | **43.9** | 52 | 84.4% |

- **Bandwidth rule.** Decode streams every weight once per token, so `tok/s ≤ memory bandwidth ÷ weight size`. All four models reach 67.4–84.4% of that ceiling. Decode speed tracks bytes per token, not parameter count.
- **Prefill vs decode.** Prefill (TTFT) is compute-bound. Decode is bandwidth-bound. `Q8_0` prefills faster than `Q4_K_M` (2,343 vs 1,659 tok/s) but decodes 34% slower, and decode dominates generation time.
- **Long-prompt scaling (1,713-word prospectus).** TTFT rose from 0.17 s to **1.08 s** on Qwen Q4 (2,372 tokens) and from 0.28 s to **2.51 s** on Finance-8B (2,591 tokens). Keep RAG contexts tight.
- **Quantization head-to-head.** For the same Qwen weights, `Q8_0` uses **+70%** disk (3.29 vs 1.93 GB), +63% resident VRAM (3.52 vs 2.16 GB at 4K context) and +51% energy per token. It runs **−34%** slower at decode and scores **one fewer** correct answer (16/20 vs 17/20).

## 3. 20-question FinTech evaluation & hand-audited failure analysis

**Design** ([`scripts/fintech_eval_20q.py`](../scripts/fintech_eval_20q.py)): 5 domains × 4 questions with greedy decoding (T = 0.0, `num_predict 220`, seed 42) and transparent automatic graders. The graders are numeric tolerance (arithmetic), exact `LABEL:` / `SENTIMENT:` match, a keyword rubric needing ≥ 2/3 of the concepts (compliance), and strict `json.loads` + keys + exact amounts (JSON).

| Model | Correct | Arithmetic | AML triage | Compliance | Sentiment | JSON | Median decode |
|---|---|---|---|---|---|---|---|
| `qwen2.5:3b-instruct-q4_K_M` | **17/20 (85%)** | 3/4 | 3/4 | 4/4 | 3/4 | 4/4 | 90.0 tok/s |
| `qwen2.5:3b-instruct-q8_0` | 16/20 (80%) | 2/4 | 3/4 | 4/4 | 3/4 | 4/4 | 59.4 tok/s |
| `martain7r/finance-llama-8b:q4_k_m` | 13/20 (65%) | 2/4 | 2/4 | 4/4 | 2/4 | 3/4 | 45.4 tok/s |
| `fintech-analyst` (custom Modelfile) | 13/20 (65%) | 2/4 | 1/4 | 3/4 | 3/4 | 4/4 | 44.6 tok/s |
| `llama3.2:1b` (Q8_0) | 12/20 (60%) | 2/4 | 3/4 | 1/4 | 3/4 | 3/4 | 136.5 tok/s |

**Hand audit of the failures** ([`results/fintech_eval_20q_details.json`](../results/fintech_eval_20q_details.json)):
- **Universal miss on A4 (3-year CAGR, expected 13.19%).** All five models were wrong. Their answers ran from 14.51% to 26.00%, and both 8B variants used a simple average ((58 − 40) / 3 = 18.67%). Multi-step compounding needs **deterministic tool-calling**, not token prediction.
- **Universal miss on T4 (seasonal cash uptick, expected `MEDIUM_RISK`).** Four of five models over-escalated to `HIGH_RISK` and `llama3.2:1b` gave no valid label. That pattern produces costly false positives, so analysts must stay in the loop.
- **Format adherence decides the 8B result.** Finance-Llama-8B skipped the required `ANSWER:` / `LABEL:` line on **7 of 12** format-graded questions, and `fintech-analyst` skipped it on 6. Qwen Q4 skipped it on **0**. The base image ships a ~290-token "FinanceBot" SYSTEM prompt that competes with task instructions. Arithmetic slips followed, e.g. net interest margin computed as 84 / 36 = 233% (expected 3.0%).
- **The custom prompt fixed JSON (4/4) but not triage (1/4).** That fits the hallucinating QA sample in §1: a domain system prompt cannot replace a stronger base model.
- **Qwen Q4's three misses** were A4, T4 and S4 ("mixed but positive" headline read as `NEUTRAL`).

## 4. Lab 6/7 cost, energy & concurrency, and the production architecture

**Lab 6 assumptions:** 65 W GPU / 45 W CPU *assumed* active power, $0.30/kWh, a $1,600 laptop amortised over 3 years, and H100 at $2.50/h. Gaming-GPU and single-user H100 speeds are *estimated* from published bandwidth × our measured 84% efficiency. The 64-user H100 figure is a *reference* vLLM aggregate (3,000 tok/s). API prices are *list prices*.

| Scenario | J / token | $ / 1M tokens (full utilisation) | 10M tok/month TCO |
|---|---|---|---|
| Laptop RX 7600S, measured (1B → 8B) | 0.49–1.48 | **$0.17–$0.51** (Qwen Q4: $0.25) | $44.85–$45.68 |
| Gaming GPU 8B Q4, estimated | 2.02 | $0.34 | $79.46 |
| Cloud H100 8B FP16, 1 user, estimated | 3.98 | $3.94 | $39.45 |
| Cloud H100, 64 users, continuous batching (reference) | 0.23 | $0.23 | $2.31 |
| Cloud API, list price (budget → frontier) | n/a | $3.00 → $15.00 | $30 → $150 |

Local inference is **12–60× cheaper per marginal token** than list-price APIs. At low volume, though, the fixed laptop amortisation (~$44/month) dominates. From the Lab 6 assumptions we derive break-even with the $3/1M budget API at **≈15M tokens/month** and with the $15/1M frontier API at ≈3M tokens/month. The strongest case for local is therefore data sovereignty (GDPR, PCI-DSS) plus sustained volume, not cheapness at any scale. A single-user H100 is the most expensive option per token. It only becomes cheap when continuous batching keeps it full.

**Lab 7 concurrency** (`qwen2.5:3b-instruct-q4_K_M`, 128 new tokens). Aggregate throughput stayed flat at **84.1 → 86.1 → 85.9 tok/s** for 1, 4 and 8 concurrent requests. Mean TTFT rose **0.07 → 2.01 → 4.76 s** and p95 latency rose 1.49 → 9.46 s. Ollama queues requests rather than scaling throughput. For KV memory (Lab 4), Qwen's 2 KV heads cost 36 KiB/token, which fits **44 analysts at 4K context** on 8 GB. Llama-3.1-8B's 8 heads cost 128 KiB/token, which fits **6**.

**Production architecture**
1. **Edge / mobile:** `llama3.2:1b` Q8_0 (1.32 GB, 133.7 tok/s, 60%). Use it for routing, pre-filtering and offline drafts only.
2. **On-premise compliance (recommended):** `qwen2.5:3b-instruct-q4_K_M` at T = 0.0–0.1 for labels, JSON and thresholds. Lab 3 found 0.0% wrong thresholds and 0.0% invalid JSON at T ≤ 0.2, against 31.3% and 10.0% at T = 1.5. Add Python calculator tool-calling for ratios and CAGR, RAG over internal policy, and analyst sign-off on SARs.
3. **High concurrency (> 10 users):** vLLM with PagedAttention and continuous batching on datacentre GPUs. Ollama's per-GPU throughput does not grow with users.

*Limitations:* 20 questions is a small sample, so one question equals 5 pp. Power is assumed, not metered. Lab 5 reports the median of 2 runs. Compliance grading is keyword-based. Lab 7 measured Ollama only; vLLM figures are reference values.
