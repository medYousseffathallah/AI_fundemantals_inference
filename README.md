# AI_fundemantals_inference

**Local LLM inference & quantization for FinTech.** This repo answers one question for a bank's risk and compliance teams with measured evidence: *which open model, at which quantization, can run fully on-premises on a single 8 GB GPU?*

> **Answer:** `qwen2.5:3b-instruct-q4_K_M` scored **17/20 (85%)** on a 20-question FinTech evaluation at **89.4 tok/s** decode with **1.93 GB** of weights, at **$0.25 per 1M tokens** (full utilisation). The finance-tuned `martain7r/finance-llama-8b:q4_k_m` scored 65% at 43.9 tok/s, so the 3B model wins by **+20 pp** at **2.04×** the speed.

| Deliverable | Link |
|---|---|
| 13-slide executive deck | [`presentation/FinTech_LLM_Inference_Lab4.pptx`](presentation/FinTech_LLM_Inference_Lab4.pptx) (rebuilt by [`presentation/build_presentation.py`](presentation/build_presentation.py)) |
| 2-page technical report | [`report/FinTech_Inference_Report.md`](report/FinTech_Inference_Report.md) |
| Executed notebooks | [`notebooks/`](notebooks/) |
| Lab & evaluation scripts | [`scripts/`](scripts/) |
| Setup, Modelfile, orchestrator | [`workflow/`](workflow/) |
| Raw measurements & charts | [`results/`](results/) |

---

## Goal & FinTech context

Banks and payment companies want LLMs for AML alert triage, compliance Q&A, financial ratios and document extraction. Sending customer PII, card data or suspicious-activity drafts to a third-party API raises data-sovereignty problems (GDPR, PCI-DSS) and leaves latency at the mercy of a shared queue. Local, quantized inference keeps data inside the perimeter. The open questions are **how small, how quantized and how domain-specific** a model can be before quality breaks. This project measures exactly that on a gaming laptop:

- **Hardware:** AMD Ryzen 9 7940HS (8C/16T, DDR5-4800) and AMD Radeon RX 7600S, 8 GiB GDDR6, 256 GB/s, ROCm `gfx1102`
- **Runtime:** Ollama 0.40.19, GGUF weights, 100% GPU placement verified through `/api/ps`

## What has been done

- [x] **Lab 1:** latency vs throughput and batching (PyTorch, 25.2M-param MLP)
- [x] **Lab 2:** quantization mechanics: FP32 → FP16 → INT8 → INT4 (global vs GGUF-style block-32), plus PyTorch dynamic INT8
- [x] **Lab 3:** temperature / top-k / top-p sampling and its effect on FinTech compliance outputs (5,000 draws per temperature)
- [x] **Lab 4:** KV-cache speedup (verified with `np.allclose`) and the multi-analyst VRAM budget under GQA
- [x] **Lab 5:** real Ollama benchmarks of 4 GGUF models on the RX 7600S (cold load, TTFT, prefill, decode, bandwidth efficiency, long-prompt scaling)
- [x] **Lab 6:** energy (J/token), cost per 1M tokens and monthly TCO: laptop vs gaming GPU vs H100 vs APIs
- [x] **Lab 7:** concurrency on Ollama at 1 / 4 / 8 simultaneous requests
- [x] **20-question FinTech evaluation** across 5 domains with transparent automatic graders and a hand audit of every failure
- [x] **Custom `fintech-analyst` model** ([`workflow/Modelfile.fintech`](workflow/Modelfile.fintech)) and a **CLI assistant** ([`scripts/fintech_assistant.py`](scripts/fintech_assistant.py)) with triage, QA and extract modes
- [x] **2 executed Jupyter notebooks**, **7 charts**, a **13-slide deck** and a **2-page report**

## Architecture & workflow

```mermaid
flowchart LR
    subgraph Setup["workflow/setup.ps1 · setup.sh"]
        A[pip install -r requirements.txt] --> B[ollama serve<br/>ROCm0 gfx1102]
        B --> C[ollama pull<br/>4 GGUF models]
        C --> D[ollama create fintech-analyst<br/>-f Modelfile.fintech]
    end
    subgraph Run["python workflow/run_all.py"]
        E[Labs 1-4<br/>CPU / NumPy / PyTorch]
        F[Lab 5 benchmark<br/>+ 20Q FinTech eval]
        G[Lab 6 cost & energy<br/>Lab 7 concurrency]
        H[fintech_assistant.py --demo]
    end
    D --> F
    D --> H
    E --> J[(results/*.json<br/>benchmark_summary.json)]
    F --> J
    G --> J
    H --> J
    F --> G
    J --> K[generate_charts.py<br/>7 PNG charts]
    J --> L[notebooks/ executed]
    J --> M[build_presentation.py<br/>13-slide PPTX]
    K --> M
    J --> N[report/ 2-page report]
```

## Installation & reproduction

**Prerequisites:** Python 3.11, [Ollama](https://ollama.com/download) (tested with 0.40.19; a ROCm- or CUDA-capable GPU for full GPU placement) and about 12 GB of free disk for the four models.

```powershell
# 1. Clone
git clone https://github.com/medYousseffathallah/AI_fundemantals_inference.git
cd AI_fundemantals_inference

# 2. One-shot setup: installs requirements, starts Ollama, pulls the 4 models and builds fintech-analyst
powershell -ExecutionPolicy Bypass -File workflow\setup.ps1      # Windows
bash workflow/setup.sh                                           # Linux / macOS / Git Bash
```

Or do the same steps by hand:

```bash
python -m pip install -r requirements.txt
ollama serve                                  # log should report ROCm0 / gfx1102 on the RX 7600S
ollama pull llama3.2:1b
ollama pull qwen2.5:3b-instruct-q4_K_M
ollama pull qwen2.5:3b-instruct-q8_0
ollama pull martain7r/finance-llama-8b:q4_k_m
ollama create fintech-analyst -f workflow/Modelfile.fintech
```

Run every lab, the evaluation, the assistant demo and the charts:

```bash
python workflow/run_all.py                    # everything; writes results/*.json + results/charts/*.png
python workflow/run_all.py --skip-ollama      # Labs 1-4 + charts only (no LLM server needed)
python workflow/run_all.py --only lab5 eval20q lab6
```

Use the assistant, re-execute the notebooks and rebuild the deck:

```bash
python scripts/fintech_assistant.py --mode triage --input "6 cash deposits of $9,800 in 3 days at different branches..."
python scripts/fintech_assistant.py --mode extract --input "My card ending 9031 was charged GBP 1,249.00 ..."
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_inference_foundations_labs1_to_4.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/02_fintech_llm_benchmark_and_eval_labs5_to_6.ipynb
python presentation/build_presentation.py     # reads every number from results/*.json
```

## Results

### Lab 5: Ollama on the RX 7600S (100% GPU)

| Model | Params | Quant | Weights | Cold load | TTFT | Prefill tok/s | Decode tok/s | BW efficiency |
|---|---|---|---|---|---|---|---|---|
| `llama3.2:1b` | 1.2B | Q8_0 | 1.32 GB | 3.9 s | 0.04 s | 5,815 | **133.7** | 69.0% |
| `qwen2.5:3b-instruct-q4_K_M` | 3.1B | Q4_K_M | 1.93 GB | 4.4 s | 0.17 s | 1,659 | **89.4** | 67.4% |
| `qwen2.5:3b-instruct-q8_0` | 3.1B | Q8_0 | 3.29 GB | 6.6 s | 0.11 s | 2,343 | **59.1** | 75.8% |
| `martain7r/finance-llama-8b:q4_k_m` | 8.0B | Q4_K_M | 4.92 GB | 8.4 s | 0.28 s | 1,883 | **43.9** | 84.4% |

Decode is memory-bandwidth-bound (`tok/s ≤ 256 GB/s ÷ weight size`). On a 1,713-word prospectus, TTFT grows from 0.17 s to 1.08 s on Qwen Q4 (2,372 tokens) and from 0.28 s to 2.51 s on Finance-8B (2,591 tokens).

![Lab 5 benchmarks](results/charts/05_ollama_fintech_benchmarks.png)

### 20-question FinTech evaluation (T = 0.0, greedy)

| Model | Score | Arithmetic | AML triage | Compliance | Sentiment | JSON |
|---|---|---|---|---|---|---|
| `qwen2.5:3b-instruct-q4_K_M` | **17/20 (85%)** | 3/4 | 3/4 | 4/4 | 3/4 | 4/4 |
| `qwen2.5:3b-instruct-q8_0` | 16/20 (80%) | 2/4 | 3/4 | 4/4 | 3/4 | 4/4 |
| `martain7r/finance-llama-8b:q4_k_m` | 13/20 (65%) | 2/4 | 2/4 | 4/4 | 2/4 | 3/4 |
| `fintech-analyst` | 13/20 (65%) | 2/4 | 1/4 | 3/4 | 3/4 | 4/4 |
| `llama3.2:1b` | 12/20 (60%) | 2/4 | 3/4 | 1/4 | 3/4 | 3/4 |

- **Every model** failed the 3-year CAGR question (expected 13.19%). Route financial maths to a deterministic calculator tool.
- **Every model** missed the seasonal-cash triage case (expected `MEDIUM_RISK`), and 4 of 5 over-escalated it to `HIGH_RISK`. Keep analysts in the loop.
- Finance-Llama-8B skipped the required `ANSWER:` / `LABEL:` line on 7 of 12 format-graded questions, versus 0 for Qwen Q4.
- `Q8_0` costs +70% weights and −34% decode speed versus `Q4_K_M` for one *fewer* correct answer.

![20Q accuracy vs speed](results/charts/06_fintech_20q_accuracy_vs_speed.png)

### Lab 6: cost & energy

| Scenario | Kind | J / token | $ / 1M tokens | 10M tok/month TCO |
|---|---|---|---|---|
| Laptop RX 7600S, `llama3.2:1b` → Finance-8B | measured speed | 0.49–1.48 | $0.17–$0.51 | $44.85–$45.68 |
| Laptop RX 7600S, `qwen2.5:3b-instruct-q4_K_M` | measured speed | 0.73 | **$0.25** | $45.05 |
| Gaming GPU 8B Q4 (350 W, owned) | estimated | 2.02 | $0.34 | $79.46 |
| Cloud H100 8B FP16, 1 user ($2.50/h) | estimated | 3.98 | $3.94 | $39.45 |
| Cloud H100 8B, 64 users, continuous batching | reference | 0.23 | $0.23 | $2.31 |
| Cloud API, budget → frontier | list price | n/a | $3 → $15 | $30 → $150 |

**Lab 7:** with Ollama serving `qwen2.5:3b-instruct-q4_K_M`, aggregate throughput stays flat at 84–86 tok/s from 1 to 8 concurrent requests, while mean TTFT rises from 0.07 s to 4.76 s. Above roughly 10 concurrent users, use vLLM continuous batching with PagedAttention.

![Cost, energy & ROI](results/charts/07_cost_energy_fintech_roi.png)

### Recommended production architecture

| Tier | Model / stack | Why |
|---|---|---|
| Edge / mobile | `llama3.2:1b` Q8_0 | 1.32 GB, 133.7 tok/s, 0.49 J/token. Routing and pre-filtering only (60% on 20Q) |
| **On-premise compliance** | **`qwen2.5:3b-instruct-q4_K_M` @ T = 0.0–0.1** + calculator tool-calling + RAG | 85% on 20Q, 89.4 tok/s, 44 concurrent 4K-context sessions fit in 8 GB of KV budget |
| High concurrency (> 10 users) | vLLM + PagedAttention + continuous batching | Ollama throughput does not scale with users |

## Methodology & honest disclosures

- **Measured:** every Lab 1–5 and Lab 7 number, the 20Q scores and the assistant telemetry come from runs on the hardware above (`results/*.json`).
- **Assumed:** power draw of **65 W GPU / 45 W CPU** (not metered at the wall), $0.30/kWh electricity, a $1,600 laptop and a $2,800 gaming PC amortised over 3 years, and H100 rental at $2.50/h. Every J/token and $/token figure inherits these assumptions.
- **Estimated:** gaming-GPU (1,008 GB/s) and single-user H100 (3,350 GB/s) speeds apply our measured 84% bandwidth efficiency to published bandwidth. They were not run.
- **Reference:** the 64-user H100 row uses a reference vLLM aggregate of 3,000 tok/s, not our measurement. API rows are list prices per 1M output tokens.
- **$ / 1M tokens** assumes full utilisation. At 10M tokens/month the fixed laptop amortisation (~$44/month) dominates, so a $3/1M budget API is cheaper in cash terms below roughly 15M tokens/month (derived from the Lab 6 assumptions).
- **Small sample:** 20 questions (one question = 5 pp). Lab 5 is the median of 2 runs per model. Compliance answers are graded with a keyword rubric, not by experts.
- Lab 4's VRAM capacity figures assume an FP16 KV cache and count only weights + KV, not runtime overhead.

## Repository layout

```
results/         raw JSON per lab, benchmark_summary.json, assistant samples, charts/ (7 PNG)
scripts/         lab1-lab7, fintech_eval_20q.py, fintech_assistant.py, generate_charts.py, build_notebooks.py
workflow/        setup.ps1, setup.sh, run_all.py, Modelfile.fintech
notebooks/       01_inference_foundations_labs1_to_4.ipynb, 02_fintech_llm_benchmark_and_eval_labs5_to_6.ipynb
presentation/    FinTech_LLM_Inference_Lab4.pptx, build_presentation.py
report/          FinTech_Inference_Report.md
```
