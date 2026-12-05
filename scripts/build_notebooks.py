"""Build the two lab notebooks in ``notebooks/`` with nbformat.

Execute them afterwards with:
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/<nb>.ipynb
"""
from __future__ import annotations

import nbformat as nbf

from common import ROOT

NB_DIR = ROOT / "notebooks"

SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "scripts").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "scripts"))
import pandas as pd
from IPython.display import Image, display, Markdown
from common import RESULTS, SUMMARY_PATH, load_json, save_json, update_summary
import generate_charts as gc
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
def show_chart(fn, *args):
    display(Image(filename=fn(*args), width=1000))
hw = load_json(RESULTS / "hardware_info.json")
print(f"{hw['cpu']} | {hw['ram_gb']} GiB {hw['ram_type']} | GPU: {hw['discrete_gpu']['name']} "
      f"({hw['discrete_gpu']['vram_gib']} GiB) | torch {hw['torch']} | Ollama {hw.get('ollama_version')}")"""


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def notebook1() -> nbf.NotebookNode:
    cells = [
        md("""
# Session 4 - Inference Foundations (Labs 1-4)

**AI Fundamentals - Inference**, applied to FinTech workloads (card-fraud scoring, AML screening,
compliance assistants). Every number below is produced by running the code in this notebook on this
machine (AMD Ryzen 9 7940HS, 16 GB DDR5-4800, Radeon RX 7600S 8 GiB). The scripts it calls live in `scripts/`.

| Lab | Question | FinTech angle |
|---|---|---|
| 1 | Why is inference cheaper than training, and how does batching trade latency for throughput? | real-time fraud SLA vs overnight AML batch |
| 2 | How much accuracy do we lose when we shrink weights to INT8 / INT4? | fitting an 8B model on an 8 GiB laptop GPU |
| 3 | What do temperature, top-k and top-p do to the next-token distribution? | deterministic triage / JSON vs hallucinated thresholds |
| 4 | Why does every LLM server keep a KV cache, and what does it cost in memory? | concurrent analysts and long regulatory documents |
"""),
        code(SETUP),
        md("""
## Lab 1 - Training step vs inference step, and latency vs throughput

A **training step** runs forward, loss, backward (roughly 2x the forward FLOPs) and the optimizer update, and has
to keep activations for backprop. An **inference step** runs only the forward pass under `torch.inference_mode()`,
with no autograd bookkeeping.

**Batching** packs many inputs into one matrix multiply. That raises hardware utilisation (inputs/s), but every
request in the batch waits for the whole batch. We use a 25M-parameter MLP `1024 -> 4096 -> 4096 -> 1024` on CPU,
pinned to `torch.set_num_threads(2)` so the result can be reproduced on any laptop.
"""),
        code("""
import lab1_latency_batching as lab1
r1 = lab1.run(iters=10)
save_json(RESULTS / "lab1_latency_batching.json", r1); update_summary("lab1_latency_batching", r1)
print("threads:", r1["torch_threads"], "| params:", r1["parameters"])
pd.DataFrame(r1["rows"]).set_index("batch_size")
"""),
        code("""
s = r1["fintech_sla"]
print(f"Real-time card fraud (batch=1): {s['realtime_fraud_bs1_latency_ms']} ms per request, "
      f"{s['realtime_fraud_bs1_throughput']:.0f} inputs/s")
print(f"Overnight AML screening (batch=256): {s['overnight_aml_bs256_batch_latency_ms']} ms per batch, "
      f"{s['overnight_aml_bs256_throughput']:.0f} inputs/s")
print(f"=> {s['throughput_gain_bs256_vs_bs1']}x more throughput for {s['latency_cost_bs256_vs_bs1']}x the latency")
show_chart(gc.chart1, load_json(SUMMARY_PATH))
"""),
        md("""
**FinTech reading.** Card authorisation has an end-to-end budget of about 100 ms, so the fraud model runs at
batch 1 (or a few-ms micro-batching window). Overnight AML or sanctions re-screening of millions of
transactions cares only about total throughput, so large batches win. The same split applies to LLMs:
interactive chat is latency-bound, and bulk document processing is throughput-bound.
"""),
        md("""
## Lab 2 - Quantization: size vs error

Quantization stores each weight as a small integer `q` plus a floating-point **scale**: `w ~= q x scale`.

* **Per-tensor INT4** uses one scale for 16.7M weights. A single outlier stretches the scale, so most weights
  land in only a handful of the 16 levels.
* **Block-wise INT4** (block 32, the idea behind GGUF `Q4_0` / `Q4_K_M`) gives every 32 weights their own scale.
  That costs 0.5 extra bits per weight and cuts the error dramatically.

Part B applies PyTorch dynamic INT8 quantization to the Lab 1 MLP.
"""),
        code("""
import lab2_quantization as lab2
r2 = lab2.main()
pd.DataFrame(r2["part_a_numpy"]).set_index("format")
"""),
        code("""
pd.Series(r2["part_b_torch_dynamic_int8"]).to_frame("dynamic INT8 vs FP32")
"""),
        code("show_chart(gc.chart2, load_json(SUMMARY_PATH))"),
        md("""
**Why this matters on an 8 GiB GPU.** Finance-Llama-8B has 8.03B parameters. In FP16 it needs about 16 GB, which
does not fit. In `Q4_K_M` (about 4.9 bits/weight) it needs 4.9 GB, which fits with room left for the KV cache.
Lab 5 measures what this does to speed, and the 20-question eval checks what it does to answers.
Note: on this Zen 4 CPU the INT8 kernels (fbgemm, AVX-512 VNNI) are much faster than the FP32 path, so the
measured speedup exceeds the 4x memory reduction.
"""),
        md("""
## Lab 3 - Decoding: temperature, top-k, top-p

`p_i = softmax(z_i / T)`. Lower `T` sharpens the distribution (T -> 0 gives greedy decoding) and higher `T`
flattens it. **Top-k** keeps only the k most likely tokens. **Top-p** keeps the smallest set of tokens whose
cumulative probability reaches p.
"""),
        code("""
import lab3_sampling as lab3
r3 = lab3.main()
"""),
        code("""
a = r3["part_a_session4"]
pd.DataFrame(a["probabilities"], index=a["vocab"]).T.round(3).assign(entropy_bits=pd.Series(a["entropy_bits"]))
"""),
        code("""
pd.DataFrame(r3["part_b_fintech"]["rows"]).set_index("temperature")
"""),
        code("show_chart(gc.chart3, load_json(SUMMARY_PATH))"),
        md("""
**FinTech reading.** A model that "knows" the CTR threshold is $10,000 still emits a wrong threshold a sizeable
share of the time at T = 1.5. For AML triage labels, regulatory thresholds and JSON extraction, use T = 0.0-0.2
(this is why `Modelfile.fintech` sets `temperature 0.1` and the eval uses 0.0). Save higher temperatures for
drafting customer-facing prose.
"""),
        md("""
## Lab 4 - KV cache: speed and memory

During autoregressive decoding, token *t* attends to the keys and values of tokens 1..t-1. Those never change,
so the server caches them (the **KV cache**). Without it, every step recomputes K/V for the whole sequence, which
makes generating n tokens cost O(n^2). Both paths below produce identical outputs (`np.allclose`).

The cost of the cache is memory: `bytes/token = 2 (K,V) x layers x kv_heads x head_dim x 2 bytes (FP16)`.
Grouped-query attention (GQA, few KV heads) is what keeps this manageable.
"""),
        code("""
import lab4_kv_cache as lab4
r4 = lab4.main()
pd.DataFrame(r4["part_a_speed"]).set_index("new_tokens")
"""),
        code("""
rows = [{"model": k, "layers": v["layers"], "kv_heads": v["kv_heads"], "head_dim": v["head_dim"],
         "KiB/token": v["kv_kib_per_token"], "weights GB": v["weights_gb"], "weights source": v["weights_source"],
         "free VRAM GiB": v["free_vram_gib_after_weights"], **{f"max users @{int(c)//1024}K": n
         for c, n in v["max_users_on_8gib"].items()}} for k, v in r4["part_b_memory"].items()]
pd.DataFrame(rows).set_index("model")
"""),
        code("""
g = pd.DataFrame(r4["part_b_memory"]["Llama-3.1-8B / Finance-Llama-8B"]["grid"])
g.pivot(index="context", columns="users", values="kv_gib").rename_axis("Finance-Llama-8B KV GiB (rows: context, cols: users)")
"""),
        code("show_chart(gc.chart4, load_json(SUMMARY_PATH))"),
        md("""
**FinTech reading.** One analyst feeding a 128K-token prospectus to Finance-Llama-8B needs 16 GiB of KV cache on
its own, which is more than the whole GPU. On the 8 GiB RX 7600S the 8B model serves only a handful of analysts at
4K context. That is why `Modelfile.fintech` pins `num_ctx 4096`, and why production servers use paged KV
caches, KV quantization (FP8/INT8) and GQA models.
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def notebook2() -> nbf.NotebookNode:
    cells = [
        md("""
# Session 4 - FinTech Local LLM Benchmark & Evaluation (Labs 5-7)

This notebook runs real local LLM inference with **Ollama** on the Radeon RX 7600S (8 GiB GDDR6, ROCm `gfx1102`):

1. the model zoo, with metadata read live from `/api/tags`, and the custom `fintech-analyst` model built from `workflow/Modelfile.fintech`
2. **Lab 5**: latency / throughput benchmark (TTFT, prefill tok/s, decode tok/s, bandwidth roofline)
3. the **FinTech 20-question evaluation** (arithmetic, AML triage, compliance, sentiment, JSON extraction)
4. the **FinTech assistant** (`scripts/fintech_assistant.py`) in triage / qa / extract modes
5. **Lab 6**: cost and energy per token, plus the TCO of a 10M tokens/month assistant
6. **Lab 7 (bonus)**: concurrency, Ollama queueing vs vLLM continuous batching

The full benchmark and eval take about 15 minutes, so they run from the scripts (`python workflow/run_all.py`) and
this notebook loads their saved JSON. Cells marked **LIVE** call Ollama during notebook execution.
Set `RUN_FULL = True` to re-run everything from here.
"""),
        code(SETUP + """
import subprocess
from common import (BENCHMARK_MODELS, FINTECH_MODEL, list_tags, model_metadata, ollama_alive, generate,
                    unload_all, unload_model, loaded_status)
RUN_FULL = False
print("Ollama reachable:", ollama_alive())"""),
        md("## 1. Model zoo (LIVE from `/api/tags`)"),
        code("""
tags = list_tags()
pd.DataFrame([model_metadata(m, tags) for m in BENCHMARK_MODELS + [FINTECH_MODEL]]).set_index("name")[
    ["parameter_size", "quantization_level", "size_gb", "context_length", "family", "digest"]]
"""),
        md("""
Note that `llama3.2:1b` is shipped as **Q8_0** by default, not 4-bit. The two Qwen2.5-3B tags let us isolate the
effect of quantization (Q4_K_M vs Q8_0) on the same weights.

### The custom `fintech-analyst` model
"""),
        code('print((ROOT / "workflow" / "Modelfile.fintech").read_text())'),
        md("""
The base `martain7r/finance-llama-8b:q4_k_m` image ships with its own "FinanceBot" SYSTEM prompt (about 290
tokens), which inflates its prompt token count in Lab 5. `fintech-analyst` replaces it with the risk and
compliance prompt above.

## 2. Lab 5: local inference benchmark

Protocol per model: unload everything (`keep_alive: 0`), then a cold warm-up (records the load time), then read
`/api/ps` (GPU/CPU placement), then 2 measured runs of a ~180-token AML alert prompt (`num_predict 160`,
`temperature 0.1`, unique request id so prefix caching cannot skip prefill), then a 1,700-word prospectus prompt
for two models, then unload.

* **TTFT** = prompt evaluation (prefill) time. It is compute-bound and grows with prompt length.
* **Decode tok/s** is memory-bandwidth-bound: each token streams all the weights, so `tok/s <= bandwidth / weights size`.
"""),
        code("""
if RUN_FULL:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "lab5_ollama_benchmark.py")], check=True)
lab5 = load_json(RESULTS / "lab5_ollama_benchmark.json")
t5 = pd.DataFrame(lab5["table"]).set_index("model")
t5[["parameter_size", "quantization_level", "size_gb", "processor", "cold_load_s", "ttft_s", "prompt_tok_s",
    "gen_tok_s", "tpot_ms", "theoretical_max_tok_s", "bandwidth_efficiency_pct", "long_prompt_tokens",
    "long_prompt_ttft_s"]]
"""),
        code("""
for name, rec in lab5["models"].items():
    p, a = rec["placement"], rec["architecture"]
    print(f"{name:<36} {p['processor']:<9} VRAM {p['size_vram_gb']:.2f}/{p['size_gb']:.2f} GB | "
          f"{a['layers']} layers, {a['kv_heads']} KV heads x {a['head_dim']} -> "
          f"{a['kv_cache_fp16_bytes_per_token'] // 1024} KiB/token (read from GGUF via /api/show)")
"""),
        md("### LIVE check: one fresh run of the standard prompt on `llama3.2:1b`"),
        code("""
from fintech_prompts import STANDARD_PROMPT
unload_all()
live = generate("llama3.2:1b", STANDARD_PROMPT, {"num_predict": 160, "temperature": 0.1, "seed": 42, "num_ctx": 8192})
print(live["response"][:600], "...\\n")
print({k: live["metrics"][k] for k in ("load_duration_s", "ttft_s", "prompt_tok_s", "gen_tok_s", "tpot_ms")})
print("placement:", loaded_status("llama3.2:1b")["processor"])
unload_model("llama3.2:1b")
"""),
        code("show_chart(gc.chart5, load_json(SUMMARY_PATH))"),
        md("""
**Reading the results.** Decode speed falls almost in proportion to the bytes per token: the 1.3 GB model is
fastest and the 4.9 GB 8B model slowest, and all four reach a large fraction of the 256 GB/s roofline because they
sit 100% in VRAM. The two Qwen2.5-3B tags show the quantization trade-off directly: Q4_K_M is smaller and faster
than Q8_0. TTFT grows with prompt length (prefill), which is why long-document RAG feels slow to start even on a
fast-decoding GPU.

## 3. FinTech 20-question evaluation

20 deterministic questions (`temperature 0.0`, `num_predict 220`, `seed 42`), 4 per domain, all graded
automatically and transparently:

| domain | grader |
|---|---|
| Financial arithmetic (ROE, D/E, NIM, CAGR) | `ANSWER: <number>` parsed, absolute tolerance |
| AML / fraud triage | exact `LABEL: HIGH_RISK / MEDIUM_RISK / LOW_RISK` |
| Compliance (KYC/CDD, PCI-DSS, GDPR vs AML retention, Basel III) | keyword rubric, needs >= 2/3 concept groups |
| Earnings sentiment | exact `SENTIMENT: POSITIVE / NEGATIVE / NEUTRAL` |
| JSON extraction | strict `json.loads` + required keys + exact amounts / currency |
"""),
        code("""
if RUN_FULL:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fintech_eval_20q.py"), "--include-fintech-analyst"], check=True)
ev = load_json(RESULTS / "fintech_eval_20q_details.json")
pd.DataFrame([{"id": q["id"], "domain": q["domain"], "topic": q["topic"],
               "expected": q.get("expected", q.get("checks", q.get("rubric")))} for q in ev["questions"]]).set_index("id")
"""),
        code("""
rows = []
for name, r in ev["models"].items():
    s = r["summary"]
    rows.append({"model": name, "correct": f"{s['correct']}/20", "accuracy_%": s["accuracy_pct"],
                 "mean_score": s["mean_score"], "median_decode_tok_s": s["median_gen_tok_s"],
                 "eval_time_s": s["total_eval_time_s"],
                 **{ev["domains"][d]: f"{v['correct']}/{v['total']}" for d, v in s["by_domain"].items()}})
pd.DataFrame(rows).set_index("model")
"""),
        code("""
grid = pd.DataFrame({n: {it["id"]: ("PASS" if it["grading"]["correct"] else "fail") for it in r["items"]}
                     for n, r in ev["models"].items()})
grid
"""),
        md("### Failure analysis: what the wrong answers actually look like"),
        code("""
for name, r in ev["models"].items():
    for it in r["items"]:
        if not it["grading"]["correct"] and it["id"] in ("A3", "A4", "C4", "J3", "T2"):
            g = {k: v for k, v in it["grading"].items() if k in ("parsed", "expected", "checks", "rubric_hits")}
            if isinstance(g.get("parsed"), dict): g.pop("parsed")
            tail = it["response"].strip().replace("\\n", " ")[-220:]
            print(f"[{name} | {it['id']} {it['topic']}] {g}\\n   ...{tail}\\n")
"""),
        code("show_chart(gc.chart6, load_json(SUMMARY_PATH), ev)"),
        md("""
**Takeaways.**
* Quantization: the Q4_K_M and Q8_0 Qwen2.5-3B tags score within one question of each other. 4-bit block
  quantization costs very little accuracy here and buys about 1.5x decode speed.
* Bigger or "finance-tuned" is not automatically better. The 8B Finance-Llama fine-tune is slower and, on this
  strict-format test, less accurate than the general Qwen2.5-3B instruct models (format following and arithmetic
  dominate the score).
* Multi-step arithmetic such as the CAGR cube root is the weakest domain for every model. Production systems should
  hand calculations to a tool (Python) and let the LLM only orchestrate.
* The `fintech-analyst` system prompt changes behaviour (better JSON, weaker label formatting), so prompt or
  Modelfile changes must be re-evaluated, never assumed to help.

## 4. FinTech assistant (`scripts/fintech_assistant.py`)

`python scripts/fintech_assistant.py --mode triage|qa|extract --input "..."` prints the answer plus live
telemetry. Triage and extract use Ollama's JSON mode (`format: "json"`), which guarantees parseable output.
"""),
        code("""
samples = load_json(RESULTS / "assistant_samples.json")
for s in samples["samples"]:
    t = s["telemetry"]
    print(f"=== {s['mode'].upper()} | TTFT {t['ttft_s']}s | decode {t['gen_tok_s']} tok/s | "
          f"~{t['energy_j_est']} J | {t['processor']}")
    print(json.dumps(s["parsed_json"], indent=2) if s["parsed_json"] else s["response"][:700])
    print()
"""),
        md("### LIVE: triage one new alert with `fintech-analyst`"),
        code("""
from fintech_assistant import ask, show
res = ask("triage", "Business account of a used-car dealer receives 12 cash deposits of USD 9,000-9,900 in two "
          "weeks, followed by a USD 105,000 wire to a newly added beneficiary in another country. "
          "No matching vehicle-sale invoices.")
show(res)
unload_model(FINTECH_MODEL)
"""),
        md("""
The QA sample above shows why a human stays in the loop: the model starts with a plausible SCA statement, then
degenerates into a long list of invented "exemptions" until it hits `num_predict`. That is exactly the
hallucination risk Lab 3 warns about. JSON-mode triage and extraction are far more reliable.

## 5. Lab 6: cost and energy per token

`J/token = W / (tok/s)` and `kWh/1M tokens = J/token x 1e6 / 3.6e6`. Laptop rows use the decode speeds measured in
Lab 5. The gaming-GPU and H100 single-user rows are estimates (published bandwidth x the bandwidth efficiency we
measured). The H100 64-user batching and API prices are reference values.
"""),
        code("""
import lab6_cost_energy as lab6
r6 = lab6.main()
pd.DataFrame(r6["rows"]).set_index("scenario")[["kind", "tok_s", "power_w", "j_per_token", "kwh_per_1m",
    "electricity_usd_per_1m", "hardware_usd_per_1m", "total_usd_per_1m", "compute_hours_per_month", "monthly_tco_usd"]]
"""),
        code("show_chart(gc.chart7, load_json(SUMMARY_PATH))"),
        md("""
**Reading the TCO.** At 10M tokens/month, every local model fits in under 70 GPU-hours of a laptop that already
exists, so the marginal cost is only electricity (cents per 1M tokens), and data never leaves the bank: a key
GDPR / banking-secrecy argument. A single-user H100 is expensive per token because it sits mostly idle on memory
bandwidth. Continuous batching across many users is what makes cloud GPUs cheap. Frontier APIs cost the most per
token but need zero ops.

## 6. Lab 7 (bonus): concurrency, queueing vs continuous batching

`scripts/lab7_bonus_vllm_throughput.py` fires 1 / 4 / 8 simultaneous streaming requests. On this Ollama
configuration requests are served one at a time, so aggregate throughput stays flat while TTFT grows linearly
with queue depth. vLLM (`--backend vllm`, e.g. `vllm serve Qwen/Qwen2.5-1.5B-Instruct` on an NVIDIA/Colab GPU)
batches decode steps across requests, so aggregate tok/s rises with concurrency.
"""),
        code("""
if RUN_FULL:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "lab7_bonus_vllm_throughput.py"), "--backend", "ollama",
                    "--concurrency", "1", "4", "8"], check=True)
l7 = load_json(RESULTS / "lab7_concurrency_ollama.json")
print("model:", l7["model"], "| placement:", (l7["placement"] or {}).get("processor"))
pd.DataFrame([{k: v for k, v in lv.items() if k != "requests"} for lv in l7["levels"]]).set_index("concurrency")
"""),
        code("""
import matplotlib.pyplot as plt
lv = l7["levels"]; c = [x["concurrency"] for x in lv]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(c, [x["aggregate_tok_s"] for x in lv], "-o", color=gc.TEAL, label="aggregate tok/s")
ax[0].plot(c, [x["per_request_tok_s_mean"] for x in lv], "-s", color=gc.AMBER, label="per-request tok/s")
ax[0].set_xlabel("concurrent requests"); ax[0].set_ylabel("tokens/s"); ax[0].legend(); ax[0].set_ylim(0)
ax[0].set_title("Throughput (Ollama, measured)", loc="left")
ax[1].plot(c, [x["ttft_mean_s"] for x in lv], "-o", color=gc.CORAL, label="mean TTFT")
ax[1].plot(c, [x["ttft_max_s"] for x in lv], "--o", color=gc.NAVY, label="max TTFT")
ax[1].set_xlabel("concurrent requests"); ax[1].set_ylabel("seconds"); ax[1].legend(); ax[1].set_ylim(0)
ax[1].set_title("Queueing shows up as TTFT", loc="left")
fig.tight_layout(); import io; buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=110); plt.close(fig); display(Image(data=buf.getvalue()))
"""),
        md("## Consolidated summary (`results/benchmark_summary.json`)"),
        code("""
summary = load_json(SUMMARY_PATH)
print("sections:", [k for k in summary if k not in ("last_updated",)])
best = max(ev["models"].items(), key=lambda kv: (kv[1]["summary"]["accuracy_pct"], kv[1]["summary"]["median_gen_tok_s"]))
fast = max(lab5["table"], key=lambda r: r["gen_tok_s"])
print(f"Most accurate on 20Q: {best[0]} ({best[1]['summary']['correct']}/20, {best[1]['summary']['median_gen_tok_s']} tok/s)")
print(f"Fastest decode: {fast['model']} ({fast['gen_tok_s']} tok/s, {fast['bandwidth_efficiency_pct']}% of roofline)")
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    p1 = NB_DIR / "01_inference_foundations_labs1_to_4.ipynb"
    p2 = NB_DIR / "02_fintech_llm_benchmark_and_eval_labs5_to_6.ipynb"
    nbf.write(notebook1(), p1)
    nbf.write(notebook2(), p2)
    print(f"wrote {p1}\nwrote {p2}")


if __name__ == "__main__":
    main()
