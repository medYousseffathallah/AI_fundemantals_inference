"""Lab 1 - Training vs inference step cost, and latency vs throughput batching.

A 25M-parameter MLP (1024 -> 4096 -> 4096 -> 1024) is timed on CPU with
``torch.set_num_threads(2)`` for:
  * one training step (forward + MSE loss + backward + SGD step)
  * one inference step under ``@torch.inference_mode()``
across batch sizes (1, 4, 16, 64, 256).

FinTech reading: batch=1 is a real-time card-fraud authorisation (latency SLA
~100 ms end-to-end); batch=256 is overnight AML batch screening (throughput).
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch
import torch.nn as nn

from common import RESULTS, now_iso, save_json, update_summary

BATCH_SIZES = (1, 4, 16, 64, 256)
NUM_THREADS = 2


def build_model() -> nn.Module:
    """Return the 25M-parameter MLP used throughout the lab."""
    return nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(),
                         nn.Linear(4096, 4096), nn.ReLU(),
                         nn.Linear(4096, 1024))


def time_fn(fn, warmup: int, iters: int) -> list[float]:
    """Run ``fn`` warmup+iters times and return per-iteration ms timings."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    return out


def run(iters: int = 10, warmup: int = 3) -> dict:
    """Benchmark train vs inference steps and return a results dict."""
    torch.set_num_threads(NUM_THREADS)
    torch.manual_seed(0)
    model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    @torch.inference_mode()
    def infer(x):
        return model(x)

    rows = []
    for bs in BATCH_SIZES:
        x, y = torch.randn(bs, 1024), torch.randn(bs, 1024)

        def train_step(x=x, y=y):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

        model.train()
        tr = time_fn(train_step, warmup, iters)
        model.eval()
        inf = time_fn(lambda x=x: infer(x), warmup, iters)
        tr_ms, inf_ms = statistics.median(tr), statistics.median(inf)
        rows.append({
            "batch_size": bs,
            "train_ms": round(tr_ms, 3),
            "infer_ms": round(inf_ms, 3),
            "train_over_infer": round(tr_ms / inf_ms, 2),
            "infer_latency_per_input_ms": round(inf_ms / bs, 4),
            "infer_throughput_inputs_s": round(bs / (inf_ms / 1000), 1),
            "train_throughput_inputs_s": round(bs / (tr_ms / 1000), 1),
        })
        print(f"bs={bs:>4}  train={tr_ms:8.2f} ms  infer={inf_ms:8.2f} ms  "
              f"ratio={tr_ms / inf_ms:4.2f}x  throughput={bs / (inf_ms / 1000):9.1f} inputs/s")

    b1, b256 = rows[0], rows[-1]
    result = {
        "run_at": now_iso(),
        "torch_threads": torch.get_num_threads(),
        "parameters": n_params,
        "parameters_millions": round(n_params / 1e6, 2),
        "iters": iters, "warmup": warmup, "stat": "median",
        "rows": rows,
        "fintech_sla": {
            "realtime_fraud_bs1_latency_ms": b1["infer_ms"],
            "realtime_fraud_bs1_throughput": b1["infer_throughput_inputs_s"],
            "overnight_aml_bs256_batch_latency_ms": b256["infer_ms"],
            "overnight_aml_bs256_throughput": b256["infer_throughput_inputs_s"],
            "throughput_gain_bs256_vs_bs1": round(b256["infer_throughput_inputs_s"] / b1["infer_throughput_inputs_s"], 1),
            "latency_cost_bs256_vs_bs1": round(b256["infer_ms"] / b1["infer_ms"], 1),
            "takeaway": ("batch=1 minimises per-request latency for card authorisation SLAs; "
                         "batch=256 maximises inputs/s for overnight AML screening at the "
                         "cost of a much longer wait per batch."),
        },
    }
    return result


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    result = run(iters=args.iters)
    save_json(RESULTS / "lab1_latency_batching.json", result)
    update_summary("lab1_latency_batching", result)
    s = result["fintech_sla"]
    print(f"\nParams: {result['parameters_millions']}M | threads={result['torch_threads']}")
    print(f"Throughput gain bs256 vs bs1: {s['throughput_gain_bs256_vs_bs1']}x, "
          f"latency cost: {s['latency_cost_bs256_vs_bs1']}x")
    return result


if __name__ == "__main__":
    main()
