"""Lab 2 - Quantization: size vs error (NumPy) and dynamic INT8 (PyTorch).

Part A quantizes a 4096x4096 N(0, 1) weight matrix to FP32, FP16, INT8
(symmetric, per-tensor), INT4 (one global scale) and INT4 with block size 32
(one FP16 scale per 32 weights, the idea behind GGUF Q4_0/Q4_K_M).

Part B applies ``torch.ao.quantization.quantize_dynamic`` (qint8 Linear) to the
Lab 1 MLP and measures serialized size, CPU latency and output drift.
"""
from __future__ import annotations

import io
import statistics
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from common import RESULTS, now_iso, save_json, update_summary
from lab1_latency_batching import build_model

N = 4096
BLOCK = 32


def _errors(w: np.ndarray, wq: np.ndarray) -> dict:
    diff = (w - wq).astype(np.float64)
    rel_l2 = np.linalg.norm(diff) / np.linalg.norm(w.astype(np.float64)) * 100
    mae_pct = np.mean(np.abs(diff)) / np.mean(np.abs(w)) * 100
    return {"rel_l2_error_pct": round(float(rel_l2), 4), "mae_pct": round(float(mae_pct), 4)}


def quant_symmetric(w: np.ndarray, bits: int) -> np.ndarray:
    """Per-tensor symmetric quantize+dequantize with a single scale."""
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(w).max() / qmax
    return (np.clip(np.round(w / scale), -qmax - 1, qmax) * scale).astype(np.float32)


def quant_block(w: np.ndarray, bits: int, block: int) -> np.ndarray:
    """Block-wise symmetric quantization: one scale per ``block`` weights."""
    qmax = 2 ** (bits - 1) - 1
    blocks = w.reshape(-1, block)
    scale = np.abs(blocks).max(axis=1, keepdims=True) / qmax
    scale[scale == 0] = 1.0
    q = np.clip(np.round(blocks / scale), -qmax - 1, qmax)
    return (q * scale).astype(np.float32).reshape(w.shape)


def part_a(seed: int = 0) -> list[dict]:
    """Size and reconstruction error for each numeric format."""
    w = np.random.default_rng(seed).standard_normal((N, N)).astype(np.float32)
    n = w.size
    rows = [
        {"format": "FP32", "bits_per_weight": 32.0, "size_mb": n * 4 / 2**20, **_errors(w, w)},
        {"format": "FP16", "bits_per_weight": 16.0, "size_mb": n * 2 / 2**20,
         **_errors(w, w.astype(np.float16).astype(np.float32))},
        {"format": "INT8 (symmetric)", "bits_per_weight": 8.0, "size_mb": (n + 4) / 2**20,
         **_errors(w, quant_symmetric(w, 8))},
        {"format": "INT4 (1 global scale)", "bits_per_weight": 4.0, "size_mb": (n / 2 + 4) / 2**20,
         **_errors(w, quant_symmetric(w, 4))},
        {"format": f"INT4 (block {BLOCK}, GGUF-style)", "bits_per_weight": 4 + 16 / BLOCK,
         "size_mb": (n / 2 + n / BLOCK * 2) / 2**20, **_errors(w, quant_block(w, 4, BLOCK))},
    ]
    for r in rows:
        r["size_mb"] = round(r["size_mb"], 2)
        r["compression_vs_fp32"] = round(rows[0]["size_mb"] / r["size_mb"], 2)
    return rows


def _serialized_mb(model: nn.Module) -> float:
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getbuffer().nbytes / 2**20


@torch.inference_mode()
def _latency_ms(model: nn.Module, x: torch.Tensor, iters: int = 30, warmup: int = 5) -> float:
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def part_b(batch: int = 16, threads: int = 2) -> dict:
    """Dynamic INT8 quantization of the Lab 1 MLP on CPU."""
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    fp32 = build_model().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # torch.ao.quantization deprecation notice
        int8 = torch.ao.quantization.quantize_dynamic(fp32, {nn.Linear}, dtype=torch.qint8)
    x = torch.randn(batch, 1024)
    with torch.inference_mode():
        y32, y8 = fp32(x), int8(x)
    rel = ((y32 - y8).abs().mean() / y32.abs().mean() * 100).item()
    l32, l8 = _latency_ms(fp32, x), _latency_ms(int8, x)
    s32, s8 = _serialized_mb(fp32), _serialized_mb(int8)
    return {
        "batch_size": batch, "torch_threads": threads,
        "fp32_size_mb": round(s32, 2), "int8_size_mb": round(s8, 2),
        "size_reduction": round(s32 / s8, 2),
        "fp32_latency_ms": round(l32, 3), "int8_latency_ms": round(l8, 3),
        "speedup": round(l32 / l8, 2),
        "mean_relative_output_diff_pct": round(rel, 4),
    }


def main() -> dict:
    a = part_a()
    print(f"{'format':<28}{'bits':>6}{'MB':>9}{'x':>7}{'relL2%':>10}{'MAE%':>9}")
    for r in a:
        print(f"{r['format']:<28}{r['bits_per_weight']:>6.1f}{r['size_mb']:>9.2f}"
              f"{r['compression_vs_fp32']:>7.2f}{r['rel_l2_error_pct']:>10.3f}{r['mae_pct']:>9.3f}")
    b = part_b()
    print(f"\nDynamic INT8: {b['fp32_size_mb']} MB -> {b['int8_size_mb']} MB ({b['size_reduction']}x), "
          f"{b['fp32_latency_ms']} ms -> {b['int8_latency_ms']} ms ({b['speedup']}x), "
          f"output drift {b['mean_relative_output_diff_pct']}%")
    result = {"run_at": now_iso(), "matrix_shape": [N, N], "block_size": BLOCK,
              "part_a_numpy": a, "part_b_torch_dynamic_int8": b}
    save_json(RESULTS / "lab2_quantization.json", result)
    update_summary("lab2_quantization", result)
    return result


if __name__ == "__main__":
    main()
