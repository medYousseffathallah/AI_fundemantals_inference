"""Shared helpers for the Session 4 inference labs.

Provides repo paths, JSON persistence, a consolidated-summary updater and a
tiny stdlib-only Ollama client (``urllib.request``) used by Labs 5-7, the
FinTech 20Q evaluation and the FinTech assistant CLI.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Windows consoles default to cp1252; model output often contains Unicode.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
CHARTS = RESULTS / "charts"
SUMMARY_PATH = RESULTS / "benchmark_summary.json"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

# The four benchmark models (exact Ollama tags).
BENCHMARK_MODELS = [
    "llama3.2:1b",
    "qwen2.5:3b-instruct-q4_K_M",
    "qwen2.5:3b-instruct-q8_0",
    "martain7r/finance-llama-8b:q4_k_m",
]
FINTECH_MODEL = "fintech-analyst"

# Published peak memory bandwidth of this laptop (used only as a theoretical
# ceiling for the "tok/s ~= bandwidth / model size" rule of thumb).
GPU_BANDWIDTH_GBS = 256.0  # RX 7600S: 128-bit GDDR6 @ 16 Gbps
CPU_BANDWIDTH_GBS = 76.8   # dual-channel DDR5-4800 (2 x 8 B x 4800 MT/s)
GPU_ACTIVE_W = 65.0        # RX 7600S typical active board power during decode
CPU_ACTIVE_W = 45.0        # Ryzen 9 7940HS sustained package power


def now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_json(path: Path, data: Any) -> Path:
    """Write ``data`` as pretty JSON, creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON from ``path`` or return ``default`` if it does not exist."""
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def update_summary(section: str, data: Any) -> None:
    """Merge one lab's results into ``results/benchmark_summary.json``."""
    summary = load_json(SUMMARY_PATH, {}) or {}
    summary[section] = data
    summary["last_updated"] = now_iso()
    save_json(SUMMARY_PATH, summary)


# --------------------------------------------------------------------------
# Ollama client (stdlib only)
# --------------------------------------------------------------------------
def ollama_request(path: str, payload: dict | None = None, timeout: float = 900.0) -> dict:
    """GET (payload None) or POST JSON to the Ollama REST API and decode the reply."""
    url = f"{OLLAMA_URL}{path}"
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def ollama_alive() -> bool:
    """Return True if the Ollama server answers ``/api/version``."""
    try:
        ollama_request("/api/version", timeout=5)
        return True
    except (urllib.error.URLError, OSError):
        return False


def list_tags() -> dict[str, dict]:
    """Return ``{model_name: tag_entry}`` from ``/api/tags``."""
    return {m["name"]: m for m in ollama_request("/api/tags").get("models", [])}


def canonical(name: str) -> str:
    """Ollama reports untagged models as ``name:latest``."""
    return name if ":" in name else f"{name}:latest"


def model_metadata(name: str, tags: dict[str, dict] | None = None) -> dict:
    """Live metadata (size, params, quantization, context) for one model."""
    tags = tags if tags is not None else list_tags()
    entry = tags.get(canonical(name))
    if entry is None:
        return {"name": name, "installed": False}
    det = entry.get("details", {})
    return {
        "name": name,
        "installed": True,
        "size_bytes": entry.get("size"),
        "size_gb": round(entry.get("size", 0) / 1e9, 3),
        "parameter_size": det.get("parameter_size"),
        "quantization_level": det.get("quantization_level"),
        "family": det.get("family"),
        "format": det.get("format"),
        "context_length": det.get("context_length"),
        "digest": entry.get("digest", "")[:12],
    }


def model_architecture(name: str) -> dict:
    """Read layer / KV-head / head-dim figures from ``/api/show`` model_info."""
    info = ollama_request("/api/show", {"model": name}).get("model_info", {})
    arch = info.get("general.architecture", "")
    get = lambda k: info.get(f"{arch}.{k}")  # noqa: E731
    layers, kv_heads = get("block_count"), get("attention.head_count_kv")
    head_dim = get("attention.key_length")
    if head_dim is None and get("embedding_length") and get("attention.head_count"):
        head_dim = get("embedding_length") // get("attention.head_count")
    kv_bytes = 2 * layers * kv_heads * head_dim * 2 if all((layers, kv_heads, head_dim)) else None
    return {
        "architecture": arch,
        "parameter_count": info.get("general.parameter_count"),
        "layers": layers,
        "attention_heads": get("attention.head_count"),
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "kv_cache_fp16_bytes_per_token": kv_bytes,
    }


def unload_model(name: str) -> None:
    """Evict ``name`` from VRAM/RAM via ``keep_alive: 0``."""
    try:
        ollama_request("/api/generate", {"model": name, "keep_alive": 0}, timeout=120)
    except urllib.error.HTTPError:
        pass


def unload_all(wait_s: float = 30.0) -> None:
    """Unload every resident model and wait until ``/api/ps`` is empty."""
    for m in ollama_request("/api/ps").get("models", []):
        unload_model(m["name"])
    deadline = time.time() + wait_s
    while time.time() < deadline and ollama_request("/api/ps").get("models"):
        time.sleep(0.5)


def loaded_status(name: str) -> dict | None:
    """Return the ``/api/ps`` entry for ``name`` with derived GPU/CPU split."""
    for m in ollama_request("/api/ps").get("models", []):
        if canonical(name) in (m["name"], m.get("model")):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            gpu_pct = round(100.0 * vram / size, 1) if size else 0.0
            if gpu_pct >= 99.9:
                processor = "100% GPU"
            elif gpu_pct <= 0.1:
                processor = "100% CPU"
            else:
                processor = f"{100 - gpu_pct:.0f}%/{gpu_pct:.0f}% CPU/GPU"
            return {
                "size_bytes": size,
                "size_vram_bytes": vram,
                "size_gb": round(size / 1e9, 3),
                "size_vram_gb": round(vram / 1e9, 3),
                "gpu_pct": gpu_pct,
                "cpu_pct": round(100.0 - gpu_pct, 1),
                "processor": processor,
                "context_length": m.get("context_length"),
            }
    return None


def generate(model: str, prompt: str, options: dict | None = None,
             system: str | None = None, keep_alive: str | int = "10m",
             fmt: str | None = None, timeout: float = 900.0) -> dict:
    """Non-streaming ``/api/generate`` call returning raw reply + derived metrics."""
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False,
                               "keep_alive": keep_alive, "options": options or {}}
    if system:
        payload["system"] = system
    if fmt:
        payload["format"] = fmt
    t0 = time.perf_counter()
    r = ollama_request("/api/generate", payload, timeout=timeout)
    wall = time.perf_counter() - t0
    return {"response": r.get("response", ""), "metrics": derive_metrics(r, wall), "raw": r}


def derive_metrics(r: dict, wall_s: float | None = None) -> dict:
    """Convert Ollama nanosecond counters into human-readable metrics."""
    ns = 1e9
    pe_n, pe_d = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0)
    ev_n, ev_d = r.get("eval_count", 0), r.get("eval_duration", 0)
    load = r.get("load_duration", 0) / ns
    return {
        "load_duration_s": round(load, 4),
        "ttft_s": round(pe_d / ns, 4),
        "ttft_incl_load_s": round(load + pe_d / ns, 4),
        "prompt_eval_count": pe_n,
        "prompt_tok_s": round(pe_n / (pe_d / ns), 2) if pe_d else None,
        "eval_count": ev_n,
        "gen_tok_s": round(ev_n / (ev_d / ns), 2) if ev_d else None,
        "tpot_ms": round(ev_d / ns / ev_n * 1000, 2) if ev_n else None,
        "total_duration_s": round(r.get("total_duration", 0) / ns, 4),
        "wall_s": round(wall_s, 4) if wall_s is not None else None,
    }
