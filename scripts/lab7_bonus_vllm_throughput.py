"""Lab 7 (bonus) - Concurrency: queueing on Ollama vs continuous batching on vLLM.

Fires C simultaneous streaming requests (asyncio + worker threads, stdlib
HTTP) and measures client-side TTFT, end-to-end latency and aggregate
throughput for each concurrency level.

  --backend ollama : http://127.0.0.1:11434/api/generate (local, default)
  --backend vllm   : http://127.0.0.1:8000/v1/completions, e.g. on Colab/NVIDIA:
                     vllm serve Qwen/Qwen2.5-1.5B-Instruct

Example:
  python scripts/lab7_bonus_vllm_throughput.py --backend ollama --concurrency 1 4 8 \
      --model qwen2.5:3b-instruct-q4_K_M
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import urllib.request
import uuid

from common import OLLAMA_URL, RESULTS, loaded_status, now_iso, save_json, unload_all, unload_model, update_summary

PROMPT = ("In four sentences, explain to a new bank analyst why a sudden burst of small incoming transfers "
          "followed by one large outgoing crypto transfer is an anti-money-laundering red flag.")


def _stream_request(backend: str, url: str, model: str, max_tokens: int) -> dict:
    """Blocking streaming request; returns client-side TTFT, latency and token count."""
    prompt = f"[req {uuid.uuid4().hex[:6]}] {PROMPT}"
    if backend == "ollama":
        body = {"model": model, "prompt": prompt, "stream": True,
                "options": {"num_predict": max_tokens, "temperature": 0.1, "num_ctx": 4096}}
        endpoint = f"{url}/api/generate"
    else:
        body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.1, "stream": True,
                "stream_options": {"include_usage": True}}
        endpoint = f"{url}/v1/completions"
    req = urllib.request.Request(endpoint, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, tokens, server = None, 0, {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line:
                continue
            if backend == "vllm":
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                line = line[5:].strip()
            chunk = json.loads(line)
            if backend == "ollama":
                if chunk.get("response") and ttft is None:
                    ttft = time.perf_counter() - t0
                if chunk.get("done"):
                    tokens = chunk.get("eval_count", 0)
                    server = {"eval_tok_s": round(chunk["eval_count"] / (chunk["eval_duration"] / 1e9), 2)}
            else:
                if chunk.get("choices") and chunk["choices"][0].get("text") and ttft is None:
                    ttft = time.perf_counter() - t0
                if chunk.get("usage"):
                    tokens = chunk["usage"].get("completion_tokens", tokens)
    total = time.perf_counter() - t0
    return {"ttft_s": round(ttft or total, 3), "latency_s": round(total, 3), "tokens": tokens, **server}


async def run_level(backend: str, url: str, model: str, c: int, max_tokens: int) -> dict:
    """Launch ``c`` concurrent requests and aggregate their metrics."""
    t0 = time.perf_counter()
    res = await asyncio.gather(*[asyncio.to_thread(_stream_request, backend, url, model, max_tokens)
                                 for _ in range(c)])
    wall = time.perf_counter() - t0
    toks = sum(r["tokens"] for r in res)
    return {"concurrency": c, "wall_s": round(wall, 3), "total_tokens": toks,
            "aggregate_tok_s": round(toks / wall, 2),
            "per_request_tok_s_mean": round(statistics.mean(r["tokens"] / r["latency_s"] for r in res), 2),
            "ttft_mean_s": round(statistics.mean(r["ttft_s"] for r in res), 3),
            "ttft_max_s": round(max(r["ttft_s"] for r in res), 3),
            "latency_mean_s": round(statistics.mean(r["latency_s"] for r in res), 3),
            "latency_p95_s": round(sorted(r["latency_s"] for r in res)[max(0, int(0.95 * c) - 1)], 3),
            "requests": res}


async def main_async(args) -> dict:
    url = args.url or (OLLAMA_URL if args.backend == "ollama" else "http://127.0.0.1:8000")
    placement = None
    if args.backend == "ollama":
        unload_all()
        await asyncio.to_thread(_stream_request, "ollama", url, args.model, 8)  # load + warm-up
        placement = loaded_status(args.model)
    levels = []
    for c in args.concurrency:
        lv = await run_level(args.backend, url, args.model, c, args.max_tokens)
        levels.append(lv)
        print(f"C={c:<3} wall {lv['wall_s']:7.2f}s | aggregate {lv['aggregate_tok_s']:7.2f} tok/s | "
              f"per-req {lv['per_request_tok_s_mean']:6.2f} tok/s | TTFT mean {lv['ttft_mean_s']:.3f}s "
              f"max {lv['ttft_max_s']:.3f}s | latency mean {lv['latency_mean_s']:.2f}s")
    if args.backend == "ollama":
        unload_model(args.model)
    base = levels[0]["aggregate_tok_s"]
    for lv in levels:
        lv["throughput_scaling_vs_c1"] = round(lv["aggregate_tok_s"] / base, 2)
        lv["latency_scaling_vs_c1"] = round(lv["latency_mean_s"] / levels[0]["latency_mean_s"], 2)
    return {"run_at": now_iso(), "backend": args.backend, "url": url, "model": args.model,
            "max_tokens": args.max_tokens, "placement": placement, "levels": levels,
            "note": ("Ollama serves up to OLLAMA_NUM_PARALLEL requests per loaded model with a shared KV "
                     "budget; vLLM uses PagedAttention + continuous batching, so aggregate throughput "
                     "grows far more with concurrency on datacentre GPUs.")}


def main() -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["ollama", "vllm"], default="ollama")
    ap.add_argument("--model", default="qwen2.5:3b-instruct-q4_K_M")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--url", default=None)
    args = ap.parse_args()
    result = asyncio.run(main_async(args))
    save_json(RESULTS / f"lab7_concurrency_{args.backend}.json", result)
    update_summary(f"lab7_concurrency_{args.backend}",
                   {k: v for k, v in result.items() if k != "levels"} |
                   {"levels": [{k: v for k, v in lv.items() if k != "requests"} for lv in result["levels"]]})
    return result


if __name__ == "__main__":
    main()
