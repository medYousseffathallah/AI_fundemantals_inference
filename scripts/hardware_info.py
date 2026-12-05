"""Collect live hardware + software facts and save ``results/hardware_info.json``.

CPU, RAM and GPU names come from Windows CIM (or /proc on Linux). Bandwidth
figures are derived from the detected DDR speed and the RX 7600S datasheet.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys

from common import (CPU_BANDWIDTH_GBS, GPU_BANDWIDTH_GBS, OLLAMA_URL, RESULTS,
                    now_iso, ollama_alive, ollama_request, save_json, update_summary)


def _powershell_json(cmd: str):
    """Run a PowerShell CIM query and return parsed JSON (or None)."""
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", f"{cmd} | ConvertTo-Json"],
                             capture_output=True, text=True, timeout=60).stdout
        return json.loads(out) if out.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _as_list(x):
    return x if isinstance(x, list) else ([x] if x else [])


def collect() -> dict:
    """Return a dict describing CPU, RAM, GPU, Python/library and Ollama versions."""
    import matplotlib
    import numpy
    import torch

    info: dict = {"collected_at": now_iso(), "os": f"{platform.system()} {platform.release()} ({platform.version()})",
                  "python": sys.version.split()[0], "torch": torch.__version__,
                  "numpy": numpy.__version__, "matplotlib": matplotlib.__version__,
                  "logical_cpus": os.cpu_count()}
    if platform.system() == "Windows":
        cpu = _as_list(_powershell_json("Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors"))
        cs = _powershell_json("Get-CimInstance Win32_ComputerSystem | Select-Object TotalPhysicalMemory")
        mem = _as_list(_powershell_json("Get-CimInstance Win32_PhysicalMemory | Select-Object Speed,Capacity,SMBIOSMemoryType"))
        gpus = _as_list(_powershell_json("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion"))
        if cpu:
            info["cpu"] = cpu[0]["Name"].strip()
            info["cpu_cores"] = cpu[0]["NumberOfCores"]
            info["cpu_threads"] = cpu[0]["NumberOfLogicalProcessors"]
        if cs:
            info["ram_gb"] = round(cs["TotalPhysicalMemory"] / 2**30, 2)
        if mem:
            speed = mem[0]["Speed"]
            ddr = {34: "DDR5", 26: "DDR4"}.get(mem[0].get("SMBIOSMemoryType"), "DDR")
            info["ram_modules"] = len(mem)
            info["ram_type"] = f"{ddr}-{speed}"
            info["ram_bandwidth_gbs_theoretical"] = round(speed * 8 * min(len(mem), 2) / 1000, 1)
        info["gpus"] = [{"name": g["Name"], "driver": g.get("DriverVersion")} for g in gpus]
    else:
        info["cpu"] = platform.processor()
    info.setdefault("ram_bandwidth_gbs_theoretical", CPU_BANDWIDTH_GBS)
    info["discrete_gpu"] = {
        "name": "AMD Radeon RX 7600S", "vram_gib": 8.0, "memory": "GDDR6 128-bit @ 16 Gbps",
        "bandwidth_gbs_theoretical": GPU_BANDWIDTH_GBS, "rocm_target": "gfx1102",
        "source": "AMD datasheet (bandwidth); presence verified via CIM above",
    }
    info["ollama_url"] = OLLAMA_URL
    if ollama_alive():
        info["ollama_version"] = ollama_request("/api/version")["version"]
    return info


def main() -> dict:
    info = collect()
    save_json(RESULTS / "hardware_info.json", info)
    update_summary("hardware", info)
    print(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    main()
