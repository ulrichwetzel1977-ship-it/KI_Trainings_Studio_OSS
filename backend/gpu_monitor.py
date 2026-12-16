import subprocess
from typing import Any, Dict, List

import psutil

from .device_utils import detect_accelerator, free_accelerator_memory

# Prime cpu_percent once so subsequent non-blocking calls return accurate readings
psutil.cpu_percent(interval=None)


def get_cpu_and_disks() -> Dict[str, Any]:
    """Read live CPU, RAM, and local disk space metrics via psutil."""
    vm = psutil.virtual_memory()
    cpu_info = {
        "percent": round(psutil.cpu_percent(interval=None), 1),
        "cores": psutil.cpu_count(logical=True) or 0,
        "ram_used_gb": round(vm.used / (1024**3), 1),
        "ram_total_gb": round(vm.total / (1024**3), 1),
        "ram_percent": round(vm.percent, 1),
    }

    disks: List[Dict[str, Any]] = []
    seen = set()
    for part in psutil.disk_partitions(all=False):
        mount = part.mountpoint
        if not mount or mount in seen:
            continue
        if "cdrom" in (part.opts or "").lower() or not part.fstype:
            continue
        seen.add(mount)
        try:
            usage = psutil.disk_usage(mount)
            label = mount.rstrip("\\/") or mount
            disks.append(
                {
                    "drive": label,
                    "used_gb": round(usage.used / (1024**3), 1),
                    "free_gb": round(usage.free / (1024**3), 1),
                    "total_gb": round(usage.total / (1024**3), 1),
                    "percent": round(usage.percent, 1),
                }
            )
        except Exception:
            continue

    return {"cpu": cpu_info, "disks": disks}


DEFAULT_KWH_PRICE_EUR = 0.32  # Typischer Strompreis DE (€/kWh)


def _safe_float(val: str, default: float = 0.0) -> float:
    try:
        return float(val.strip())
    except Exception:
        return default


def _build_power_metrics(gpu_w: float, gpu_limit_w: float, cpu_pct: float) -> Dict[str, Any]:
    """Combine exact GPU sensor wattage with realistic CPU/board/PSU estimate for total PC power."""
    cpu_est_w = round(22.0 + (max(0.0, min(100.0, cpu_pct)) / 100.0) * 73.0, 1)
    base_sys_w = 35.0  # Mainboard, RAM, SSDs, Luefter
    raw_sum = max(0.0, gpu_w) + cpu_est_w + base_sys_w
    system_w = round(raw_sum * 1.10, 1)  # inkl. ~10 % Netzteil-Verlust
    return {
        "gpu_w": round(max(0.0, gpu_w), 1),
        "gpu_limit_w": round(max(0.0, gpu_limit_w), 1),
        "cpu_est_w": cpu_est_w,
        "base_sys_w": base_sys_w,
        "system_w": system_w,
        "price_eur_kwh": DEFAULT_KWH_PRICE_EUR,
    }


def sample_power_watts() -> Dict[str, float]:
    """Fast lightweight power sample (GPU sensor + total PC estimate) for energy integration."""
    gpu_w = 0.0
    gpu_limit_w = 0.0
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) >= 2:
                gpu_w = _safe_float(parts[0], 0.0)
                gpu_limit_w = _safe_float(parts[1], 0.0)
    except Exception:
        pass
    cpu_pct = psutil.cpu_percent(interval=None)
    p = _build_power_metrics(gpu_w, gpu_limit_w, cpu_pct)
    return {
        "gpu_w": p["gpu_w"],
        "gpu_limit_w": p["gpu_limit_w"],
        "system_w": p["system_w"],
    }


def get_gpu_status() -> Dict[str, Any]:
    """Read live GPU metrics across NVIDIA (nvidia-smi), AMD ROCm, Intel XPU, and Apple MPS."""
    accel = detect_accelerator()
    info: Dict[str, Any] = {
        "available": accel["backend"] != "cpu",
        "backend": accel["backend"],
        "vendor": accel["vendor"],
        "name": accel["device_name"],
        "vram_used_mb": 0,
        "vram_total_mb": 0,
        "vram_percent": 0.0,
        "gpu_util_percent": 0,
        "temperature_c": 0,
    }

    # 1. NVIDIA via nvidia-smi (incl. exact live power.draw & power.limit)
    if accel["backend"] in {"cuda", "cpu"}:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            if out:
                line = out.splitlines()[0]
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 5:
                    used = int(float(parts[1]))
                    total = int(float(parts[2]))
                    util = int(float(parts[3]))
                    temp = int(float(parts[4]))
                    gpu_w = _safe_float(parts[5], 0.0) if len(parts) >= 6 else 0.0
                    gpu_limit_w = _safe_float(parts[6], 0.0) if len(parts) >= 7 else 0.0
                    info.update(
                        {
                            "available": True,
                            "backend": "cuda",
                            "vendor": "NVIDIA CUDA",
                            "name": parts[0],
                            "vram_used_mb": used,
                            "vram_total_mb": total,
                            "vram_percent": round((used / total) * 100, 1) if total > 0 else 0.0,
                            "gpu_util_percent": util,
                            "temperature_c": temp,
                        }
                    )
                    cpu_disks = get_cpu_and_disks()
                    info.update(cpu_disks)
                    info["power"] = _build_power_metrics(
                        gpu_w, gpu_limit_w, cpu_disks["cpu"]["percent"]
                    )
                    return info
        except Exception:
            pass

    # 2. PyTorch fallback for AMD ROCm / NVIDIA CUDA / Intel XPU
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            total = int(props.total_memory / (1024 * 1024))
            used = int(torch.cuda.memory_allocated(0) / (1024 * 1024))
            info.update(
                {
                    "available": True,
                    "name": props.name,
                    "vram_used_mb": used,
                    "vram_total_mb": total,
                    "vram_percent": round((used / total) * 100, 1) if total > 0 else 0.0,
                }
            )
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            props = torch.xpu.get_device_properties(0)
            total = int(props.total_memory / (1024 * 1024))
            used = int(torch.xpu.memory_allocated(0) / (1024 * 1024))
            info.update(
                {
                    "available": True,
                    "backend": "xpu",
                    "vendor": "Intel XPU",
                    "name": props.name,
                    "vram_used_mb": used,
                    "vram_total_mb": total,
                    "vram_percent": round((used / total) * 100, 1) if total > 0 else 0.0,
                }
            )
    except Exception:
        pass

    cpu_disks = get_cpu_and_disks()
    info.update(cpu_disks)
    info["power"] = _build_power_metrics(0.0, 0.0, cpu_disks["cpu"]["percent"])
    return info


def free_cuda_memory() -> None:
    """Force garbage collection and clear accelerator cache (CUDA / ROCm / Intel XPU / MPS)."""
    free_accelerator_memory()
