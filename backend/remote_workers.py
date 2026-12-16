import io
import json
import os
import random
import re
import shutil
import tempfile
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import requests

from .config import ADAPTERS_DIR, DATASETS_DIR, USER_SETTINGS
from .gpu_monitor import get_gpu_status
from .state_db import state_db

_WORKERS_KEY = "remote_gpu_workers"
_COMPUTE_SETTINGS_KEY = "compute_execution_settings"
_CLUSTER_JOBS_KEY = "cluster_training_jobs"


def get_compute_settings() -> Dict[str, Any]:
    raw = state_db.get_value(_COMPUTE_SETTINGS_KEY, {})
    if not isinstance(raw, dict):
        raw = {}
    mode = str(raw.get("compute_mode") or "local").strip().lower()
    if mode not in {"local", "remote_only"}:
        mode = "local"
    return {
        "compute_mode": mode,  # local (Standard) | remote_only (Controller ohne lokale GPU)
        "default_worker_id": str(raw.get("default_worker_id") or "").strip(),
    }


def save_compute_settings(compute_mode: str, default_worker_id: str = "") -> Dict[str, Any]:
    mode = (compute_mode or "local").strip().lower()
    if mode not in {"local", "remote_only"}:
        raise ValueError(f"Ungültiger Rechenmodus: {compute_mode}")
    cfg = {
        "compute_mode": mode,
        "default_worker_id": (default_worker_id or "").strip(),
    }
    state_db.set_value(_COMPUTE_SETTINGS_KEY, cfg)
    return cfg


def list_cluster_jobs() -> List[Dict[str, Any]]:
    raw = state_db.get_value(_CLUSTER_JOBS_KEY, [])
    return raw if isinstance(raw, list) else []


def get_local_worker_token() -> str:
    """Return the configured worker token for accepting remote training jobs on this host."""
    return (
        os.environ.get("KI_WORKER_TOKEN")
        or str(USER_SETTINGS.get("worker_token") or "")
    ).strip()


def _normalize_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if u and not u.startswith(("http://", "https://")):
        u = "http://" + u
    return u


VALID_WORKER_TYPES = {"studio_gpu", "ollama", "lm_studio", "openai", "anthropic", "gemini"}

DEFAULT_WORKER_URLS = {
    "studio_gpu": "http://192.168.178.50:8000",
    "ollama": "http://127.0.0.1:11434",
    "lm_studio": "http://127.0.0.1:1234",
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
}


def list_registered_workers() -> List[Dict[str, Any]]:
    raw = state_db.get_value(_WORKERS_KEY, [])
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, Any]] = []
    for item in raw:
        if isinstance(item, dict) and item.get("id") and item.get("url"):
            wtype = str(item.get("server_type") or "studio_gpu").strip().lower()
            if wtype not in VALID_WORKER_TYPES:
                wtype = "studio_gpu"
            out.append(
                {
                    "id": str(item["id"]),
                    "name": str(item.get("name") or item["url"]),
                    "server_type": wtype,
                    "url": _normalize_url(str(item["url"])),
                    "api_token": str(item.get("api_token") or ""),
                    "default_model": str(item.get("default_model") or ""),
                }
            )
    return out


def _save_workers(workers: List[Dict[str, Any]]) -> None:
    state_db.set_value(_WORKERS_KEY, workers)


def add_worker(
    name: str,
    url: str,
    api_token: str = "",
    server_type: str = "studio_gpu",
    default_model: str = "",
) -> Dict[str, Any]:
    wtype = (server_type or "studio_gpu").strip().lower()
    if wtype not in VALID_WORKER_TYPES:
        raise ValueError(f"Unbekannter Server-Typ: {server_type}")
    norm_url = _normalize_url(url or DEFAULT_WORKER_URLS.get(wtype, ""))
    if not norm_url:
        raise ValueError("Bitte eine gültige Server-URL angeben.")
    clean_name = (name or "").strip() or f"{wtype.upper()} ({norm_url.replace('http://', '').replace('https://', '')})"
    workers = list_registered_workers()
    entry = {
        "id": uuid.uuid4().hex[:10],
        "name": clean_name,
        "server_type": wtype,
        "url": norm_url,
        "api_token": (api_token or "").strip(),
        "default_model": (default_model or "").strip(),
    }
    workers.append(entry)
    _save_workers(workers)
    return {
        "id": entry["id"],
        "name": entry["name"],
        "server_type": entry["server_type"],
        "url": entry["url"],
        "default_model": entry["default_model"],
        "has_token": bool(entry["api_token"]),
    }


def delete_worker(worker_id: str) -> Dict[str, Any]:
    workers = list_registered_workers()
    kept = [w for w in workers if w["id"] != worker_id]
    if len(kept) == len(workers):
        raise FileNotFoundError(f"GPU-Server '{worker_id}' nicht gefunden.")
    _save_workers(kept)
    return {"ok": True, "deleted": worker_id}


def _get_worker(worker_id: str) -> Dict[str, Any]:
    for w in list_registered_workers():
        if w["id"] == worker_id:
            return w
    raise FileNotFoundError(f"GPU-Server '{worker_id}' nicht gefunden.")


def _headers(worker: Dict[str, Any]) -> Dict[str, str]:
    h: Dict[str, str] = {}
    if worker.get("api_token"):
        h["X-Worker-Token"] = worker["api_token"]
    return h


def probe_worker(worker: Dict[str, Any], timeout: float = 3.5) -> Dict[str, Any]:
    wtype = worker.get("server_type", "studio_gpu")
    token = worker.get("api_token", "")
    url = worker["url"].rstrip("/")
    base = {
        "id": worker["id"],
        "name": worker["name"],
        "server_type": wtype,
        "url": url,
        "default_model": worker.get("default_model", ""),
        "has_token": bool(token),
        "online": False,
        "error": None,
        "gpu": None,
        "training": None,
        "models": [],
        "can_train_qlora": wtype == "studio_gpu",
    }
    try:
        if wtype == "studio_gpu":
            r = requests.get(f"{url}/api/monitor/status", headers=_headers(worker), timeout=timeout)
            if r.status_code != 200:
                base["error"] = f"HTTP {r.status_code}"
                return base
            data = r.json()
            base["online"] = True
            base["hostname"] = data.get("hostname", "")
            base["gpu"] = data.get("gpu")
            base["training"] = data.get("training")
            base["active_jobs"] = data.get("active_jobs", [])
            return base

        if wtype == "ollama":
            r = requests.get(f"{url}/api/tags", timeout=timeout)
            if not r.ok:
                base["error"] = f"HTTP {r.status_code}"
                return base
            models = [m.get("name", "") for m in (r.json().get("models") or []) if m.get("name")]
            base["online"] = True
            base["models"] = models[:20]
            return base

        if wtype == "lm_studio":
            api_base = url if url.endswith("/v1") else f"{url}/v1"
            hdrs = {"Authorization": f"Bearer {token or 'lm-studio'}"}
            r = requests.get(f"{api_base}/models", headers=hdrs, timeout=timeout)
            if not r.ok:
                base["error"] = f"HTTP {r.status_code}"
                return base
            models = [m.get("id", "") for m in (r.json().get("data") or []) if m.get("id")]
            base["online"] = True
            base["models"] = models[:20]
            return base

        if wtype == "openai":
            key = token or os.environ.get("OPENAI_API_KEY", "").strip()
            if not key:
                base["error"] = "API-Key fehlt"
                return base
            api_base = url if url.endswith("/v1") else f"{url}/v1"
            r = requests.get(f"{api_base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
            if not r.ok:
                base["error"] = f"HTTP {r.status_code}"
                return base
            models = [m.get("id", "") for m in (r.json().get("data") or []) if m.get("id")]
            base["online"] = True
            base["models"] = models[:20]
            return base

        if wtype == "anthropic":
            key = token or os.environ.get("ANTHROPIC_API_KEY", "").strip()
            if not key:
                base["error"] = "API-Key fehlt"
                return base
            r = requests.get(
                f"{url}/v1/models",
                headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                timeout=timeout,
            )
            if not r.ok:
                base["error"] = f"HTTP {r.status_code}"
                return base
            models = [m.get("id", "") for m in (r.json().get("data") or []) if m.get("id")]
            base["online"] = True
            base["models"] = models[:20]
            return base

        if wtype == "gemini":
            key = token or os.environ.get("GEMINI_API_KEY", "").strip() or os.environ.get("GOOGLE_API_KEY", "").strip()
            if not key:
                base["error"] = "API-Key fehlt"
                return base
            r = requests.get(f"{url}/v1beta/models", params={"key": key}, timeout=timeout)
            if not r.ok:
                base["error"] = f"HTTP {r.status_code}"
                return base
            models = [
                str(m.get("name", "")).replace("models/", "")
                for m in (r.json().get("models") or [])
                if m.get("name")
            ]
            base["online"] = True
            base["models"] = [m for m in models if "gemini" in m.lower()][:20]
            return base

        return base
    except Exception as e:
        base["error"] = str(e)
        return base


def list_workers_with_status() -> List[Dict[str, Any]]:
    workers = list_registered_workers()
    if not workers:
        return []
    with ThreadPoolExecutor(max_workers=min(8, len(workers))) as ex:
        return list(ex.map(probe_worker, workers))


def estimate_required_vram_gb(
    model_id: str,
    quantization: str = "4bit_nf4",
    max_length: int = 768,
    supports_bnb_4bit: bool = True,
) -> float:
    """Estimate minimum GPU VRAM (GiB) needed to QLoRA/LoRA-train the given model."""
    mid = (model_id or "").lower()
    quant = (quantization or "4bit_nf4").strip().lower()
    if not supports_bnb_4bit and quant in {"4bit_nf4", "4bit_fp4", "8bit"}:
        quant = "none_bf16"

    # Special-case Gemma 4 effective + per-layer embeddings
    if "gemma-4-e2b" in mid:
        params_b = 4.2
    elif "gemma-4-e4b" in mid:
        params_b = 7.2
    else:
        m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", mid)
        params_b = float(m.group(1)) if m else 7.0

    if quant in {"4bit_nf4", "4bit_fp4"}:
        base_gb = params_b * 0.68 + 2.4
    elif quant == "8bit":
        base_gb = params_b * 1.25 + 2.8
    else:
        base_gb = params_b * 2.35 + 3.2

    ctx_extra = max(0.0, (int(max_length or 768) - 768) / 512.0) * 0.8
    return round(base_gb + ctx_extra, 1)


def evaluate_node_compatibility(
    name: str,
    online: bool,
    gpu: Optional[Dict[str, Any]],
    training_status: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Check whether a GPU node (local or remote) can safely load & train the requested model."""
    model_id = str(params.get("model_id") or "")
    quant = str(params.get("quantization") or "4bit_nf4")
    max_len = int(params.get("max_length", 768) or 768)

    if not online:
        return {"compatible": False, "name": name, "reason": "Server ist offline / nicht erreichbar."}
    if training_status in {"loading", "training", "saving"}:
        return {"compatible": False, "name": name, "reason": f"Belegt (aktuell: {training_status})."}
    if not gpu or not gpu.get("available"):
        return {"compatible": False, "name": name, "reason": "Keine unterstützte GPU erkannt."}

    backend = str(gpu.get("backend") or "cuda").lower()
    supports_bnb = backend == "cuda"
    req_vram = estimate_required_vram_gb(model_id, quant, max_len, supports_bnb_4bit=supports_bnb)
    total_vram_gb = round(float(gpu.get("vram_total_mb") or 0) / 1024.0, 1)
    free_vram_gb = round(
        max(0.0, float(gpu.get("vram_total_mb") or 0) - float(gpu.get("vram_used_mb") or 0)) / 1024.0,
        1,
    )

    if total_vram_gb > 0 and total_vram_gb < req_vram:
        return {
            "compatible": False,
            "name": name,
            "required_vram_gb": req_vram,
            "total_vram_gb": total_vram_gb,
            "reason": (
                f"Zu wenig GPU-VRAM: benötigt ~{req_vram} GB ({quant if supports_bnb else 'BF16-Fallback'}), "
                f"vorhanden sind {total_vram_gb} GB ({gpu.get('name', 'GPU')})."
            ),
        }

    # Check if another process already consumes too much VRAM
    if total_vram_gb > 0 and free_vram_gb < max(2.0, req_vram * 0.75):
        return {
            "compatible": False,
            "name": name,
            "required_vram_gb": req_vram,
            "total_vram_gb": total_vram_gb,
            "reason": (
                f"VRAM aktuell anderweitig belegt: nur {free_vram_gb} GB frei von {total_vram_gb} GB "
                f"(benötigt ~{req_vram} GB)."
            ),
        }

    return {
        "compatible": True,
        "name": name,
        "required_vram_gb": req_vram,
        "total_vram_gb": total_vram_gb,
        "free_vram_gb": free_vram_gb,
        "reason": f"Geeignet ({gpu.get('name', 'GPU')} · {total_vram_gb} GB VRAM, benötigt ~{req_vram} GB).",
    }


def check_all_nodes_compatibility(
    params: Dict[str, Any], local_training_status: str = "idle"
) -> Dict[str, Any]:
    local_gpu = get_gpu_status()
    local_check = evaluate_node_compatibility(
        "Lokal (Dieser PC)", True, local_gpu, local_training_status, params
    )
    local_check["id"] = "local"

    worker_checks: List[Dict[str, Any]] = []
    for w in list_workers_with_status():
        if not w.get("can_train_qlora"):
            continue
        chk = evaluate_node_compatibility(
            w["name"],
            bool(w.get("online")),
            w.get("gpu"),
            str((w.get("training") or {}).get("status") or "idle"),
            params,
        )
        chk["id"] = w["id"]
        worker_checks.append(chk)

    return {"local": local_check, "workers": worker_checks}


def start_remote_training(worker_id: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """Pre-flight check hardware compatibility, upload dataset JSONL, and start training on remote GPU worker."""
    worker = _get_worker(worker_id)
    probed = probe_worker(worker)
    compat = evaluate_node_compatibility(
        worker["name"],
        bool(probed.get("online")),
        probed.get("gpu"),
        str((probed.get("training") or {}).get("status") or "idle"),
        params,
    )
    if not compat["compatible"]:
        raise ValueError(f"Server '{worker['name']}' nicht geeignet: {compat['reason']}")

    dataset_name = Path(str(params.get("dataset") or "")).name
    local_ds = (DATASETS_DIR / dataset_name).resolve()
    if local_ds.parent != DATASETS_DIR.resolve() or not local_ds.exists():
        raise FileNotFoundError(f"Lokaler Datensatz '{dataset_name}' nicht gefunden.")

    hdrs = _headers(worker)

    # 1. Transfer dataset JSONL to remote worker
    with local_ds.open("rb") as f:
        up = requests.post(
            f"{worker['url']}/api/worker/upload-dataset",
            headers=hdrs,
            files={"file": (dataset_name, f, "application/jsonl")},
            timeout=300,
        )
    if up.status_code == 403:
        raise PermissionError(
            f"Zugriff auf '{worker['name']}' verweigert (403). Bitte prüfe den Worker-Token (KI_WORKER_TOKEN) auf dem Ziel-Server."
        )
    if not up.ok:
        detail = ""
        try:
            detail = up.json().get("detail", up.text)
        except Exception:
            detail = up.text
        raise RuntimeError(f"Datensatz-Upload zu '{worker['name']}' fehlgeschlagen: {detail}")

    # 2. Start training on remote worker (only attach HF token if user explicitly opted in!)
    remote_payload = dict(params)
    forward_tok = bool(remote_payload.pop("forward_hf_token", False))
    remote_payload.pop("hf_token", None)
    if forward_tok:
        tok = ""
        try:
            from huggingface_hub import get_token

            tok = (get_token() or "").strip()
        except Exception:
            tok = ""
        if not tok:
            tok = (os.environ.get("HF_TOKEN") or "").strip()
        if tok:
            remote_payload["hf_token"] = tok

    res = requests.post(
        f"{worker['url']}/api/training/start",
        headers=hdrs,
        json=remote_payload,
        timeout=30,
    )
    if not res.ok:
        detail = ""
        try:
            detail = res.json().get("detail", res.text)
        except Exception:
            detail = res.text
        raise RuntimeError(f"Trainingsstart auf '{worker['name']}' fehlgeschlagen: {detail}")
    return {"ok": True, "worker_id": worker_id, "worker_name": worker["name"], "status": res.json()}


def control_remote_training(worker_id: str, action: str, adapter_name: str = "") -> Dict[str, Any]:
    worker = _get_worker(worker_id)
    hdrs = _headers(worker)
    if action == "pause":
        url = f"{worker['url']}/api/training/pause"
        r = requests.post(url, headers=hdrs, timeout=15)
    elif action == "stop":
        url = f"{worker['url']}/api/training/stop"
        r = requests.post(url, headers=hdrs, timeout=15)
    elif action == "resume":
        url = f"{worker['url']}/api/training/resume"
        r = requests.post(url, headers=hdrs, json={"adapter_name": adapter_name}, timeout=20)
    else:
        raise ValueError(f"Unbekannte Aktion: {action}")
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(f"Remote-Aktion '{action}' fehlgeschlagen: {detail}")
    return r.json()


def pull_remote_adapter(worker_id: str, adapter_name: str) -> Dict[str, Any]:
    """Download a finished LoRA adapter ZIP from a remote GPU worker into local ADAPTERS_DIR."""
    worker = _get_worker(worker_id)
    safe = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", Path(adapter_name).name).strip("._-")
    if not safe:
        raise ValueError("Ungültiger Adapter-Name.")

    r = requests.get(
        f"{worker['url']}/api/worker/adapters/{safe}/download",
        headers=_headers(worker),
        stream=True,
        timeout=300,
    )
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except Exception:
            detail = r.text
        raise RuntimeError(f"Adapter-Download von '{worker['name']}' fehlgeschlagen: {detail}")

    target_dir = (ADAPTERS_DIR / safe).resolve()
    if target_dir.parent != ADAPTERS_DIR.resolve():
        raise ValueError("Ungültiger Zielpfad.")

    buf = io.BytesIO()
    for chunk in r.iter_content(chunk_size=1024 * 256):
        if chunk:
            buf.write(chunk)
    buf.seek(0)

    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(buf, "r") as zf:
        for member in zf.infolist():
            # Prevent zip-slip
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            dest = (target_dir / rel).resolve()
            if target_dir not in dest.parents and dest != target_dir:
                continue
            if member.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as src, dest.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    return {"ok": True, "adapter_name": safe, "path": str(target_dir)}


def build_adapter_zip_bytes(adapter_name: str) -> bytes:
    """Pack a local adapter directory into an in-memory ZIP for remote pull."""
    safe = Path(adapter_name).name
    folder = (ADAPTERS_DIR / safe).resolve()
    if folder.parent != ADAPTERS_DIR.resolve() or not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Adapter '{adapter_name}' nicht gefunden.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in folder.rglob("*"):
            if p.is_file() and not any(part.startswith("checkpoint-") for part in p.relative_to(folder).parts):
                zf.write(p, arcname=str(p.relative_to(folder)))
    return buf.getvalue()


def start_cluster_sharded_training(
    worker_ids: List[str],
    include_local: bool,
    params: Dict[str, Any],
    local_start_callback: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    local_training_status: str = "idle",
) -> Dict[str, Any]:
    """
    Pre-flight check EVERY candidate GPU node for model/VRAM compatibility, skip unsuitable
    nodes automatically, split the JSONL dataset across ONLY compatible GPUs, and launch them!
    """
    targets: List[Dict[str, Any]] = []
    skipped_nodes: List[Dict[str, Any]] = []

    if include_local:
        local_chk = evaluate_node_compatibility(
            "Lokal (Dieser PC)", True, get_gpu_status(), local_training_status, params
        )
        if local_chk["compatible"]:
            targets.append({"kind": "local", "id": "local", "name": "Lokal (Dieser PC)"})
        else:
            skipped_nodes.append({"id": "local", "name": "Lokal (Dieser PC)", "reason": local_chk["reason"]})

    for wid in worker_ids:
        w = _get_worker(wid)
        if w.get("server_type", "studio_gpu") != "studio_gpu":
            skipped_nodes.append({"id": wid, "name": w["name"], "reason": "Kein GPU-Trainings-Worker."})
            continue
        probed = probe_worker(w)
        chk = evaluate_node_compatibility(
            w["name"],
            bool(probed.get("online")),
            probed.get("gpu"),
            str((probed.get("training") or {}).get("status") or "idle"),
            params,
        )
        if chk["compatible"]:
            targets.append({"kind": "remote", "id": w["id"], "name": w["name"]})
        else:
            skipped_nodes.append({"id": w["id"], "name": w["name"], "reason": chk["reason"]})

    if not targets:
        reasons = "; ".join(f"{s['name']}: {s['reason']}" for s in skipped_nodes) or "Keine GPU-Server ausgewählt."
        raise ValueError(f"Kein einziger ausgewählter GPU-Server ist für dieses Modell geeignet ({reasons}).")

    dataset_name = Path(str(params.get("dataset") or "")).name
    local_ds = (DATASETS_DIR / dataset_name).resolve()
    if local_ds.parent != DATASETS_DIR.resolve() or not local_ds.exists():
        raise FileNotFoundError(f"Lokaler Datensatz '{dataset_name}' nicht gefunden.")

    # If only 1 compatible GPU survived filtering, run the full dataset directly on that single node!
    if len(targets) == 1:
        t = targets[0]
        if t["kind"] == "local":
            if not local_start_callback:
                raise RuntimeError("Lokaler Start-Callback nicht verfügbar.")
            local_start_callback(params)
        else:
            start_remote_training(t["id"], params)
        return {
            "ok": True,
            "single_fallback": True,
            "skipped_nodes": skipped_nodes,
            "job": {
                "job_id": uuid.uuid4().hex[:10],
                "base_adapter": str(params.get("adapter_name") or "lora"),
                "model_id": params.get("model_id", ""),
                "source_dataset": dataset_name,
                "total_rows": sum(1 for ln in local_ds.read_text(encoding="utf-8").splitlines() if ln.strip()),
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "shards": [
                    {
                        "worker_id": t["id"],
                        "worker_name": t["name"],
                        "adapter_name": str(params.get("adapter_name") or "lora"),
                        "dataset": dataset_name,
                        "rows": 0,
                    }
                ],
            },
        }

    lines = [ln for ln in local_ds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if len(lines) < len(targets):
        raise ValueError(f"Datensatz hat nur {len(lines)} Einträge – zu wenig für {len(targets)} GPU-Knoten.")

    rng = random.Random(42)
    rng.shuffle(lines)

    n = len(targets)
    base_adapter = re.sub(r"[^a-zA-Z0-9_\-]", "_", str(params.get("adapter_name") or "cluster_lora")).strip("_") or "cluster_lora"
    ds_stem = local_ds.stem
    shards_results: List[Dict[str, Any]] = []

    for idx, target in enumerate(targets):
        shard_lines = lines[idx::n]
        shard_ds_name = f"{ds_stem}_shard_{idx + 1}of{n}.jsonl"
        shard_path = DATASETS_DIR / shard_ds_name
        shard_path.write_text("\n".join(shard_lines) + "\n", encoding="utf-8")

        shard_adapter = f"{base_adapter}_shard{idx + 1}of{n}"
        shard_params = dict(params, dataset=shard_ds_name, adapter_name=shard_adapter)

        if target["kind"] == "local":
            if not local_start_callback:
                raise RuntimeError("Lokaler Start-Callback nicht verfügbar.")
            local_start_callback(shard_params)
            shards_results.append(
                {
                    "worker_id": "local",
                    "worker_name": target["name"],
                    "adapter_name": shard_adapter,
                    "dataset": shard_ds_name,
                    "rows": len(shard_lines),
                }
            )
        else:
            start_remote_training(target["id"], shard_params)
            shards_results.append(
                {
                    "worker_id": target["id"],
                    "worker_name": target["name"],
                    "adapter_name": shard_adapter,
                    "dataset": shard_ds_name,
                    "rows": len(shard_lines),
                }
            )

    job_record = {
        "job_id": uuid.uuid4().hex[:10],
        "base_adapter": base_adapter,
        "model_id": params.get("model_id", ""),
        "source_dataset": dataset_name,
        "total_rows": len(lines),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "shards": shards_results,
    }
    jobs = list_cluster_jobs()
    jobs.insert(0, job_record)
    state_db.set_value(_CLUSTER_JOBS_KEY, jobs[:10])
    return {"ok": True, "job": job_record, "skipped_nodes": skipped_nodes}


def merge_cluster_shards(
    output_adapter_name: str,
    shards: List[Dict[str, str]],
) -> Dict[str, Any]:
    """
    Pull finished shard adapters from remote workers (if needed) and combine them
    via Federated LoRA Averaging (linear weight soup) into one unified LoRA adapter.
    """
    import torch
    from safetensors.torch import load_file, save_file

    if len(shards) < 2:
        raise ValueError("Mindestens 2 Shard-Adapter zum Zusammenführen nötig.")

    safe_out = re.sub(r"[^a-zA-Z0-9_\-]", "_", (output_adapter_name or "").strip()).strip("_")
    if not safe_out:
        raise ValueError("Bitte einen gültigen Ziel-Adapternamen angeben.")

    local_dirs: List[Path] = []
    for sh in shards:
        wid = str(sh.get("worker_id") or "local")
        aname = Path(str(sh.get("adapter_name") or "")).name
        if not aname:
            continue
        adir = (ADAPTERS_DIR / aname).resolve()
        if wid != "local" and not (adir / "adapter_model.safetensors").exists():
            pull_remote_adapter(wid, aname)
        if not (adir / "adapter_model.safetensors").exists():
            raise FileNotFoundError(
                f"Shard-Adapter '{aname}' ist noch nicht fertig oder nicht vorhanden (adapter_model.safetensors fehlt)."
            )
        local_dirs.append(adir)

    if len(local_dirs) < 2:
        raise ValueError("Zu wenige gültige Shard-Adapter gefunden.")

    # Average LoRA weights in float32 for numerical stability, then cast back to original dtype
    accum: Dict[str, torch.Tensor] = {}
    orig_dtypes: Dict[str, torch.dtype] = {}
    for adir in local_dirs:
        sd = load_file(str(adir / "adapter_model.safetensors"), device="cpu")
        for k, tensor in sd.items():
            if k not in accum:
                accum[k] = tensor.to(torch.float32)
                orig_dtypes[k] = tensor.dtype
            else:
                if accum[k].shape != tensor.shape:
                    raise ValueError(
                        f"Inkompatible LoRA-Form bei Tensor '{k}' ({accum[k].shape} vs. {tensor.shape}). "
                        "Alle Shards müssen dasselbe Basismodell und denselben LoRA-Rank nutzen."
                    )
                accum[k] += tensor.to(torch.float32)

    n = float(len(local_dirs))
    merged_sd = {k: (v / n).to(orig_dtypes[k]) for k, v in accum.items()}

    out_dir = (ADAPTERS_DIR / safe_out).resolve()
    if out_dir.parent != ADAPTERS_DIR.resolve():
        raise ValueError("Ungültiger Zielpfad.")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy config & tokenizer files from first shard
    first_dir = local_dirs[0]
    for f in first_dir.iterdir():
        if f.is_file() and f.name not in {"adapter_model.safetensors", "training_meta.json", "training_checkpoint_config.json"}:
            shutil.copy2(f, out_dir / f.name)

    save_file(merged_sd, str(out_dir / "adapter_model.safetensors"))

    first_meta: Dict[str, Any] = {}
    if (first_dir / "training_meta.json").exists():
        try:
            first_meta = json.loads((first_dir / "training_meta.json").read_text(encoding="utf-8"))
        except Exception:
            first_meta = {}

    merged_meta = {
        "adapter_name": safe_out,
        "base_model": first_meta.get("base_model", ""),
        "quantization": first_meta.get("quantization", "4bit_nf4"),
        "dataset": f"Cluster-Merge ({len(local_dirs)} Shards)",
        "epochs": first_meta.get("epochs"),
        "learning_rate": first_meta.get("learning_rate"),
        "lora_r": first_meta.get("lora_r"),
        "lora_alpha": first_meta.get("lora_alpha"),
        "final_loss": first_meta.get("final_loss"),
        "merged_from": [d.name for d in local_dirs],
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    (out_dir / "training_meta.json").write_text(
        json.dumps(merged_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"ok": True, "adapter_name": safe_out, "path": str(out_dir), "merged_shards": [d.name for d in local_dirs]}
