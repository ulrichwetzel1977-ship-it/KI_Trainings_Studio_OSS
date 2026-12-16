import fnmatch
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from huggingface_hub import HfApi, hf_hub_download, scan_cache_dir

OFFICIAL_ORGS: Dict[str, str] = {
    "google": "Google (Gemma)",
    "Qwen": "Alibaba (Qwen)",
    "nvidia": "NVIDIA (Nemotron)",
    "meta-llama": "Meta (Llama)",
    "mistralai": "Mistral AI",
    "deepseek-ai": "DeepSeek",
    "microsoft": "Microsoft (Phi)",
    "HuggingFaceTB": "HuggingFace (SmolLM)",
    "ibm-granite": "IBM (Granite)",
    "CohereLabs": "Cohere (Command)",
}

FLAGSHIP_ALL_ORGS = ["google", "Qwen", "nvidia", "meta-llama", "mistralai"]

# Only keep relevant generative LLM repos (skip pure encoders/vision-only/tiny utilities)
RELEVANT_PIPELINES = {"text-generation", "image-text-to-text", "any-to-any", "conversational", None}

IGNORE_PATTERNS = ["*.msgpack", "*.h5", "original/*", "consolidated*.pth", "*.onnx", "*.tflite"]


def _should_ignore(filename: str) -> bool:
    return any(fnmatch.fnmatch(filename, pat) for pat in IGNORE_PATTERNS)


def _repo_blobs_dir(repo_id: str) -> Path:
    hf_home = Path(
        os.environ.get("HF_HOME")
        or str(Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "KI_Trainings_Studio" / "ai_cache" / "huggingface")
    )
    folder_name = "models--" + repo_id.replace("/", "--")
    return hf_home / "hub" / folder_name / "blobs"


def _measure_repo_bytes(repo_id: str) -> int:
    blobs = _repo_blobs_dir(repo_id)
    if not blobs.exists():
        return 0
    total = 0
    try:
        for f in blobs.iterdir():
            if f.is_file():
                total += f.stat().st_size
    except Exception:
        pass
    return total


def list_local_models() -> List[Dict[str, Any]]:
    """Return all models currently cached locally in HF_HOME."""
    try:
        cache_info = scan_cache_dir()
    except Exception:
        return []

    models: List[Dict[str, Any]] = []
    for repo in sorted(cache_info.repos, key=lambda r: r.size_on_disk, reverse=True):
        if repo.repo_type != "model":
            continue
        org = repo.repo_id.split("/")[0] if "/" in repo.repo_id else ""
        models.append(
            {
                "id": repo.repo_id,
                "org": org,
                "provider": OFFICIAL_ORGS.get(org, org or "Lokal"),
                "size_gb": round(repo.size_on_disk / (1024**3), 2),
                "nb_files": repo.nb_files,
                "last_modified": repo.last_modified_str,
            }
        )
    return models


def delete_local_model(repo_id: str) -> Dict[str, Any]:
    """Delete a model from the local Hugging Face cache to free disk space."""
    cache_info = scan_cache_dir()
    revs = []
    for repo in cache_info.repos:
        if repo.repo_type == "model" and repo.repo_id == repo_id:
            revs.extend([r.commit_hash for r in repo.revisions])
    if not revs:
        raise FileNotFoundError(f"Modell '{repo_id}' nicht im lokalen Cache gefunden.")
    strategy = cache_info.delete_revisions(*revs)
    freed_gb = round(strategy.expected_freed_size / (1024**3), 2)
    strategy.execute()
    return {"ok": True, "repo_id": repo_id, "freed_gb": freed_gb}


def search_official_models(
    org: str = "all", search: str = "", limit: int = 24, sort: str = "featured"
) -> List[Dict[str, Any]]:
    """Query Hugging Face Hub strictly for official Google, Alibaba (Qwen), Mistral, and Meta models."""
    api = HfApi()
    local_map = {m["id"]: m["size_gb"] for m in list_local_models()}

    if org in {"all", ""}:
        if search.strip():
            # When user types a search term (e.g. "deepseek", "phi", "nvidia"), search ALL configured orgs!
            orgs_to_query = list(OFFICIAL_ORGS.keys())
        else:
            orgs_to_query = FLAGSHIP_ALL_ORGS
    else:
        orgs_to_query = [org]
    orgs_to_query = [o for o in orgs_to_query if o in OFFICIAL_ORGS]
    if not orgs_to_query:
        return []

    sort_mode = (sort or "featured").strip().lower()
    per_org_limit = max(8, limit if len(orgs_to_query) == 1 else (limit // len(orgs_to_query)) + 4)
    seen: Dict[str, Dict[str, Any]] = {}

    def _collect(author: str, query: Optional[str], hf_sort: str, max_items: int, is_recent: bool = False) -> None:
        try:
            models_iter = api.list_models(
                author=author,
                search=query or None,
                sort=hf_sort,
                limit=max_items * 3,
            )
            count = 0
            for m in models_iter:
                if count >= max_items:
                    break
                pipe = getattr(m, "pipeline_tag", None)
                if pipe not in RELEVANT_PIPELINES:
                    continue
                repo_id = m.id
                low = repo_id.lower()
                if any(skip in low for skip in ("gguf", "mlx", "onnx", "tflite", "openvino", "/sae-")):
                    continue

                gated_raw = getattr(m, "gated", False)
                is_gated = bool(gated_raw and gated_raw != "false")
                last_mod = getattr(m, "last_modified", None)
                last_mod_str = last_mod.strftime("%Y-%m-%d") if last_mod else ""
                last_mod_ts = last_mod.timestamp() if last_mod else 0.0

                if repo_id not in seen:
                    seen[repo_id] = {
                        "id": repo_id,
                        "org": author,
                        "provider": OFFICIAL_ORGS[author],
                        "downloads": int(getattr(m, "downloads", 0) or 0),
                        "likes": int(getattr(m, "likes", 0) or 0),
                        "gated": is_gated,
                        "pipeline_tag": pipe or "text-generation",
                        "last_modified": last_mod_str,
                        "_ts": last_mod_ts,
                        "_is_recent": is_recent,
                        "downloaded": repo_id in local_map,
                        "local_size_gb": local_map.get(repo_id),
                    }
                elif is_recent:
                    seen[repo_id]["_is_recent"] = True
                count += 1
        except Exception:
            return

    for author in orgs_to_query:
        query = search.strip()
        if author == "google" and not query:
            query = "gemma"
        elif author == "meta-llama" and not query:
            query = "Llama"
        elif author == "nvidia" and not query:
            query = "Nemotron"
        elif author == "microsoft" and not query:
            query = "Phi"

        if sort_mode == "newest":
            _collect(author, query, "lastModified", per_org_limit, is_recent=True)
        elif sort_mode == "likes":
            _collect(author, query, "likes", per_org_limit)
        elif sort_mode == "downloads":
            _collect(author, query, "downloads", per_org_limit)
        else:
            # Featured: combine latest releases (so brand-new models like Qwen4/Gemma4 appear immediately!)
            # with top downloaded models
            recent_quota = max(4, per_org_limit // 2)
            _collect(author, query, "lastModified", recent_quota, is_recent=True)
            _collect(author, query, "downloads", per_org_limit)

    results = list(seen.values())
    if sort_mode == "newest":
        results.sort(key=lambda x: x["_ts"], reverse=True)
    elif sort_mode == "likes":
        results.sort(key=lambda x: x["likes"], reverse=True)
    elif sort_mode == "downloads":
        results.sort(key=lambda x: x["downloads"], reverse=True)
    else:
        # Put newest releases from the last 45 days first (sorted by date/likes), then top downloads
        cutoff_ts = time.time() - 45 * 86400
        results.sort(
            key=lambda x: (
                1 if x["_ts"] >= cutoff_ts else 0,
                x["_ts"] if x["_ts"] >= cutoff_ts else 0.0,
                x["downloads"],
            ),
            reverse=True,
        )

    for item in results:
        item.pop("_ts", None)
        item.pop("_is_recent", None)

    return results[: limit * 2]


class ModelDownloadService:
    """Downloads official Hugging Face models file-by-file via reliable HTTPS with live MB/% progress."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | downloading | completed | stopped | error
            "repo_id": "",
            "current_file": "",
            "files_done": 0,
            "files_total": 0,
            "downloaded_mb": 0.0,
            "total_mb": 0.0,
            "percent": 0.0,
            "message": "",
            "error": None,
            "started_at": None,
            "elapsed_sec": 0.0,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self.state, logs=list(self.state["logs"][-40:]))
            repo_id = st["repo_id"]
            if st["status"] == "downloading" and st["started_at"]:
                st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
                if repo_id:
                    cur_mb = round(_measure_repo_bytes(repo_id) / (1024 * 1024), 1)
                    st["downloaded_mb"] = cur_mb
                    if st["total_mb"] > 0:
                        st["percent"] = min(99.9, round((cur_mb / st["total_mb"]) * 100, 1))
            return st

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._log("Abbruch angefordert – stoppe nach der aktuellen Datei...")
        return self.get_status()

    def start_download(self, repo_id: str) -> Dict[str, Any]:
        repo_id = repo_id.strip()
        org = repo_id.split("/")[0] if "/" in repo_id else ""
        if org not in OFFICIAL_ORGS:
            raise ValueError(
                f"Nur offizielle Modelle von {', '.join(OFFICIAL_ORGS.keys())} sind im Modell-Hub erlaubt."
            )

        with self._lock:
            if self.state["status"] == "downloading":
                raise RuntimeError(f"Es läuft bereits ein Download ({self.state['repo_id']}).")
            self._stop_event.clear()
            self.state = {
                "status": "downloading",
                "repo_id": repo_id,
                "current_file": "",
                "files_done": 0,
                "files_total": 0,
                "downloaded_mb": 0.0,
                "total_mb": 0.0,
                "percent": 0.0,
                "message": f"Ermittle Dateiliste für {repo_id}...",
                "error": None,
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "logs": [],
            }

        self._thread = threading.Thread(target=self._run, args=(repo_id,), daemon=True)
        self._thread.start()
        return self.get_status()

    def _run(self, repo_id: str) -> None:
        try:
            # Force reliable HTTPS downloader (avoids hf_xet stalls on Windows)
            os.environ["HF_HUB_DISABLE_XET"] = "1"
            api = HfApi()
            info = api.model_info(repo_id=repo_id, files_metadata=True)
            siblings = [
                s for s in (info.siblings or []) if not _should_ignore(s.rfilename)
            ]
            # Download small config/tokenizer files first, large safetensors after
            siblings.sort(key=lambda s: getattr(s, "size", 0) or 0)
            total_bytes = sum(getattr(s, "size", 0) or 0 for s in siblings)
            total_mb = round(total_bytes / (1024 * 1024), 1)

            with self._lock:
                self.state["files_total"] = len(siblings)
                self.state["total_mb"] = total_mb

            self._log(
                f"Gefunden: {len(siblings)} Dateien ({round(total_mb / 1024, 2)} GB) für {repo_id}."
            )

            for idx, s in enumerate(siblings, start=1):
                if self._stop_event.is_set():
                    break
                fname = s.rfilename
                fsize_mb = round((getattr(s, "size", 0) or 0) / (1024 * 1024), 1)
                with self._lock:
                    self.state["current_file"] = fname
                self._log(f"({idx}/{len(siblings)}) Lade {fname} ({fsize_mb} MB)...")

                hf_hub_download(repo_id=repo_id, filename=fname)

                with self._lock:
                    self.state["files_done"] = idx

            cur_mb = round(_measure_repo_bytes(repo_id) / (1024 * 1024), 1)
            with self._lock:
                self.state["downloaded_mb"] = cur_mb
                self.state["elapsed_sec"] = round(
                    time.time() - (self.state["started_at"] or time.time()), 1
                )
                if self._stop_event.is_set():
                    self.state["status"] = "stopped"
                    self.state["message"] = "Download abgebrochen."
                else:
                    self.state["status"] = "completed"
                    self.state["percent"] = 100.0
                    self.state["current_file"] = ""
                    self.state["message"] = f"Download abgeschlossen ({round(cur_mb / 1024, 2)} GB)."
            if not self._stop_event.is_set():
                self._log(f"Fertig! {repo_id} ist vollständig lokal gespeichert.")
        except Exception as e:
            err_msg = str(e)
            if "401" in err_msg or "403" in err_msg or "gated" in err_msg.lower():
                err_msg = (
                    f"Zugriff verweigert (Gated Model). Bitte zuerst auf https://huggingface.co/{repo_id} "
                    f"die Lizenz akzeptieren und deinen HF-Token speichern. ({err_msg})"
                )
            self._log(f"Fehler: {err_msg}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = err_msg


model_downloader = ModelDownloadService()
