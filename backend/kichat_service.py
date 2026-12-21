"""
KI-Chat-Kit Integration Service (v1.4+) for KI Trainings-Studio.

Follows the official ki-chat-kit integration contract ("einbinden, nicht nachbauen"):
- Starts the embedded `ki-chat-kit` Python server (libs/ki-chat-kit/python) with
  Studio environment & prompts (ki/umgebungen/studio.json) and live read-only host tools.
- Provider selection, model catalog, API session keys, custom connections & connection tests
  are managed directly inside ki-chat-kit's native Settings UI (v1.4.0).
- The Studio only stores host-specific UI/safety settings (enabled, position, area visibility,
  and automatic VRAM-protection guard that pauses local Ollama / LM Studio chat while LOCAL
  training runs, while keeping it active for remote GPU-node training or cloud providers).
"""

from __future__ import annotations

import sys
import threading
from typing import Any, Dict, List

from .config import AVAILABLE_MODELS, PROJECT_ROOT, TRAINING_ROOT
from .dataset_manager import list_datasets
from .gpu_monitor import get_gpu_status
from .model_hub import list_local_models
from .remote_workers import list_cluster_jobs, list_workers_with_status
from .state_db import state_db
from .trainer_service import list_adapters, trainer_service
from .vision_service import vision_trainer
from .vlm_service import vlm_trainer

_SETTINGS_KEY = "kichat_assistant_settings"
_LOCAL_GPU_LLM_PROVIDERS = {"ollama", "lmstudio"}

DEFAULT_ASSISTANT_SETTINGS: Dict[str, Any] = {
    "enabled": True,
    "language": "auto",
    "theme": "dark",
    "position": "bottom-right",  # bottom-right | bottom-left
    "show_in_all_areas": True,
    "disable_local_llm_during_local_training": True,
}

_SETTING_EXPLANATIONS: Dict[str, str] = {
    "quantization": "4-Bit NF4 QLoRA spart ~70 % VRAM bei nahezu voller Qualität (ideal für 12–24 GB GPUs). 8-Bit oder BF16 benötigen deutlich mehr VRAM.",
    "lora_r": "LoRA Rank (r) bestimmt die Kapazität des Adapters. 16 ist der beste Allround-Wert; 8 spart VRAM bei 12B+ Modellen; 32 für sehr große Fachdatensätze.",
    "lora_alpha": "Skalierungsfaktor für die LoRA-Gewichte. Best Practice ist meist lora_alpha = 2 × lora_r (z. B. r=16, alpha=32).",
    "learning_rate": "Lernrate für QLoRA: 2e-4 (0.0002) ist Standard für 3B–9B Modelle; bei 12B+ oder sehr kleinen Datensätzen lieber 1e-4 wählen.",
    "epochs": "Anzahl vollständiger Durchläufe über den Datensatz. 2–3 Epochen sind Standard; zu viele Epochen führen zu Overfitting.",
    "batch_size": "Anzahl Beispiele pro GPU-Schritt. Bei 12–16 GB VRAM meist 1 (mit Gradient Accumulation 8 ergibt das effektiv Batch Size 8).",
    "grad_accum": "Gradient Accumulation sammelt Gradienten über N Schritte, bevor Gewichte aktualisiert werden – simuliert größere Batch-Sizes ohne mehr VRAM.",
    "max_length": "Maximale Token-Länge pro Trainingsbeispiel. 768 ist optimal für 16 GB VRAM; 512 spart VRAM, 1024–2048 für lange Code-/Dokument-Kontexte.",
    "gradient_checkpointing": "Spart massiv VRAM während des Backpropagations-Schritts auf Kosten von ~15–20 % Rechenzeit. Für lokales QLoRA fast immer aktiv lassen.",
    "gguf": "llama.cpp erzeugt zuerst eine Basis-GGUF (Q8_0 oder BF16) und quantisiert diese optional für Ollama/LM Studio auf Q4_K_M (beste 4-Bit-Qualität) oder Q4_0.",
    "openvino": "Exportiert das Modell als OpenVINO IR (INT4 symmetrisch empfohlen) für Intel Core Ultra NPU, iGPU oder CPU via OpenVINO Model Server (OVMS).",
    "mlx": "Apple Silicon (M1–M4) natives Format für schnelles lokales Ausführen auf macOS mit mlx-lm.",
}


class KiChatAssistantService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started = False
        self._url: str = ""
        self._popup_url: str = ""
        self._native_url: str = ""
        self._kit_version: str = ""
        self._error: str = ""
        self._kit: Any = None
        self._active_context: Dict[str, Any] = {"tab": "sources"}

    def get_settings(self) -> Dict[str, Any]:
        raw = state_db.get_value(_SETTINGS_KEY, {})
        merged = dict(DEFAULT_ASSISTANT_SETTINGS)
        if isinstance(raw, dict):
            for k in DEFAULT_ASSISTANT_SETTINGS:
                if k in raw:
                    merged[k] = raw[k]
        return merged

    def save_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        cur = self.get_settings()
        for k in DEFAULT_ASSISTANT_SETTINGS:
            if k in patch:
                cur[k] = patch[k]
        state_db.set_value(_SETTINGS_KEY, cur)
        self._sync_host_prefs_to_kit(cur)
        return cur

    def set_context(self, ctx: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(ctx, dict):
            self._active_context.update(ctx)
        return dict(self._active_context)

    def _sync_host_prefs_to_kit(self, cfg: Dict[str, Any]) -> None:
        """Sync only environment/theme/language to the kit; never overwrite provider/model/endpoints."""
        if self._kit is None:
            return
        try:
            kit_patch: Dict[str, Any] = {
                "environment": "ki-trainings-studio",
                "theme": cfg.get("theme") or "dark",
            }
            lang = str(cfg.get("language") or "auto").lower()
            if lang in {"de", "en", "fr", "auto"}:
                kit_patch["language"] = lang
            self._kit.update_settings(kit_patch)
        except Exception:
            pass

    def _build_studio_tools(self, ToolCls: Any) -> List[Any]:
        def tool_hardware(_args: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            gpu = get_gpu_status()
            workers = []
            try:
                for w in list_workers_with_status():
                    workers.append(
                        {
                            "name": w.get("name"),
                            "server_type": w.get("server_type"),
                            "online": w.get("online"),
                            "gpu": w.get("gpu_name") or (w.get("gpu") or {}).get("name"),
                            "vram_total_gb": w.get("vram_total_gb"),
                        }
                    )
            except Exception:
                pass
            return {
                "local_gpu": gpu,
                "remote_workers": workers,
                "active_ui_context": self._active_context,
            }

        def tool_training(_args: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            return {
                "llm_training": trainer_service.get_status(),
                "vlm_training": vlm_trainer.get_status(),
                "vision_training": vision_trainer.get_status(),
                "cluster_jobs": list_cluster_jobs()[:5],
                "active_ui_context": self._active_context,
            }

        def tool_models_datasets(_args: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            local_models = [
                {"repo_id": m.get("repo_id"), "size_gb": m.get("size_gb")}
                for m in list_local_models()[:30]
            ]
            datasets = [
                {"name": d.get("name"), "entries": d.get("entries"), "size_kb": d.get("size_kb")}
                for d in list_datasets()[:30]
            ]
            adapters = [
                {"name": a.get("name"), "base_model": a.get("base_model"), "dataset": a.get("dataset")}
                for a in list_adapters()[:30]
            ]
            recommended = [
                {"id": m.get("id"), "label": m.get("label"), "vram_hint": m.get("vram_hint")}
                for m in AVAILABLE_MODELS
            ]
            return {
                "local_cached_models": local_models,
                "recommended_catalog": recommended,
                "datasets": datasets,
                "adapters": adapters,
            }

        def tool_explain_setting(args: Dict[str, Any], _ctx: Any) -> Dict[str, Any]:
            key = str((args or {}).get("setting") or "").strip().lower()
            if key in _SETTING_EXPLANATIONS:
                return {"setting": key, "explanation": _SETTING_EXPLANATIONS[key]}
            matches = {k: v for k, v in _SETTING_EXPLANATIONS.items() if key in k or key in v.lower()}
            return {
                "setting": key,
                "matches": matches if matches else _SETTING_EXPLANATIONS,
            }

        return [
            ToolCls(
                "studio_hardware_status",
                "Liefert die aktuelle lokale GPU/VRAM/CPU/RAM-Auslastung, verbundene Remote-GPU-Nodes und den aktiven Studio-Bereich.",
                {"type": "object", "properties": {}},
                tool_hardware,
            ),
            ToolCls(
                "studio_training_status",
                "Liefert den aktuellen Status von lokalem Text-LLM-, VLM-, Vision-Training sowie Remote-Cluster-Jobs.",
                {"type": "object", "properties": {}},
                tool_training,
            ),
            ToolCls(
                "studio_models_and_datasets",
                "Listet alle lokal im Cache vorhandenen Modelle, empfohlene Basismodelle, verfügbare .jsonl-Datensätze und trainierte LoRA-Adapter.",
                {"type": "object", "properties": {}},
                tool_models_datasets,
            ),
            ToolCls(
                "studio_explain_setting",
                "Erklärt eine Trainings-, QLoRA- oder Export-Einstellung (z. B. lora_r, lora_alpha, learning_rate, quantization, gguf, openvino, mlx).",
                {
                    "type": "object",
                    "properties": {
                        "setting": {
                            "type": "string",
                            "description": "Name der Einstellung (z. B. lora_r, quantization, max_length, gguf, openvino)",
                        }
                    },
                },
                tool_explain_setting,
            ),
        ]

    def ensure_started(self) -> None:
        with self._lock:
            if self._started and self._url:
                return
            kit_dir = PROJECT_ROOT / "libs" / "ki-chat-kit"
            py_dir = kit_dir / "python"
            if not (py_dir / "kichat" / "__init__.py").exists():
                self._error = "ki-chat-kit nicht gefunden unter libs/ki-chat-kit."
                return
            if str(py_dir) not in sys.path:
                sys.path.insert(0, str(py_dir))
            try:
                import kichat  # type: ignore
                from kichat.engine import VERSION as KIT_VERSION  # type: ignore

                env_dir = PROJECT_ROOT / "ki" / "umgebungen"
                data_dir = TRAINING_ROOT / "kichat_data"
                data_dir.mkdir(parents=True, exist_ok=True)
                tools = self._build_studio_tools(kichat.Tool)
                url = kichat.start(
                    app_name="ki-trainings-studio",
                    environments_dir=str(env_dir),
                    open_browser=False,
                    port=0,
                    data_dir=str(data_dir),
                    kit_dir=str(kit_dir),
                    tools=tools,
                )
                self._url = url
                self._popup_url = kichat.view_url(url, "popup")
                self._native_url = kichat.view_url(url, "native")
                self._kit_version = str(KIT_VERSION)
                self._kit = getattr(kichat.start, "kit", None)
                self._started = True
                self._error = ""
                self._sync_host_prefs_to_kit(self.get_settings())
            except Exception as exc:
                self._error = f"ki-chat-kit konnte nicht gestartet werden: {exc}"

    def _is_local_training_active(self) -> bool:
        active_states = {"loading", "training", "saving"}
        for svc in (trainer_service, vlm_trainer, vision_trainer):
            try:
                if (svc.get_status() or {}).get("status") in active_states:
                    return True
            except Exception:
                pass
        return False

    def _is_remote_training_active(self) -> bool:
        try:
            for cj in list_cluster_jobs()[:5]:
                if cj.get("status") in {"running", "training", "loading"}:
                    return True
        except Exception:
            pass
        return False

    def _live_kit_provider_info(self) -> Dict[str, Any]:
        """Read active provider, model & local-VRAM flag directly from ki-chat-kit 1.4."""
        info: Dict[str, Any] = {
            "provider": "ollama",
            "label": "Ollama",
            "model": "",
            "is_local_gpu_llm": True,
        }
        if self._kit is None:
            return info
        try:
            ks = self._kit.store.settings()
            pid = str(ks.get("provider") or "ollama").strip()
            p = self._kit.provider(pid)
            endpoint = str(p.get("endpoint") or "").lower()
            proto = str(p.get("protocol") or "").lower()
            lbl = p.get("label")
            if isinstance(lbl, dict):
                lbl_str = lbl.get("de") or lbl.get("en") or pid
            else:
                lbl_str = str(lbl or pid)

            # Local GPU LLMs that compete for local VRAM: Ollama, LM Studio, or custom localhost LLM ports
            # (CLI harnesses like claude/codex/gemini-cli run via cloud APIs and do NOT consume local VRAM)
            is_local_gpu = pid.lower() in _LOCAL_GPU_LLM_PROVIDERS
            if not is_local_gpu and proto in {"openai-compatible", "ollama"} and endpoint:
                if any(h in endpoint for h in ("127.0.0.1:11434", "localhost:11434", "127.0.0.1:1234", "localhost:1234")):
                    is_local_gpu = True

            info.update(
                {
                    "provider": pid,
                    "label": lbl_str,
                    "model": str(p.get("model") or ""),
                    "is_local_gpu_llm": is_local_gpu,
                }
            )
        except Exception:
            pass
        return info

    def get_status(self) -> Dict[str, Any]:
        cfg = self.get_settings()
        if cfg.get("enabled") and not self._started:
            self.ensure_started()

        local_training = self._is_local_training_active()
        remote_training = self._is_remote_training_active()
        live = self._live_kit_provider_info()
        effective_provider = live["provider"]
        is_local_llm = bool(live["is_local_gpu_llm"])

        blocked = bool(
            cfg.get("enabled")
            and cfg.get("disable_local_llm_during_local_training", True)
            and local_training
            and is_local_llm
        )
        block_reason = ""
        if blocked:
            block_reason = (
                f"Lokales Training aktiv – KI-Assistent ({live['label']}) wurde zum Schutz "
                f"des lokalen VRAMs automatisch pausiert. Bei Training auf Remote GPU-Nodes oder mit Cloud-APIs bleibt der Chat aktiv."
            )

        embed_script_url = ""
        if self._url:
            origin = self._url.split("?")[0].rstrip("/")
            embed_script_url = f"{origin}/embed.js"

        return {
            "enabled": bool(cfg.get("enabled")),
            "running": bool(self._started and self._url),
            "kit_version": self._kit_version,
            "url": self._url,
            "popup_url": self._popup_url,
            "native_url": self._native_url,
            "embed_script_url": embed_script_url,
            "error": self._error,
            "effective_provider": effective_provider,
            "effective_provider_label": live["label"],
            "effective_model": live["model"],
            "is_local_llm": is_local_llm,
            "local_training_active": local_training,
            "remote_training_active": remote_training,
            "blocked_by_local_training": blocked,
            "block_reason": block_reason,
            "active_for_ui": bool(cfg.get("enabled") and self._started and self._url and not blocked),
            "settings": cfg,
        }


kichat_service = KiChatAssistantService()
