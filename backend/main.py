from contextlib import asynccontextmanager
import ctypes
from datetime import datetime
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from .colab_export import export_colab_notebook_file
from .config import (
    ADAPTERS_DIR,
    APP_VERSION,
    AVAILABLE_MODELS,
    DATASETS_DIR,
    DEFAULT_OBSIDIAN_VAULT,
    EXPORTS_DIR,
    LOCALES_DIR,
    TRAINING_ROOT,
    VISION_ARCHITECTURES,
    VISION_DATASETS_DIR,
    VLM_MODELS,
)
from .dataset_manager import (
    add_entry,
    delete_dataset,
    delete_entry,
    list_datasets,
    merge_datasets,
    query_dataset,
    read_dataset,
    update_entry,
)
from .export_service import delete_export, export_service, list_exports
from .external_synthesizer import detect_cli_providers, list_ollama_models
from .gpu_monitor import free_cuda_memory, get_gpu_status
from .inference_service import inference_service
from .kichat_service import kichat_service
from .model_hub import (
    delete_local_model,
    list_local_models,
    model_downloader,
    search_official_models,
)
from .obsidian_okf import obsidian_generator, scan_vault
from .remote_workers import (
    add_worker,
    build_adapter_zip_bytes,
    check_all_nodes_compatibility,
    control_remote_training,
    delete_worker,
    get_compute_settings,
    get_local_worker_token,
    get_remote_vlm_status,
    list_cluster_jobs,
    list_workers_with_status,
    merge_cluster_shards,
    pull_remote_adapter,
    pull_remote_vlm_adapter,
    save_compute_settings,
    start_cluster_sharded_training,
    start_remote_training,
    start_remote_vlm_training,
    stop_remote_vlm_training,
    test_worker_connection,
    update_worker,
)
from .topic_researcher import (
    clear_topic_checkpoint,
    delete_custom_mix,
    delete_custom_task_type,
    get_task_mixes_and_types,
    plan_subtopics,
    read_local_document_preview,
    save_custom_mix,
    save_custom_task_type,
    scan_local_documents,
    topic_research_generator,
)
from .setup_service import get_current_settings, run_diagnostics, setup_service
from .state_db import state_db
from .trainer_service import (
    delete_adapter,
    delete_resumable_checkpoint,
    list_adapters,
    list_resumable_checkpoints,
    trainer_service,
)
from .translator_service import translator_service
from .usage_tracker import clear_checkpoint, usage_tracker
from .use_cases import (
    TRAINING_TYPES,
    create_use_case,
    delete_use_case,
    get_use_case,
    list_use_cases,
)
from .vision_service import (
    create_demo_dataset,
    delete_vision_model,
    export_vision_onnx,
    list_vision_models,
    predict_image,
    scan_image_folder,
    vision_trainer,
)
from .vlm_report_importer import report_importer
from .vlm_service import (
    delete_vlm_adapter,
    delete_vlm_annotation,
    list_vlm_adapters,
    list_vlm_annotations,
    list_vlm_cases,
    save_vlm_annotation,
    scan_vlm_photos,
    vlm_inference,
    vlm_trainer,
)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    _start_sleep_watcher()
    yield


app = FastAPI(title="KI Trainings-Studio · ML-Worker", version=APP_VERSION, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1"}
_LAN_ALLOWED_PATHS = {
    "/api/monitor/status",
}
_WORKER_TOKEN_PREFIXES = (
    "/api/worker/",
    "/api/training/",
    "/api/monitor/status",
    "/api/gpu",
    "/api/adapters",
)


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


@app.middleware("http")
async def lan_readonly_guard(request: Request, call_next):
    """Allow full Studio access from localhost; restrict LAN devices to read-only /status unless valid X-Worker-Token is provided."""
    client_host = request.client.host if request.client else "127.0.0.1"
    if client_host not in _LOCAL_HOSTS:
        path = request.url.path
        expected_tok = get_local_worker_token()
        provided_tok = (request.headers.get("X-Worker-Token") or "").strip()
        if expected_tok and provided_tok == expected_tok and path.startswith(_WORKER_TOKEN_PREFIXES):
            return await call_next(request)
        if request.method == "GET" and path in {"", "/"}:
            return RedirectResponse(url="/status", status_code=302)
        if request.method == "POST" and path == "/api/monitor/sleep-control":
            return await call_next(request)
        if request.method != "GET" or path not in _LAN_ALLOWED_PATHS:
            return JSONResponse(
                status_code=403,
                content={
                    "detail": "LAN-Zugriff ist auf die Nur-Lese-Statusseite (/status) beschränkt (für GPU-Worker bitte KI_WORKER_TOKEN setzen)."
                },
            )
    return await call_next(request)


# --- Pydantic Request Schemas ---
class FolderPickRequest(BaseModel):
    initial_dir: Optional[str] = None


class HfTokenRequest(BaseModel):
    token: str


class ModelDownloadRequest(BaseModel):
    repo_id: str


class ObsidianScanRequest(BaseModel):
    vault_path: str = Field(default=str(DEFAULT_OBSIDIAN_VAULT))


class ObsidianGenerateRequest(BaseModel):
    vault_path: str = Field(default=str(DEFAULT_OBSIDIAN_VAULT))
    rel_paths: List[str]
    dataset_name: str = "obsidian_okf.jsonl"
    mode: str = "structure"  # structure | llm | claude_cli | chatgpt | antigravity | ollama
    pairs_per_note: int = 4
    append: bool = False
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    system_prompt: str = ""
    target_language: str = "auto"
    external_api_key: str = ""
    external_model: str = ""
    cli_path: str = ""
    ollama_url: str = ""
    allow_full_budget: bool = False


class UsageResetRequest(BaseModel):
    provider: str


class StateUpdateRequest(BaseModel):
    updates: Dict[str, Any]


class SetupRunRequest(BaseModel):
    training_root: str
    venv_dir: str
    hf_home: str
    torch_home: str
    pip_cache_dir: str
    obsidian_vault: str
    gpu_target: str = "cuda_cu124"
    hf_token: str = ""
    setup_venv: bool = False
    install_pytorch: bool = False
    install_hf_stack: bool = False
    install_gguf_converter: bool = False


class ObsidianResumeRequest(BaseModel):
    """Fortsetzen ab Checkpoint. Alle Felder optional: nur gesetzte Werte überschreiben den gemerkten Anbieter."""

    external_api_key: str = ""
    mode: Optional[str] = None
    external_model: Optional[str] = None
    cli_path: Optional[str] = None
    ollama_url: Optional[str] = None
    model_id: Optional[str] = None


class ObsidianSwitchRequest(BaseModel):
    """Anbieter/Modell eines laufenden Jobs wechseln (gilt ab der nächsten Notiz)."""

    mode: str
    external_api_key: str = ""
    external_model: Optional[str] = None
    cli_path: Optional[str] = None
    ollama_url: Optional[str] = None
    model_id: Optional[str] = None


class TopicPlanRequest(BaseModel):
    topic: str
    goal: str = ""
    subtopic_count: int = 12
    mode: str = "ollama"
    target_language: str = "de_en_code"
    use_web_research: bool = True
    use_local_docs: bool = False
    docs_path: str = ""
    external_api_key: str = ""
    external_model: str = ""
    cli_path: str = ""
    ollama_url: str = ""


class TopicGenerateRequest(BaseModel):
    topic: str
    goal: str = ""
    subtopics: List[Dict[str, str]]
    dataset_name: str = "themen_trainingsdaten.jsonl"
    mode: str = "ollama"
    pairs_per_subtopic: int = 8
    append: bool = True
    target_language: str = "de_en_code"
    task_types: List[str] = Field(
        default_factory=lambda: [
            "fachantwort",
            "fach_recherche",
            "fallstudie_praxis",
            "best_practice",
        ]
    )
    use_web_research: bool = True
    use_local_docs: bool = False
    docs_path: str = ""
    custom_mix_instructions: str = ""
    system_prompt: str = ""
    external_api_key: str = ""
    external_model: str = ""
    cli_path: str = ""
    ollama_url: str = ""


class CustomMixRequest(BaseModel):
    name: str
    task_types: List[str]
    description: str = ""
    default_system_prompt: str = ""
    custom_instructions: str = ""
    mix_id: str = ""


class CustomTaskTypeRequest(BaseModel):
    label: str
    prompt: str = ""
    category: str = "custom"
    type_id: str = ""


class ScanDocsRequest(BaseModel):
    docs_path: str


class MergeDatasetsRequest(BaseModel):
    source_names: List[str]
    target_name: str
    deduplicate: bool = True
    shuffle: bool = True
    overwrite: bool = True
    keep_source_meta: bool = True


class TopicSwitchOrResumeRequest(BaseModel):
    mode: Optional[str] = None
    external_api_key: str = ""
    external_model: Optional[str] = None
    cli_path: Optional[str] = None
    ollama_url: Optional[str] = None


class TranslateDatasetRequest(BaseModel):
    target_languages: List[str]
    target_dataset: str
    append: bool = False
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"


class DatasetEntryRequest(BaseModel):
    user: str
    assistant: str
    system: str = ""


class TrainingStartRequest(BaseModel):
    model_id: str = "google/gemma-4-E4B-it"
    dataset: str = "daten.jsonl"
    adapter_name: str = "mein_lora_v1"
    quantization: str = "4bit_nf4"  # 4bit_nf4 | 4bit_fp4 | 8bit | none_bf16
    epochs: int = 2
    batch_size: int = 1
    grad_accum: int = 8
    learning_rate: float = 2e-4
    lora_r: int = 16
    lora_alpha: int = 32
    gradient_checkpointing: bool = True
    max_length: int = 768
    checkpoint_steps: int = 100
    forward_hf_token: bool = False
    hf_token: Optional[str] = None


class TrainingResumeRequest(BaseModel):
    adapter_name: str


class WorkerCreateRequest(BaseModel):
    name: str
    url: str = ""
    api_token: str = ""
    server_type: str = "studio_gpu"  # studio_gpu | ollama | lm_studio | openai | anthropic | gemini
    default_model: str = ""


class WorkerControlRequest(BaseModel):
    adapter_name: str = ""


class SleepControlRequest(BaseModel):
    action: str  # arm | disarm | sleep_now


class ComputeSettingsRequest(BaseModel):
    compute_mode: str = "local"  # local | remote_only
    default_worker_id: str = ""


class ClusterTrainRequest(TrainingStartRequest):
    worker_ids: List[str] = Field(default_factory=list)
    include_local: bool = False


class MergeShardsRequest(BaseModel):
    output_adapter_name: str
    shards: List[Dict[str, str]]


class ChatRequest(BaseModel):
    base_model: str = "Qwen/Qwen2.5-3B-Instruct"
    adapter_path: Optional[str] = None
    messages: List[Dict[str, str]]
    compare_base: bool = False
    max_new_tokens: int = 300
    temperature: float = 0.3


class ExportGgufRequest(BaseModel):
    adapter_path: str
    adapter_name: str
    base_model: str
    export_name: str = ""
    ollama_model: str = ""
    export_format: str = "gguf"  # gguf | mlx | openvino | both | all
    mlx_bits: int = 4
    openvino_weight_format: str = "int4_sym"  # int4_sym | int8
    gguf_outtype: str = "q8_0"  # q8_0 | bf16 | f16
    ollama_quantize: str = "q4_K_M"
    auto_ollama_import: bool = True
    cleanup_merged: bool = True
    system_prompt: str = ""
    temperature: float = 0.3


class OpenFolderRequest(BaseModel):
    path: str


class VisionScanRequest(BaseModel):
    folder_path: str


class VisionTrainRequest(BaseModel):
    folder_path: str
    model_name: str = "vision_classifier_v1"
    arch: str = "resnet18"
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 3e-4
    img_size: int = 224
    val_split: float = 0.2
    augment: bool = True
    freeze_backbone: bool = False


class UseCaseCreateRequest(BaseModel):
    name: str
    icon: str = "🎯"
    training_type: str = "vlm_multimodal"
    description: str = ""
    recommended_model: str = "google/gemma-4-E2B-it"
    system_prompt: str = ""
    default_prompt: str = ""
    response_template: str = ""


class VlmScanRequest(BaseModel):
    folder_path: str
    use_case_id: str = "bootsschaden_gutachter"


class VlmAnnotationRequest(BaseModel):
    use_case_id: str
    image_path: str
    user_prompt: str
    assistant: str
    system_prompt: str = ""
    case_id: str = ""
    case_title: str = ""
    structured_fields: Dict[str, str] = Field(default_factory=dict)
    source_report: str = ""


class VlmReportImportRequest(BaseModel):
    use_case_id: str = "bootsschaden_gutachter"
    case_id: str = ""
    case_title: str = ""
    report_path: str
    photo_folder: str = ""
    extract_embedded_images: bool = True
    also_create_text_dataset: bool = True
    use_llm_refine: bool = False
    llm_endpoint: str = "http://127.0.0.1:11434/v1"
    llm_model: str = "qwen3:8b"
    llm_api_key: str = ""
    system_prompt: str = ""
    user_prompt: str = ""


class VlmFollowupRequest(BaseModel):
    base_model: str
    adapter_path: str = ""
    report_context: str
    history: List[Dict[str, str]] = Field(default_factory=list)
    question: str
    system_prompt: str = ""


class VlmDraftRequest(BaseModel):
    use_case_id: str
    image_path: str
    base_model: str = "google/gemma-4-E2B-it"
    user_prompt: str = ""
    system_prompt: str = ""
    response_template: str = ""


class VlmTrainRequest(BaseModel):
    use_case_id: str
    model_id: str = "google/gemma-4-E2B-it"
    adapter_name: str = "bootsschaden_vlm_v1"
    quantization: str = "4bit_nf4"
    epochs: int = 3
    grad_accum: int = 4
    learning_rate: float = 1.5e-4
    lora_r: int = 16
    lora_alpha: int = 32
    max_image_size: int = 512
    forward_hf_token: bool = False


# --- System & GPU ---
@app.get("/api/system/info")
def api_system_info() -> Dict[str, Any]:
    hf_logged_in = False
    try:
        from huggingface_hub import get_token

        hf_logged_in = bool(get_token())
    except Exception:
        hf_logged_in = False

    return {
        "training_root": str(TRAINING_ROOT),
        "datasets_dir": str(DATASETS_DIR),
        "adapters_dir": str(ADAPTERS_DIR),
        "default_obsidian_vault": str(DEFAULT_OBSIDIAN_VAULT),
        "default_vision_dir": str(VISION_DATASETS_DIR),
        "available_models": AVAILABLE_MODELS,
        "vision_architectures": VISION_ARCHITECTURES,
        "vlm_models": VLM_MODELS,
        "training_types": TRAINING_TYPES,
        "hf_token_set": hf_logged_in,
        "gpu": get_gpu_status(),
        "inference": inference_service.status(),
        "datasets_count": len(list_datasets()),
        "adapters_count": len(list_adapters()),
        "compute_settings": get_compute_settings(),
    }


@app.post("/api/system/hf-token")
def api_set_hf_token(req: HfTokenRequest) -> Dict[str, Any]:
    token = req.token.strip()
    if not token:
        raise HTTPException(status_code=400, detail="Token darf nicht leer sein.")
    try:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)
        return {"ok": True, "hf_token_set": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Hugging-Face-Token ungültig: {e}")


@app.get("/api/gpu")
def api_gpu() -> Dict[str, Any]:
    return get_gpu_status()


@app.post("/api/gpu/free")
def api_gpu_free() -> Dict[str, Any]:
    inference_service.unload()
    vlm_inference.unload()
    free_cuda_memory()
    return {"ok": True, "gpu": get_gpu_status()}


@app.post("/api/system/pick-folder")
def api_pick_folder(req: FolderPickRequest) -> Dict[str, Any]:
    """Open a native Windows folder picker dialog and return the chosen path."""
    initial = req.initial_dir or str(DEFAULT_OBSIDIAN_VAULT)
    if not Path(initial).exists():
        initial = str(Path.home())

    script = (
        "import sys, tkinter as tk; "
        "from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "path = filedialog.askdirectory(initialdir=sys.argv[1], title='Obsidian Vault / Ordner auswählen'); "
        "root.destroy(); "
        "print(path or '', end='')"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script, initial],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=300,
        )
        chosen = proc.stdout.strip()
        if chosen:
            chosen = str(Path(chosen))
        return {"path": chosen, "cancelled": not bool(chosen)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ordnerdialog konnte nicht geöffnet werden: {e}")


# --- Obsidian OKF ---
@app.post("/api/obsidian/scan")
def api_obsidian_scan(req: ObsidianScanRequest) -> Dict[str, Any]:
    try:
        res = scan_vault(req.vault_path)
        state_db.save_obsidian_scan(res)
        return res
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/obsidian/last-scan")
def api_obsidian_last_scan() -> Dict[str, Any]:
    saved = state_db.load_obsidian_scan()
    return {"has_scan": bool(saved), "scan": saved}


@app.get("/api/state")
def api_get_state() -> Dict[str, Any]:
    return state_db.get_all_kv()


@app.post("/api/state")
def api_save_state(req: StateUpdateRequest) -> Dict[str, Any]:
    for k, v in req.updates.items():
        state_db.set_value(k, v)
    return {"ok": True}


# --- Settings & Automated Base Setup ---
@app.get("/api/settings/diagnostics")
def api_settings_diagnostics() -> Dict[str, Any]:
    return run_diagnostics()


@app.post("/api/settings/run-setup")
def api_settings_run_setup(req: SetupRunRequest) -> Dict[str, Any]:
    try:
        return setup_service.start_setup(req.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/settings/setup-status")
def api_settings_setup_status() -> Dict[str, Any]:
    return setup_service.get_status()


@app.get("/api/obsidian/providers")
def api_obsidian_providers() -> Dict[str, Any]:
    return detect_cli_providers()


@app.get("/api/ollama/models")
def api_ollama_models(base_url: str = "") -> Dict[str, Any]:
    """Listet die auf dem (lokalen) Ollama-Server installierten Modelle inkl. Lade-Status."""
    return list_ollama_models(base_url)


_GENERATOR_MODES = {"structure", "llm", "claude_cli", "chatgpt", "antigravity", "ollama", "lm_studio"}


@app.post("/api/obsidian/generate")
def api_obsidian_generate(req: ObsidianGenerateRequest) -> Dict[str, Any]:
    if not req.rel_paths:
        raise HTTPException(status_code=400, detail="Bitte mindestens eine Notiz auswählen.")
    if req.mode == "llm" and trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden Trainings ist der lokale LLM-Generator pausiert (VRAM-Schutz). Externe Anbieter (Claude/ChatGPT/Gemini/Struktur) funktionieren weiterhin!",
        )
    try:
        return obsidian_generator.start_generation(
            vault_path=req.vault_path,
            rel_paths=req.rel_paths,
            dataset_name=req.dataset_name,
            mode=req.mode,
            pairs_per_note=max(1, min(12, req.pairs_per_note)),
            append=req.append,
            model_id=req.model_id,
            system_prompt=req.system_prompt,
            target_language=req.target_language,
            external_api_key=req.external_api_key,
            external_model=req.external_model,
            cli_path=req.cli_path,
            ollama_url=req.ollama_url,
            allow_full_budget=req.allow_full_budget,
            unload_callback=inference_service.unload,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/obsidian/status")
def api_obsidian_status() -> Dict[str, Any]:
    return obsidian_generator.get_status()


@app.post("/api/obsidian/stop")
def api_obsidian_stop() -> Dict[str, Any]:
    obsidian_generator.stop()
    return obsidian_generator.get_status()


@app.post("/api/obsidian/resume")
def api_obsidian_resume(req: ObsidianResumeRequest) -> Dict[str, Any]:
    if req.mode is not None and req.mode not in _GENERATOR_MODES:
        raise HTTPException(status_code=400, detail=f"Unbekannter Modus: {req.mode}")
    try:
        return obsidian_generator.resume_from_checkpoint(
            overrides={
                "mode": req.mode,
                "external_api_key": req.external_api_key,
                "external_model": req.external_model,
                "cli_path": req.cli_path,
                "ollama_url": req.ollama_url,
                "model_id": req.model_id,
            },
            unload_callback=inference_service.unload,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/obsidian/switch")
def api_obsidian_switch(req: ObsidianSwitchRequest) -> Dict[str, Any]:
    """Wechselt Anbieter/Modell während eines laufenden Jobs – jederzeit möglich, ohne Fortschrittsverlust."""
    if req.mode not in _GENERATOR_MODES:
        raise HTTPException(status_code=400, detail=f"Unbekannter Modus: {req.mode}")
    try:
        return obsidian_generator.switch_provider(
            {
                "mode": req.mode,
                "external_api_key": req.external_api_key,
                "external_model": req.external_model,
                "cli_path": req.cli_path,
                "ollama_url": req.ollama_url,
                "model_id": req.model_id,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.delete("/api/obsidian/checkpoint")
def api_obsidian_clear_checkpoint() -> Dict[str, Any]:
    clear_checkpoint()
    return {"ok": True}


# --- KI-Themen-Recherche (Wissensquellen) ---
@app.get("/api/topic-research/mixes")
def api_topic_research_mixes() -> Dict[str, Any]:
    return get_task_mixes_and_types()


@app.post("/api/topic-research/mixes")
def api_topic_research_save_mix(req: CustomMixRequest) -> Dict[str, Any]:
    try:
        saved = save_custom_mix(
            name=req.name,
            task_types=req.task_types,
            description=req.description,
            default_system_prompt=req.default_system_prompt,
            custom_instructions=req.custom_instructions,
            mix_id=req.mix_id,
        )
        return {"ok": True, "mix": saved, **get_task_mixes_and_types()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/topic-research/mixes/{mix_id}")
def api_topic_research_delete_mix(mix_id: str) -> Dict[str, Any]:
    if not delete_custom_mix(mix_id):
        raise HTTPException(status_code=404, detail="Eigener Aufgabenmix nicht gefunden oder eingebaut.")
    return {"ok": True, **get_task_mixes_and_types()}


@app.post("/api/topic-research/task-types")
def api_topic_research_save_task_type(req: CustomTaskTypeRequest) -> Dict[str, Any]:
    try:
        saved = save_custom_task_type(
            label=req.label,
            prompt=req.prompt,
            category=req.category,
            type_id=req.type_id,
        )
        return {"ok": True, "task_type": saved, **get_task_mixes_and_types()}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/topic-research/task-types/{type_id}")
def api_topic_research_delete_task_type(type_id: str) -> Dict[str, Any]:
    if not delete_custom_task_type(type_id):
        raise HTTPException(status_code=404, detail="Eigener Aufgabentyp nicht gefunden oder eingebaut.")
    return {"ok": True, **get_task_mixes_and_types()}


@app.post("/api/topic-research/scan-docs")
def api_topic_research_scan_docs(req: ScanDocsRequest) -> Dict[str, Any]:
    return scan_local_documents(req.docs_path)


@app.post("/api/topic-research/read-doc")
def api_topic_research_read_doc(req: ScanDocsRequest) -> Dict[str, Any]:
    try:
        return read_local_document_preview(req.docs_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/topic-research/plan")
def api_topic_research_plan(req: TopicPlanRequest) -> Dict[str, Any]:
    if not req.topic.strip():
        raise HTTPException(status_code=400, detail="Bitte ein Thema eingeben.")
    try:
        return plan_subtopics(
            topic=req.topic.strip(),
            goal=req.goal.strip(),
            subtopic_count=req.subtopic_count,
            mode=req.mode,
            target_language=req.target_language,
            use_web_research=req.use_web_research,
            use_local_docs=req.use_local_docs,
            docs_path=req.docs_path,
            external_api_key=req.external_api_key,
            external_model=req.external_model,
            cli_path=req.cli_path,
            ollama_url=req.ollama_url,
        )
    except (ValueError, RuntimeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/topic-research/generate")
def api_topic_research_generate(req: TopicGenerateRequest) -> Dict[str, Any]:
    if not req.topic.strip():
        raise HTTPException(status_code=400, detail="Bitte ein Thema eingeben.")
    try:
        return topic_research_generator.start_generation(
            topic=req.topic.strip(),
            goal=req.goal.strip(),
            subtopics=req.subtopics,
            dataset_name=req.dataset_name,
            mode=req.mode,
            pairs_per_subtopic=req.pairs_per_subtopic,
            append=req.append,
            target_language=req.target_language,
            task_types=req.task_types,
            use_web_research=req.use_web_research,
            use_local_docs=req.use_local_docs,
            docs_path=req.docs_path,
            custom_mix_instructions=req.custom_mix_instructions,
            system_prompt=req.system_prompt,
            external_api_key=req.external_api_key,
            external_model=req.external_model,
            cli_path=req.cli_path,
            ollama_url=req.ollama_url,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/topic-research/status")
def api_topic_research_status() -> Dict[str, Any]:
    return topic_research_generator.get_status()


@app.post("/api/topic-research/stop")
def api_topic_research_stop() -> Dict[str, Any]:
    topic_research_generator.stop()
    return topic_research_generator.get_status()


@app.post("/api/topic-research/switch")
def api_topic_research_switch(req: TopicSwitchOrResumeRequest) -> Dict[str, Any]:
    try:
        return topic_research_generator.switch_provider(
            {
                "mode": req.mode,
                "external_api_key": req.external_api_key,
                "external_model": req.external_model,
                "cli_path": req.cli_path,
                "ollama_url": req.ollama_url,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.post("/api/topic-research/resume")
def api_topic_research_resume(req: TopicSwitchOrResumeRequest) -> Dict[str, Any]:
    try:
        return topic_research_generator.resume_from_checkpoint(
            overrides={
                "mode": req.mode,
                "external_api_key": req.external_api_key,
                "external_model": req.external_model,
                "cli_path": req.cli_path,
                "ollama_url": req.ollama_url,
            }
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.delete("/api/topic-research/checkpoint")
def api_topic_research_clear_checkpoint() -> Dict[str, Any]:
    clear_topic_checkpoint()
    return {"ok": True}


# --- External Provider Token Counter ---
@app.get("/api/usage")
def api_get_usage() -> Dict[str, Any]:
    return usage_tracker.get_all()


@app.post("/api/usage/reset")
def api_usage_reset(req: UsageResetRequest) -> Dict[str, Any]:
    try:
        return usage_tracker.reset_provider(req.provider)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Datasets ---
@app.get("/api/datasets")
def api_list_datasets() -> List[Dict[str, Any]]:
    return list_datasets()


@app.post("/api/datasets/merge")
def api_merge_datasets(req: MergeDatasetsRequest) -> Dict[str, Any]:
    try:
        return merge_datasets(
            source_names=req.source_names,
            target_name=req.target_name,
            deduplicate=req.deduplicate,
            shuffle=req.shuffle,
            overwrite=req.overwrite,
            keep_source_meta=req.keep_source_meta,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/datasets/{name}/query")
def api_query_dataset(
    name: str,
    q: str = "",
    field: str = "all",
    category: str = "",
    subtag: str = "",
    sort: str = "id_asc",
    page: int = 1,
    page_size: int = 25,
) -> Dict[str, Any]:
    try:
        return query_dataset(
            name=name,
            q=q,
            field=field,
            category=category,
            subtag=subtag,
            sort=sort,
            page=page,
            page_size=page_size,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/datasets/{name}")
def api_get_dataset(name: str) -> Dict[str, Any]:
    try:
        rows = read_dataset(name)
        return {"name": name, "count": len(rows), "rows": rows}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/datasets/{name}/entries")
def api_add_entry(name: str, req: DatasetEntryRequest) -> Dict[str, Any]:
    rows = add_entry(name, req.user, req.assistant, req.system)
    return {"ok": True, "name": name, "count": len(rows)}


@app.put("/api/datasets/{name}/entries/{entry_id}")
def api_update_entry(name: str, entry_id: int, req: DatasetEntryRequest) -> Dict[str, Any]:
    try:
        rows = update_entry(name, entry_id, req.user, req.assistant, req.system)
        return {"ok": True, "name": name, "count": len(rows)}
    except (FileNotFoundError, IndexError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/api/datasets/{name}/entries/{entry_id}")
def api_delete_entry(name: str, entry_id: int) -> Dict[str, Any]:
    try:
        rows = delete_entry(name, entry_id)
        return {"ok": True, "name": name, "count": len(rows)}
    except (FileNotFoundError, IndexError) as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/api/datasets/{name}")
def api_delete_dataset(name: str) -> Dict[str, Any]:
    delete_dataset(name)
    return {"ok": True}


# --- AI Dataset Translation ---
@app.post("/api/datasets/{name}/translate")
def api_translate_dataset(name: str, req: TranslateDatasetRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden Trainings ist die KI-Übersetzung pausiert (VRAM-Schutz).",
        )
    try:
        return translator_service.start_translation(
            source_dataset=name,
            target_languages=req.target_languages,
            target_dataset=req.target_dataset,
            append=req.append,
            model_id=req.model_id,
            unload_callback=inference_service.unload,
        )
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/translate/status")
def api_translate_status() -> Dict[str, Any]:
    return translator_service.get_status()


@app.post("/api/translate/stop")
def api_translate_stop() -> Dict[str, Any]:
    return translator_service.stop()


# --- Official Hugging Face Model Hub & Local Cache ---
@app.get("/api/hub/models")
def api_hub_models(
    org: str = "all", search: str = "", limit: int = 24, sort: str = "featured"
) -> List[Dict[str, Any]]:
    try:
        return search_official_models(
            org=org, search=search, limit=max(8, min(60, limit)), sort=sort
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Hugging Face Abfrage fehlgeschlagen: {e}")


@app.get("/api/hub/local")
def api_hub_local() -> List[Dict[str, Any]]:
    return list_local_models()


@app.delete("/api/hub/local/{repo_id:path}")
def api_hub_delete_local(repo_id: str) -> Dict[str, Any]:
    try:
        return delete_local_model(repo_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/hub/download")
def api_hub_download(req: ModelDownloadRequest) -> Dict[str, Any]:
    try:
        return model_downloader.start_download(req.repo_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/api/hub/download/status")
def api_hub_download_status() -> Dict[str, Any]:
    return model_downloader.get_status()


@app.post("/api/hub/download/stop")
def api_hub_download_stop() -> Dict[str, Any]:
    return model_downloader.stop()


# --- Training & Adapters ---
@app.get("/api/adapters")
def api_list_adapters() -> List[Dict[str, Any]]:
    return list_adapters()


@app.delete("/api/adapters/{name}")
def api_delete_adapter(name: str) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden Trainings können keine Adapter gelöscht werden.",
        )
    # Unload inference if this adapter is currently loaded in VRAM
    inf = inference_service.status()
    if inf.get("adapter_path") and Path(inf["adapter_path"]).name == Path(name).name:
        inference_service.unload()
    try:
        return delete_adapter(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/training/start")
def api_training_start(req: TrainingStartRequest) -> Dict[str, Any]:
    try:
        return trainer_service.start_training(
            req.model_dump(), unload_callback=inference_service.unload
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/training/status")
def api_training_status() -> Dict[str, Any]:
    return trainer_service.get_status()


@app.post("/api/training/stop")
def api_training_stop() -> Dict[str, Any]:
    return trainer_service.stop_training()


@app.post("/api/training/pause")
def api_training_pause() -> Dict[str, Any]:
    try:
        return trainer_service.pause_training()
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))


@app.get("/api/training/resumable")
def api_training_resumable() -> List[Dict[str, Any]]:
    return list_resumable_checkpoints()


@app.post("/api/training/resume")
def api_training_resume(req: TrainingResumeRequest) -> Dict[str, Any]:
    try:
        return trainer_service.resume_training(
            req.adapter_name, unload_callback=inference_service.unload
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/training/checkpoints/{adapter_name}")
def api_training_delete_checkpoint(adapter_name: str) -> Dict[str, Any]:
    st = trainer_service.get_status()
    if st["status"] in {"loading", "training", "saving"} and st.get("adapter_name") == Path(adapter_name).name:
        raise HTTPException(
            status_code=409,
            detail="Der Checkpoint des aktuell laufenden Trainings kann nicht gelöscht werden.",
        )
    try:
        return delete_resumable_checkpoint(adapter_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/training/export-colab")
def api_training_export_colab(req: TrainingStartRequest):
    try:
        nb_path = export_colab_notebook_file(req.model_dump())
        return FileResponse(
            str(nb_path),
            media_type="application/x-ipynb+json",
            filename=nb_path.name,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Colab-Export fehlgeschlagen: {e}")


# --- Parallel Multi-GPU / Remote GPU Worker Pool ---
@app.get("/api/workers")
def api_list_workers() -> List[Dict[str, Any]]:
    return list_workers_with_status()


@app.post("/api/workers")
def api_add_worker(req: WorkerCreateRequest) -> Dict[str, Any]:
    try:
        return add_worker(
            req.name,
            req.url,
            req.api_token,
            server_type=req.server_type,
            default_model=req.default_model,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.put("/api/workers/{worker_id}")
def api_update_worker(worker_id: str, req: WorkerCreateRequest) -> Dict[str, Any]:
    try:
        return update_worker(
            worker_id,
            name=req.name,
            url=req.url,
            api_token=req.api_token,
            server_type=req.server_type,
            default_model=req.default_model,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/workers/{worker_id}/test")
def api_test_worker(worker_id: str) -> Dict[str, Any]:
    try:
        return test_worker_connection(worker_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.delete("/api/workers/{worker_id}")
def api_delete_worker(worker_id: str) -> Dict[str, Any]:
    try:
        return delete_worker(worker_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/workers/{worker_id}/train")
def api_worker_start_training(worker_id: str, req: TrainingStartRequest) -> Dict[str, Any]:
    try:
        return start_remote_training(worker_id, req.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/workers/{worker_id}/control/{action}")
def api_worker_control(
    worker_id: str, action: str, req: Optional[WorkerControlRequest] = None
) -> Dict[str, Any]:
    try:
        return control_remote_training(
            worker_id, action, adapter_name=(req.adapter_name if req else "")
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/settings/compute")
def api_get_compute_settings() -> Dict[str, Any]:
    return get_compute_settings()


@app.post("/api/settings/compute")
def api_save_compute_settings(req: ComputeSettingsRequest) -> Dict[str, Any]:
    try:
        return save_compute_settings(req.compute_mode, req.default_worker_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/workers/cluster-jobs")
def api_list_cluster_jobs() -> List[Dict[str, Any]]:
    return list_cluster_jobs()


@app.post("/api/workers/check-compatibility")
def api_workers_check_compatibility(req: TrainingStartRequest) -> Dict[str, Any]:
    local_st = str(trainer_service.get_status().get("status") or "idle")
    return check_all_nodes_compatibility(req.model_dump(), local_training_status=local_st)


@app.post("/api/workers/cluster-train")
def api_cluster_train(req: ClusterTrainRequest) -> Dict[str, Any]:
    payload = req.model_dump()
    worker_ids = payload.pop("worker_ids", [])
    include_local = bool(payload.pop("include_local", False))
    local_st = str(trainer_service.get_status().get("status") or "idle")
    try:
        return start_cluster_sharded_training(
            worker_ids=worker_ids,
            include_local=include_local,
            params=payload,
            local_start_callback=lambda p: trainer_service.start_training(
                p, unload_callback=inference_service.unload
            ),
            local_training_status=local_st,
        )
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/workers/merge-shards")
def api_merge_cluster_shards(req: MergeShardsRequest) -> Dict[str, Any]:
    try:
        return merge_cluster_shards(req.output_adapter_name, req.shards)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Shard-Merge fehlgeschlagen: {e}")


@app.post("/api/workers/{worker_id}/pull-adapter/{adapter_name}")
def api_worker_pull_adapter(worker_id: str, adapter_name: str) -> Dict[str, Any]:
    try:
        return pull_remote_adapter(worker_id, adapter_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/workers/{worker_id}/vlm/train/start")
def api_worker_vlm_train_start(worker_id: str, req: VlmTrainRequest) -> Dict[str, Any]:
    try:
        return start_remote_vlm_training(worker_id, req.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/api/workers/{worker_id}/vlm/train/status")
def api_worker_vlm_train_status(worker_id: str) -> Dict[str, Any]:
    try:
        return get_remote_vlm_status(worker_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/workers/{worker_id}/vlm/train/stop")
def api_worker_vlm_train_stop(worker_id: str) -> Dict[str, Any]:
    try:
        return stop_remote_vlm_training(worker_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.post("/api/workers/{worker_id}/vlm/adapters/{adapter_name}/pull")
def api_worker_pull_vlm_adapter(worker_id: str, adapter_name: str) -> Dict[str, Any]:
    try:
        return pull_remote_vlm_adapter(worker_id, adapter_name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=str(e))


# --- Worker-Host Endpoints (when this PC acts as a remote GPU worker for another Studio) ---
@app.post("/api/worker/upload-dataset")
async def api_worker_upload_dataset(file: UploadFile = File(...)) -> Dict[str, Any]:
    raw_name = Path(file.filename or "remote_dataset.jsonl").name
    if not raw_name.endswith(".jsonl"):
        raw_name += ".jsonl"
    dest = (DATASETS_DIR / raw_name).resolve()
    if dest.parent != DATASETS_DIR.resolve():
        raise HTTPException(status_code=400, detail="Ungültiger Dateiname.")
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    data = await file.read()
    dest.write_bytes(data)
    return {"ok": True, "name": raw_name, "bytes": len(data)}


@app.get("/api/worker/adapters/{adapter_name}/download")
def api_worker_download_adapter(adapter_name: str):
    try:
        payload = build_adapter_zip_bytes(adapter_name)
        return Response(
            content=payload,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{Path(adapter_name).name}.zip"'},
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


# --- GGUF & Ollama Export ---
@app.get("/api/exports")
def api_list_exports() -> List[Dict[str, Any]]:
    return list_exports()


@app.post("/api/exports/start")
def api_start_export(req: ExportGgufRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden Trainings kann kein Export gestartet werden.",
        )
    try:
        return export_service.start_export(
            req.model_dump(), unload_callback=inference_service.unload
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/exports/status")
def api_export_status() -> Dict[str, Any]:
    return export_service.get_status()


@app.delete("/api/exports/{name}")
def api_delete_export(name: str) -> Dict[str, Any]:
    st = export_service.get_status()
    if st["status"] in {"merging", "converting", "importing"} and st.get("export_name") == Path(name).name:
        raise HTTPException(
            status_code=409,
            detail="Dieser Export läuft gerade und kann erst nach Abschluss gelöscht werden.",
        )
    try:
        return delete_export(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except PermissionError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export konnte nicht gelöscht werden: {e}")


@app.post("/api/system/open-folder")
def api_open_folder(req: OpenFolderRequest) -> Dict[str, Any]:
    target = Path(req.path)
    if target.is_file():
        target = target.parent
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Ordner nicht gefunden: {target}")
    try:
        if os.name == "nt":
            os.startfile(str(target))
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- Phase 2: Vision / Image Classification ---
@app.post("/api/vision/scan")
def api_vision_scan(req: VisionScanRequest) -> Dict[str, Any]:
    try:
        return scan_image_folder(req.folder_path)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vision/demo")
def api_vision_demo() -> Dict[str, Any]:
    try:
        return create_demo_dataset()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vision/train/start")
def api_vision_train_start(req: VisionTrainRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Es läuft gerade ein LLM-Training. Bitte erst beenden (VRAM-Schutz).",
        )
    try:
        return vision_trainer.start_training(
            req.model_dump(), unload_callback=inference_service.unload
        )
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/vision/train/status")
def api_vision_train_status() -> Dict[str, Any]:
    return vision_trainer.get_status()


@app.post("/api/vision/train/stop")
def api_vision_train_stop() -> Dict[str, Any]:
    return vision_trainer.stop_training()


@app.get("/api/vision/models")
def api_vision_models() -> List[Dict[str, Any]]:
    return list_vision_models()


@app.delete("/api/vision/models/{name}")
def api_vision_delete_model(name: str) -> Dict[str, Any]:
    try:
        return delete_vision_model(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/vision/models/{name}/onnx")
def api_vision_export_onnx(name: str) -> Dict[str, Any]:
    try:
        return export_vision_onnx(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"ONNX-Export fehlgeschlagen: {e}")


@app.post("/api/vision/predict")
async def api_vision_predict(
    model_name: str = Form(...),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden LLM-Trainings ist die VLM-Bildanalyse pausiert (VRAM-Schutz).",
        )
    try:
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Leere Bilddatei.")
        return predict_image(model_name, raw)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bild-Vorhersage fehlgeschlagen: {e}")


# --- Modular Use-Cases & Training Types ---
@app.get("/api/use-cases")
def api_list_use_cases() -> Dict[str, Any]:
    cases = list_use_cases()
    for uc in cases:
        if uc["training_type"] == "vlm_multimodal":
            uc["annotated_count"] = len(list_vlm_annotations(uc["id"]))
        elif uc["training_type"] == "text_qlora":
            uc["annotated_count"] = len(list_datasets())
        else:
            uc["annotated_count"] = len(list_vision_models())
    return {"training_types": TRAINING_TYPES, "use_cases": cases}


@app.post("/api/use-cases")
def api_create_use_case(req: UseCaseCreateRequest) -> Dict[str, Any]:
    try:
        return create_use_case(req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/use-cases/{use_case_id}")
def api_delete_use_case(use_case_id: str) -> Dict[str, Any]:
    try:
        return delete_use_case(use_case_id)
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Multimodal VLM Studio (Image -> Structured Report) ---
@app.post("/api/vlm/scan")
def api_vlm_scan(req: VlmScanRequest) -> Dict[str, Any]:
    try:
        return scan_vlm_photos(req.folder_path, req.use_case_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/vlm/image")
def api_vlm_image(path: str):
    p = Path(path)
    if not p.exists() or not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(status_code=404, detail="Bilddatei nicht gefunden.")
    return FileResponse(str(p))


@app.get("/api/vlm/cases")
def api_vlm_cases(use_case_id: str = "bootsschaden_gutachter") -> Dict[str, Any]:
    cases = list_vlm_cases(use_case_id)
    return {"use_case_id": use_case_id, "total_cases": len(cases), "cases": cases}


@app.post("/api/vlm/report-import/start")
def api_vlm_report_import_start(req: VlmReportImportRequest) -> Dict[str, Any]:
    try:
        return report_importer.start_import(req.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/vlm/report-import/upload")
async def api_vlm_report_import_upload(
    file: UploadFile = File(...),
    use_case_id: str = Form("bootsschaden_gutachter"),
    case_id: str = Form(""),
    case_title: str = Form(""),
    photo_folder: str = Form(""),
    extract_embedded_images: bool = Form(True),
    also_create_text_dataset: bool = Form(True),
    use_llm_refine: bool = Form(False),
    llm_endpoint: str = Form("http://127.0.0.1:11434/v1"),
    llm_model: str = Form("qwen3:8b"),
    llm_api_key: str = Form(""),
    system_prompt: str = Form(""),
    user_prompt: str = Form(""),
) -> Dict[str, Any]:
    try:
        from .config import VLM_DATASETS_DIR

        uploads_dir = VLM_DATASETS_DIR / "uploaded_reports"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_fn = Path(file.filename or "gutachten.pdf").name
        dest = uploads_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{safe_fn}"
        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Leere Gutachten-Datei.")
        dest.write_bytes(raw)
        return report_importer.start_import(
            {
                "use_case_id": use_case_id,
                "case_id": case_id or Path(safe_fn).stem,
                "case_title": case_title or Path(safe_fn).stem,
                "report_path": str(dest),
                "photo_folder": photo_folder,
                "extract_embedded_images": extract_embedded_images,
                "also_create_text_dataset": also_create_text_dataset,
                "use_llm_refine": use_llm_refine,
                "llm_endpoint": llm_endpoint,
                "llm_model": llm_model,
                "llm_api_key": llm_api_key,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
    except HTTPException:
        raise
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/vlm/report-import/status")
def api_vlm_report_import_status() -> Dict[str, Any]:
    return report_importer.get_status()


@app.post("/api/vlm/report-import/stop")
def api_vlm_report_import_stop() -> Dict[str, Any]:
    return report_importer.stop_import()


@app.post("/api/vlm/annotations")
def api_vlm_save_annotation(req: VlmAnnotationRequest) -> Dict[str, Any]:
    return save_vlm_annotation(
        use_case_id=req.use_case_id,
        image_path=req.image_path,
        user_prompt=req.user_prompt,
        assistant=req.assistant,
        system_prompt=req.system_prompt,
        case_id=req.case_id,
        case_title=req.case_title,
        structured_fields=req.structured_fields,
        source_report=req.source_report,
    )


@app.delete("/api/vlm/annotations")
def api_vlm_delete_annotation(use_case_id: str, image_path: str) -> Dict[str, Any]:
    return delete_vlm_annotation(use_case_id, image_path)


@app.post("/api/vlm/draft")
def api_vlm_draft(req: VlmDraftRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden LLM-Trainings ist der VLM-Entwurf pausiert (VRAM-Schutz).",
        )
    if vlm_trainer.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="VLM-Training läuft gerade (VRAM-Schutz).")
    img_path = Path(req.image_path)
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Bilddatei nicht gefunden.")
    try:
        from PIL import Image

        inference_service.unload()
        prompt = req.user_prompt.strip() or "Analysiere dieses Bild strukturiert."
        if req.response_template.strip():
            prompt += f"\n\nNutze exakt diese Markdown-Struktur für deine Antwort:\n{req.response_template.strip()}"
        draft = vlm_inference.analyze_image(
            base_model=req.base_model,
            image=Image.open(img_path),
            prompt=prompt,
            system_prompt=req.system_prompt,
            max_new_tokens=650,
            temperature=0.3,
        )
        return {"draft": draft}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"KI-Entwurf fehlgeschlagen: {e}")


@app.post("/api/vlm/train/start")
def api_vlm_train_start(req: VlmTrainRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="Text-LLM Training läuft gerade (VRAM-Schutz).")
    try:
        return vlm_trainer.start_training(req.model_dump(), unload_callback=inference_service.unload)
    except RuntimeError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/vlm/train/status")
def api_vlm_train_status() -> Dict[str, Any]:
    return vlm_trainer.get_status()


@app.post("/api/vlm/train/stop")
def api_vlm_train_stop() -> Dict[str, Any]:
    return vlm_trainer.stop_training()


@app.get("/api/vlm/adapters")
def api_vlm_adapters() -> List[Dict[str, Any]]:
    return list_vlm_adapters()


@app.delete("/api/vlm/adapters/{name}")
def api_vlm_delete_adapter(name: str) -> Dict[str, Any]:
    try:
        vlm_inference.unload()
        return delete_vlm_adapter(name)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/api/vlm/analyze")
async def api_vlm_analyze(
    base_model: str = Form(...),
    adapter_path: str = Form(""),
    prompt: str = Form(...),
    system_prompt: str = Form(""),
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden LLM-Trainings ist die VLM-Bildanalyse pausiert (VRAM-Schutz).",
        )
    if vlm_trainer.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="VLM-Training läuft gerade (VRAM-Schutz).")
    try:
        import io
        from PIL import Image

        raw = await file.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Leere Bilddatei.")
        inference_service.unload()
        reply = vlm_inference.analyze_image(
            base_model=base_model,
            image=Image.open(io.BytesIO(raw)),
            prompt=prompt,
            system_prompt=system_prompt,
            adapter_path=adapter_path.strip() or None,
            max_new_tokens=700,
            temperature=0.3,
        )
        return {"reply": reply}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"VLM-Analyse fehlgeschlagen: {e}")


@app.post("/api/vlm/analyze-multi")
async def api_vlm_analyze_multi(
    base_model: str = Form(...),
    adapter_path: str = Form(""),
    prompt: str = Form(...),
    system_prompt: str = Form(""),
    consolidate: bool = Form(True),
    files: List[UploadFile] = File(...),
) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden LLM-Trainings ist die VLM-Bildanalyse pausiert (VRAM-Schutz).",
        )
    if vlm_trainer.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="VLM-Training läuft gerade (VRAM-Schutz).")
    if not files:
        raise HTTPException(status_code=400, detail="Bitte mindestens ein Foto hochladen.")
    try:
        import io
        from PIL import Image

        loaded: List[tuple[str, Any]] = []
        for f in files[:40]:
            raw = await f.read()
            if not raw:
                continue
            loaded.append((f.filename or f"foto_{len(loaded) + 1}.jpg", Image.open(io.BytesIO(raw))))
        if not loaded:
            raise HTTPException(status_code=400, detail="Keine gültigen Bilddateien empfangen.")
        inference_service.unload()
        return vlm_inference.analyze_case_images(
            base_model=base_model,
            images_with_names=loaded,
            prompt=prompt,
            system_prompt=system_prompt,
            adapter_path=adapter_path.strip() or None,
            consolidate=consolidate,
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Multi-Foto-Analyse fehlgeschlagen: {e}")


@app.post("/api/vlm/followup")
def api_vlm_followup(req: VlmFollowupRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="LLM-Training läuft gerade (VRAM-Schutz).")
    if vlm_trainer.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(status_code=409, detail="VLM-Training läuft gerade (VRAM-Schutz).")
    try:
        inference_service.unload()
        reply = vlm_inference.followup_chat(
            base_model=req.base_model,
            report_context=req.report_context,
            history=req.history,
            question=req.question,
            system_prompt=req.system_prompt,
            adapter_path=req.adapter_path.strip() or None,
        )
        return {"reply": reply}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rückfrage fehlgeschlagen: {e}")


# --- Chat & Inference ---
@app.get("/api/chat/status")
def api_chat_status() -> Dict[str, Any]:
    return inference_service.status()


@app.post("/api/chat/unload")
def api_chat_unload() -> Dict[str, Any]:
    inference_service.cancel()
    inference_service.unload()
    return {"ok": True, "gpu": get_gpu_status()}


@app.post("/api/chat/cancel")
def api_chat_cancel() -> Dict[str, Any]:
    inference_service.cancel()
    return {"ok": True}


@app.post("/api/chat/send")
def api_chat_send(req: ChatRequest) -> Dict[str, Any]:
    if trainer_service.get_status()["status"] in {"loading", "training", "saving"}:
        raise HTTPException(
            status_code=409,
            detail="Während eines laufenden Trainings ist der Chat pausiert, um VRAM zu schützen.",
        )
    try:
        return inference_service.chat(
            base_model=req.base_model,
            adapter_path=req.adapter_path,
            messages=req.messages,
            compare_base=req.compare_base,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


_SLEEP_LOCK = threading.Lock()
_SLEEP_STATE: Dict[str, Any] = {
    "sleep_when_done": False,
    "saw_active_job": False,
    "armed_at": "",
    "status": "idle",  # idle | armed | sleeping | error
    "message": "",
}
_SLEEP_WATCHER_STARTED = False


def _get_active_jobs_list() -> List[str]:
    active: List[str] = []
    if trainer_service.get_status().get("status") in {"loading", "training", "saving"}:
        active.append("training")
    if obsidian_generator.get_status().get("status") == "running":
        active.append("obsidian")
    if topic_research_generator.get_status().get("status") == "running":
        active.append("topic_research")
    if translator_service.get_status().get("status") == "running":
        active.append("translator")
    if export_service.get_status().get("status") in {"merging", "converting", "importing"}:
        active.append("export")
    if vision_trainer.get_status().get("status") in {"loading", "training", "saving"}:
        active.append("vision")
    if vlm_trainer.get_status().get("status") in {"loading", "training", "saving"}:
        active.append("vlm")
    return active


def _trigger_windows_sleep(delay_sec: float = 2.5) -> None:
    def _do_sleep() -> None:
        time.sleep(max(0.5, delay_sec))
        try:
            if os.name == "nt":
                # SetSuspendState(Hibernate=False -> Standby/Energiesparmodus, Force=False, DisableWake=False)
                ctypes.windll.powrprof.SetSuspendState(False, False, False)
            else:
                subprocess.Popen(["systemctl", "suspend"])
            with _SLEEP_LOCK:
                _SLEEP_STATE["sleep_when_done"] = False
                _SLEEP_STATE["saw_active_job"] = False
                _SLEEP_STATE["status"] = "idle"
                _SLEEP_STATE["message"] = "Energiesparmodus wurde ausgelöst."
        except Exception as e:
            with _SLEEP_LOCK:
                _SLEEP_STATE["sleep_when_done"] = False
                _SLEEP_STATE["status"] = "error"
                _SLEEP_STATE["message"] = f"Energiesparmodus fehlgeschlagen: {e}"

    threading.Thread(target=_do_sleep, daemon=True).start()


def _start_sleep_watcher() -> None:
    global _SLEEP_WATCHER_STARTED
    if _SLEEP_WATCHER_STARTED:
        return
    _SLEEP_WATCHER_STARTED = True

    def _watch() -> None:
        while True:
            time.sleep(5.0)
            with _SLEEP_LOCK:
                armed = bool(_SLEEP_STATE["sleep_when_done"])
                saw = bool(_SLEEP_STATE["saw_active_job"])
            if not armed:
                continue
            active = _get_active_jobs_list()
            if active:
                if not saw:
                    with _SLEEP_LOCK:
                        _SLEEP_STATE["saw_active_job"] = True
                continue
            if saw:
                # All active jobs finished -> wait 15s grace period so files/checkpoints flush cleanly
                with _SLEEP_LOCK:
                    _SLEEP_STATE["status"] = "sleeping"
                    _SLEEP_STATE["message"] = "Alle Jobs abgeschlossen – PC wechselt in 15 Sek. in den Energiesparmodus..."
                time.sleep(15.0)
                with _SLEEP_LOCK:
                    still_armed = bool(_SLEEP_STATE["sleep_when_done"])
                if still_armed and not _get_active_jobs_list():
                    _trigger_windows_sleep(delay_sec=1.0)

    threading.Thread(target=_watch, daemon=True).start()


def _get_sleep_snapshot() -> Dict[str, Any]:
    with _SLEEP_LOCK:
        return dict(_SLEEP_STATE)


@app.post("/api/monitor/sleep-control")
def api_monitor_sleep_control(req: SleepControlRequest) -> Dict[str, Any]:
    action = (req.action or "").strip().lower()
    active = _get_active_jobs_list()
    if action == "arm":
        with _SLEEP_LOCK:
            _SLEEP_STATE["sleep_when_done"] = True
            _SLEEP_STATE["saw_active_job"] = bool(active)
            _SLEEP_STATE["armed_at"] = datetime.now().strftime("%H:%M:%S")
            _SLEEP_STATE["status"] = "armed"
            _SLEEP_STATE["message"] = (
                "Aktiv: PC geht automatisch in den Energiesparmodus, sobald alle laufenden Jobs fertig sind."
                if active
                else "Vorgemerkt: Sobald ein Job läuft und endet, geht der PC in den Energiesparmodus."
            )
        return {"ok": True, "sleep": _get_sleep_snapshot(), "active_jobs": active}
    if action == "disarm":
        with _SLEEP_LOCK:
            _SLEEP_STATE["sleep_when_done"] = False
            _SLEEP_STATE["saw_active_job"] = False
            _SLEEP_STATE["status"] = "idle"
            _SLEEP_STATE["message"] = "Auto-Energiesparmodus deaktiviert."
        return {"ok": True, "sleep": _get_sleep_snapshot(), "active_jobs": active}
    if action == "sleep_now":
        if active:
            raise HTTPException(
                status_code=409,
                detail="Es läuft noch mindestens ein aktiver Job. Bitte stattdessen 'Nach Abschluss in Energiesparmodus' aktivieren.",
            )
        with _SLEEP_LOCK:
            _SLEEP_STATE["sleep_when_done"] = False
            _SLEEP_STATE["status"] = "sleeping"
            _SLEEP_STATE["message"] = "PC wechselt jetzt in den Energiesparmodus..."
        _trigger_windows_sleep(delay_sec=2.0)
        return {"ok": True, "sleep": _get_sleep_snapshot(), "active_jobs": active}
    raise HTTPException(status_code=400, detail=f"Unbekannte Aktion: {action}")


@app.get("/api/monitor/status")
def api_monitor_status(request: Request) -> Dict[str, Any]:
    """Read-only, zero-impact status snapshot for mobile / LAN monitoring."""
    tr = trainer_service.get_status()
    ob = obsidian_generator.get_status()
    top = topic_research_generator.get_status()
    trans = translator_service.get_status()
    ex = export_service.get_status()
    vis = vision_trainer.get_status()
    vlm = vlm_trainer.get_status()

    active_jobs = _get_active_jobs_list()

    # Read-only sanitized snapshot of remote GPU workers & cluster jobs (never expose tokens!)
    workers_safe: List[Dict[str, Any]] = []
    try:
        for w in list_workers_with_status():
            workers_safe.append(
                {
                    "id": w.get("id"),
                    "name": w.get("name"),
                    "server_type": w.get("server_type"),
                    "online": bool(w.get("online")),
                    "gpu_name": w.get("gpu_name") or "",
                    "vram_used_gb": w.get("vram_used_gb"),
                    "vram_total_gb": w.get("vram_total_gb"),
                    "status": w.get("status") or ("online" if w.get("online") else "offline"),
                    "training_status": (w.get("training") or {}).get("status") if isinstance(w.get("training"), dict) else None,
                    "training_step": (w.get("training") or {}).get("current_step") if isinstance(w.get("training"), dict) else None,
                    "training_total_steps": (w.get("training") or {}).get("total_steps") if isinstance(w.get("training"), dict) else None,
                }
            )
    except Exception:
        pass

    cluster_safe: List[Dict[str, Any]] = []
    try:
        for cj in list_cluster_jobs()[:5]:
            cluster_safe.append(
                {
                    "id": cj.get("id"),
                    "adapter_name": cj.get("adapter_name"),
                    "model_id": cj.get("model_id"),
                    "status": cj.get("status"),
                    "created_at": cj.get("created_at"),
                    "shards": [
                        {
                            "worker_name": s.get("worker_name"),
                            "status": s.get("status"),
                            "rows": s.get("rows"),
                        }
                        for s in (cj.get("shards") or [])
                    ],
                }
            )
    except Exception:
        pass

    lan_ip = _get_lan_ip()
    fwd_port = (request.headers.get("X-Forwarded-Port") or os.environ.get("KI_PUBLIC_PORT") or "").strip()
    try:
        port = int(fwd_port) if fwd_port else (request.url.port or 8000)
    except ValueError:
        port = 8000
    return {
        "server_time": datetime.now().strftime("%H:%M:%S"),
        "hostname": socket.gethostname(),
        "lan_ip": lan_ip,
        "port": port,
        "status_url": f"http://{lan_ip}:{port}/status",
        "active_jobs": active_jobs,
        "sleep": _get_sleep_snapshot(),
        "gpu": get_gpu_status(),
        "training": tr,
        "obsidian": ob,
        "topic_research": top,
        "translator": trans,
        "export": ex,
        "vision": vis,
        "vlm": vlm,
        "workers": workers_safe,
        "cluster_jobs": cluster_safe,
    }


@app.get("/api/assistant/status")
def api_assistant_status() -> Dict[str, Any]:
    return kichat_service.get_status()


@app.get("/api/assistant/settings")
def api_assistant_get_settings() -> Dict[str, Any]:
    return kichat_service.get_settings()


@app.post("/api/assistant/settings")
def api_assistant_save_settings(payload: Dict[str, Any]) -> Dict[str, Any]:
    saved = kichat_service.save_settings(payload or {})
    return {"ok": True, "settings": saved, "status": kichat_service.get_status()}


@app.post("/api/assistant/context")
def api_assistant_set_context(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "context": kichat_service.set_context(payload or {})}


@app.get("/api/locales")
def api_list_locales() -> Dict[str, Any]:
    items: List[Dict[str, str]] = []
    if LOCALES_DIR.exists():
        for f in sorted(LOCALES_DIR.glob("*.json")):
            if f.stem.startswith("_"):
                continue
            code = f.stem.lower()
            name = code.upper()
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("langName"):
                    name = str(data["langName"])
            except Exception:
                pass
            items.append({"code": code, "name": name})
    return {"locales": items}


@app.get("/api/locales/{code}")
def api_get_locale(code: str) -> Dict[str, Any]:
    safe = "".join(c for c in code.lower() if c.isalnum() or c in {"-", "_"})
    path = LOCALES_DIR / f"{safe}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Sprachdatei '{safe}.json' nicht gefunden.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ungültige JSON-Sprachdatei: {e}")


@app.get("/")
def ml_worker_root() -> Dict[str, Any]:
    return {
        "service": "ki-ml-worker",
        "status": "ok",
        "version": APP_VERSION,
        "note": "Internal PyTorch/Transformers ML-Worker. Access UI via Rust Control-Plane on port 8000.",
    }
