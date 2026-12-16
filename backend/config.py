import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_VERSION = "2.0.0"
FRONTEND_DIST_DIR = PROJECT_ROOT / "frontend-ts" / "dist"
LOCALES_DIR = PROJECT_ROOT / "locales"
SETTINGS_FILE = PROJECT_ROOT / "settings.json"


def _load_user_settings() -> dict:
    if SETTINGS_FILE.exists():
        try:
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


USER_SETTINGS = _load_user_settings()

_PORTABLE_BASE = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "KI_Trainings_Studio"
)
_DEFAULT_TRAINING_ROOT = str(_PORTABLE_BASE / "training")
_DEFAULT_CACHE_BASE = _PORTABLE_BASE / "ai_cache"

# Ensure Hugging Face & Torch caches stay on configured drive and use reliable HTTPS/PyTorch kernels
os.environ.setdefault("HF_HOME", USER_SETTINGS.get("hf_home") or str(_DEFAULT_CACHE_BASE / "huggingface"))
os.environ.setdefault("TORCH_HOME", USER_SETTINGS.get("torch_home") or str(_DEFAULT_CACHE_BASE / "torch"))
os.environ.setdefault("PIP_CACHE_DIR", USER_SETTINGS.get("pip_cache_dir") or str(_DEFAULT_CACHE_BASE / "pip"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Existing training workspace & data folders
TRAINING_ROOT = Path(
    USER_SETTINGS.get("training_root")
    or os.environ.get("KI_TRAINING_ROOT")
    or _DEFAULT_TRAINING_ROOT
)
VENV_DIR = Path(USER_SETTINGS.get("venv_dir") or str(TRAINING_ROOT / ".venv"))
DATASETS_DIR = TRAINING_ROOT / "trainingsdaten"
ADAPTERS_DIR = TRAINING_ROOT / "adapters"
EXPORTS_DIR = TRAINING_ROOT / "exports"
VISION_DATASETS_DIR = TRAINING_ROOT / "bilddaten"
VISION_MODELS_DIR = TRAINING_ROOT / "vision_models"
VLM_DATASETS_DIR = TRAINING_ROOT / "vlm_datasets"
VLM_ADAPTERS_DIR = TRAINING_ROOT / "vlm_adapters"
USE_CASES_FILE = TRAINING_ROOT / "use_cases.json"
LLAMA_CPP_DIR = TRAINING_ROOT / "tools" / "llama.cpp"
LEGACY_ADAPTER_DIR = TRAINING_ROOT / "mein_lora_adapter"

# Default Obsidian OKF Vault path
DEFAULT_OBSIDIAN_VAULT = Path(
    USER_SETTINGS.get("obsidian_vault")
    or os.environ.get("KI_OBSIDIAN_VAULT")
    or str(Path.home() / "Documents" / "ObsidianVault")
)

# Curated models suited for RTX 4060 Ti (16 GB VRAM, 4-Bit QLoRA)
AVAILABLE_MODELS = [
    # --- Google Gemma 4 ---
    {
        "id": "google/gemma-4-E4B-it",
        "family": "Gemma 4 (Google)",
        "label": "Gemma 4 E4B IT · Empfohlen für 16 GB VRAM (~5-6 GB QLoRA)",
        "vram_hint": "~6 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "google/gemma-4-E2B-it",
        "family": "Gemma 4 (Google)",
        "label": "Gemma 4 E2B IT · Sehr schnell & sparsam (~3-4 GB QLoRA)",
        "vram_hint": "~4 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "google/gemma-4-12B-it",
        "family": "Gemma 4 (Google)",
        "label": "Gemma 4 12B IT · Top-Qualität (~13 GB QLoRA · Batch=1)",
        "vram_hint": "~13 GB (QLoRA)",
        "gated": False,
    },
    # --- Qwen 4, Qwen 3.5 & Qwen 3 (Alibaba) ---
    {
        "id": "Qwen/Qwen4-35B-A3B",
        "family": "Qwen 4 (Alibaba)",
        "label": "Qwen 4 35B-A3B (MoE, 3B aktiv) · Brandneu (~22 GB QLoRA · Colab / 24+ GB GPU)",
        "vram_hint": "~22 GB (Colab/24GB+)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen4-35B-A3B-FP8",
        "family": "Qwen 4 (Alibaba)",
        "label": "Qwen 4 35B-A3B FP8 (MoE) · Brandneu, kompakt (~20 GB · Colab / 24+ GB GPU)",
        "vram_hint": "~20 GB (Colab/24GB+)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3.5-9B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3.5 9B · Aktuell & sehr stark (~10-11 GB QLoRA)",
        "vram_hint": "~11 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3.5-4B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3.5 4B · Aktuell, schnell & top DE/EN (~5-6 GB QLoRA)",
        "vram_hint": "~6 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3.5-2B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3.5 2B · Sehr schnell & kompakt (~3-4 GB QLoRA)",
        "vram_hint": "~4 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3.5-0.8B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3.5 0.8B · Ultra-schnell zum Testen (~2 GB QLoRA)",
        "vram_hint": "~2 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3-14B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3 14B · Max für 16 GB VRAM (~14 GB QLoRA · Batch=1)",
        "vram_hint": "~14 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3-8B",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3 8B · Starkes DE/EN (~10 GB QLoRA)",
        "vram_hint": "~10 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "Qwen/Qwen3-4B-Instruct-2507",
        "family": "Qwen 3.5 / 3 (Alibaba)",
        "label": "Qwen 3 4B Instruct (2507) · Schnell (~5-6 GB QLoRA)",
        "vram_hint": "~6 GB (QLoRA)",
        "gated": False,
    },
    # --- Meta Llama ---
    {
        "id": "meta-llama/Llama-3.1-8B-Instruct",
        "family": "Llama (Meta)",
        "label": "Llama 3.1 8B Instruct · (~10 GB QLoRA · HF-Token)",
        "vram_hint": "~10 GB (QLoRA)",
        "gated": True,
    },
    {
        "id": "meta-llama/Llama-3.2-3B-Instruct",
        "family": "Llama (Meta)",
        "label": "Llama 3.2 3B Instruct · Kompakt (~5 GB QLoRA · HF-Token)",
        "vram_hint": "~5 GB (QLoRA)",
        "gated": True,
    },
    # --- Mistral AI (Aktuelle Ministral 3 BF16 für QLoRA) ---
    {
        "id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "family": "Mistral AI (Ministral 3)",
        "label": "Ministral 3 8B Instruct (BF16) · Aktuell & empfohlen (~10 GB QLoRA)",
        "vram_hint": "~10 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "family": "Mistral AI (Ministral 3)",
        "label": "Ministral 3 3B Instruct (BF16) · Aktuell & sehr schnell (~4-5 GB QLoRA)",
        "vram_hint": "~5 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "family": "Mistral AI (Ministral 3)",
        "label": "Ministral 3 14B Instruct (BF16) · Max für 16 GB (~14 GB QLoRA · Batch=1)",
        "vram_hint": "~14 GB (QLoRA)",
        "gated": False,
    },
    {
        "id": "mistralai/Mistral-Nemo-Instruct-2407",
        "family": "Mistral AI (Ministral 3)",
        "label": "Mistral Nemo 12B Instruct · Top DE/EN (~13 GB QLoRA · Batch=1)",
        "vram_hint": "~13 GB (QLoRA)",
        "gated": False,
    },
]

VISION_ARCHITECTURES = [
    {
        "id": "resnet18",
        "label": "ResNet-18 · Ultra-schnell & bewährt (~11M Param., ideal zum Start)",
    },
    {
        "id": "mobilenet_v3_large",
        "label": "MobileNetV3 Large · Extrem kompakt (~5.5M Param., top für Laptop/NPU/ONNX)",
    },
    {
        "id": "efficientnet_b0",
        "label": "EfficientNet-B0 · Sehr genau & sparsam (~5.3M Param.)",
    },
    {
        "id": "resnet50",
        "label": "ResNet-50 · Klassischer Allrounder (~25M Param.)",
    },
    {
        "id": "convnext_tiny",
        "label": "ConvNeXt-Tiny · Modernes CNN, hohe Genauigkeit (~28M Param.)",
    },
    {
        "id": "vit_b_16",
        "label": "ViT-B/16 · Vision Transformer, stark bei vielen Bildern (~86M Param.)",
    },
]

VLM_MODELS = [
    # --- Google Gemma 4 (Nativ Multimodal: Bild + Text) ---
    {
        "id": "google/gemma-4-E2B-it",
        "family": "Gemma 4 Vision (Google)",
        "label": "Gemma 4 E2B IT · Multimodal, schnell & 16 GB RAM-freundlich (~4-5 GB QLoRA)",
    },
    {
        "id": "google/gemma-4-E4B-it",
        "family": "Gemma 4 Vision (Google)",
        "label": "Gemma 4 E4B IT · Multimodal, hohe Detailerkennung (~6-8 GB QLoRA)",
    },
    {
        "id": "google/gemma-4-12B-it",
        "family": "Gemma 4 Vision (Google)",
        "label": "Gemma 4 12B IT · Top-Qualität (~13 GB QLoRA · Apps schließen)",
    },
    # --- Alibaba Qwen 4 & Qwen VL (Spezialist für Detail-, Schadens- & Dokumentenanalyse) ---
    {
        "id": "Qwen/Qwen4-35B-A3B",
        "family": "Qwen 4 / VL (Alibaba)",
        "label": "Qwen 4 35B-A3B · Nativ Multimodal MoE (~22 GB QLoRA · Colab / 24+ GB GPU)",
    },
    {
        "id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "family": "Qwen VL (Alibaba)",
        "label": "Qwen 2.5 VL 3B Instruct · Sehr präzise Bilderkennung (~5 GB QLoRA)",
    },
    {
        "id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "family": "Qwen VL (Alibaba)",
        "label": "Qwen 2.5 VL 7B Instruct · Starke Fach- & Schadensanalyse (~10 GB QLoRA)",
    },
    # --- Mistral AI (Ministral 3 Vision) ---
    {
        "id": "mistralai/Ministral-3-3B-Instruct-2512-BF16",
        "family": "Mistral Vision (Mistral AI)",
        "label": "Ministral 3 3B Instruct (BF16) · Kompakt & schnell (~5 GB QLoRA)",
    },
    {
        "id": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
        "family": "Mistral Vision (Mistral AI)",
        "label": "Ministral 3 8B Instruct (BF16) · Sehr stark (~10 GB QLoRA)",
    },
    # --- Meta Llama 3.2 Vision ---
    {
        "id": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "family": "Llama Vision (Meta)",
        "label": "Llama 3.2 11B Vision Instruct · (~13 GB QLoRA · HF-Token nötig)",
    },
]

DATASETS_DIR.mkdir(parents=True, exist_ok=True)
ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
VISION_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
VISION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
VLM_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
VLM_ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
