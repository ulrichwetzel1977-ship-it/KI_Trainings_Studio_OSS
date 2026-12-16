import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from .config import EXPORTS_DIR


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", (name or "").strip()).strip("_")
    return clean or f"colab_lora_{datetime.now().strftime('%Y%m%d_%H%M')}"


def _md_cell(lines: List[str]) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines],
    }


def _code_cell(code: str) -> Dict[str, Any]:
    lines = code.strip("\n").splitlines()
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines],
    }


def build_colab_notebook(params: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a turnkey Google Colab .ipynb notebook matching the exact Studio training config."""
    model_id = str(params.get("model_id") or "google/gemma-4-E4B-it").strip()
    dataset = str(params.get("dataset") or "obsidian_okf.jsonl").strip()
    adapter_name = _safe_name(str(params.get("adapter_name") or "colab_lora_v1"))
    quant = str(params.get("quantization") or "4bit_nf4").strip().lower()
    epochs = int(params.get("epochs", 2))
    batch_size = int(params.get("batch_size", 2))
    grad_accum = int(params.get("grad_accum", 4))
    lr = float(params.get("learning_rate", 2e-4))
    lora_r = int(params.get("lora_r", 16))
    lora_alpha = int(params.get("lora_alpha", 32))
    grad_ckpt = bool(params.get("gradient_checkpointing", True))

    cells = [
        _md_cell(
            [
                f"# ⚡ KI Trainings-Studio → Google Colab Training (`{adapter_name}`)",
                "",
                "Dieses Notebook wurde automatisch aus deiner lokalen Trainingskonfiguration erzeugt.",
                "",
                f"- **Basismodell:** `{model_id}`",
                f"- **Datensatz:** `{dataset}`",
                f"- **Quantisierung:** `{quant}`",
                f"- **Epochen / Batch / Grad. Accum:** `{epochs}` / `{batch_size}` / `{grad_accum}`",
                f"- **Lernrate / LoRA r / Alpha:** `{lr}` / `{lora_r}` / `{lora_alpha}`",
                "",
                "### Kurzanleitung in Google Colab",
                "1. Oben im Menü: **Laufzeit → Laufzeittyp ändern → L4 GPU oder A100 GPU** (oder T4 für kleinere Modelle).",
                "2. **Laufzeit → Alle ausführen** klicken.",
                f"3. Wenn gefragt wird, lade deine lokale Datei `{dataset}` hoch (liegt in deinem `trainingsdaten/{dataset}` Ordner).",
                f"4. Am Ende wird `{adapter_name}.zip` automatisch heruntergeladen → einfach in deinen `adapters/` Ordner entpacken und sofort lokal im Chat & für den GGUF/Ollama-Export nutzen!",
            ]
        ),
        _code_cell(
            """
import os
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["HF_HUB_DISABLE_XET"] = "1"

!nvidia-smi
!pip install -q -U "pyarrow<24" datasets transformers peft trl accelerate bitsandbytes huggingface_hub
"""
        ),
        _code_cell(
            """
# Optional: Hugging Face Token (nur fuer Gated-Modelle wie Llama 3 noetig)
# Tipp: In Colab links unter 'Secrets' (Schluessel-Symbol) einfach HF_TOKEN hinterlegen!
import os
try:
    from google.colab import userdata
    hf_tok = userdata.get("HF_TOKEN")
    if hf_tok:
        from huggingface_hub import login
        login(token=hf_tok)
        print("Hugging Face Token aus Colab Secrets aktiviert.")
except Exception:
    print("Kein HF_TOKEN Secret gesetzt (fuer offene Modelle wie Gemma 4, Qwen 3.5 & Ministral 3 nicht noetig).")

# Optional: Google Drive einbinden, damit der fertige Adapter zusaetzlich gesichert wird
USE_GOOGLE_DRIVE = False  # Auf True setzen, wenn du auf Google Drive sichern moechtest
if USE_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
"""
        ),
        _code_cell(
            f"""
# Datensatz '{dataset}' hochladen (falls noch nicht im Colab-Verzeichnis vorhanden)
from pathlib import Path
DATA_FILE = Path("{dataset}")

if not DATA_FILE.exists():
    from google.colab import files
    print("Bitte waehle jetzt deine lokale Datei '{dataset}' aus E:\\\\KI\\\\training\\\\trainingsdaten\\\\ ...")
    uploaded = files.upload()
    if uploaded:
        DATA_FILE = Path(next(iter(uploaded.keys())))

print(f"Nutze Datensatz: {{DATA_FILE}} ({{sum(1 for _ in DATA_FILE.open('r', encoding='utf-8'))}} Zeilen)")
"""
        ),
        _code_cell(
            f"""
import json
from datetime import datetime
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "{model_id}"
ADAPTER_NAME = "{adapter_name}"
OUTPUT_DIR = f"/content/{{ADAPTER_NAME}}"
QUANT_MODE = "{quant}"

# Automatische BF16/FP16-Erkennung (L4/A100 nutzen bf16, T4 nutzt fp16)
USE_BF16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
COMPUTE_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
print(f"GPU: {{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}} | bf16={{USE_BF16}}")

# Robustes Laden der JSONL-Datei (immun gegen gemischte meta-Felder & PyArrow-Schemafehler)
records = []
with open(DATA_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        msgs = obj.get("messages")
        if isinstance(msgs, list) and msgs:
            records.append({{"messages": msgs}})
if not records:
    raise RuntimeError(f"Keine gueltigen 'messages'-Eintraege in {{DATA_FILE}} gefunden.")
dataset = Dataset.from_list(records)
print(f"Datensatz geladen: {{len(dataset)}} Beispiele")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model_kwargs = {{"device_map": {{"": 0}}, "low_cpu_mem_usage": True, "dtype": COMPUTE_DTYPE}}
if QUANT_MODE == "4bit_nf4":
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )
elif QUANT_MODE == "4bit_fp4":
    model_kwargs["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="fp4",
        bnb_4bit_compute_dtype=COMPUTE_DTYPE,
        bnb_4bit_use_double_quant=True,
    )
elif QUANT_MODE == "8bit":
    model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
else:
    model_kwargs["dtype"] = COMPUTE_DTYPE

if "gemma-2" in MODEL_ID.lower():
    model_kwargs["attn_implementation"] = "eager"

print(f"Lade Basismodell {{MODEL_ID}} ({{QUANT_MODE}})...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **model_kwargs)

lora_config = LoraConfig(
    r={lora_r},
    lora_alpha={lora_alpha},
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules="all-linear",
)

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs={epochs},
    per_device_train_batch_size={batch_size},
    gradient_accumulation_steps={grad_accum},
    learning_rate={lr},
    bf16=USE_BF16,
    fp16=not USE_BF16,
    gradient_checkpointing={grad_ckpt},
    logging_steps=5,
    save_strategy="no",
    optim="paged_adamw_8bit",
    report_to="none",
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)

print("Starte QLoRA-Training auf Colab GPU...")
train_result = trainer.train()

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

# Kompatible training_meta.json fuer dein lokales KI Trainings-Studio schreiben
meta = {{
    "adapter_name": ADAPTER_NAME,
    "base_model": MODEL_ID,
    "quantization": QUANT_MODE,
    "dataset": str(DATA_FILE.name),
    "dataset_size": len(dataset),
    "epochs": {epochs},
    "learning_rate": {lr},
    "lora_r": {lora_r},
    "lora_alpha": {lora_alpha},
    "final_loss": round(float(train_result.training_loss), 4),
    "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "trained_on": "Google Colab",
}}
with open(f"{{OUTPUT_DIR}}/training_meta.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2, ensure_ascii=False)

print(f"Fertig! Adapter gespeichert unter {{OUTPUT_DIR}} (Loss: {{meta['final_loss']}})")
"""
        ),
        _code_cell(
            f"""
# Fertigen LoRA-Adapter als ZIP packen & herunterladen
import shutil
zip_path = shutil.make_archive(f"/content/{adapter_name}", "zip", root_dir="/content", base_dir="{adapter_name}")
print(f"ZIP erstellt: {{zip_path}}")

if USE_GOOGLE_DRIVE:
    drive_dst = f"/content/drive/MyDrive/{adapter_name}.zip"
    shutil.copy2(zip_path, drive_dst)
    print(f"Zusaetzlich auf Google Drive gesichert: {{drive_dst}}")

from google.colab import files
files.download(zip_path)
print("Entpacke die ZIP lokal nach E:\\\\KI\\\\training\\\\adapters\\\\ -> sofort im Studio nutzbar!")
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.12"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def export_colab_notebook_file(params: Dict[str, Any]) -> Path:
    adapter_name = _safe_name(str(params.get("adapter_name") or "colab_lora_v1"))
    nb = build_colab_notebook(params)
    colab_dir = EXPORTS_DIR / "colab"
    colab_dir.mkdir(parents=True, exist_ok=True)
    out_path = colab_dir / f"{adapter_name}_colab.ipynb"
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
