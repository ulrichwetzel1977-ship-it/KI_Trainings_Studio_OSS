import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import EXPORTS_DIR, LLAMA_CPP_DIR
from .gpu_monitor import free_cuda_memory


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", name.strip()).strip("._-")
    return clean or f"export_{datetime.now().strftime('%Y%m%d_%H%M')}"


def _safe_ollama_name(name: str) -> str:
    clean = re.sub(r"[^a-z0-9_\-\.:]", "-", name.strip().lower()).strip("-._:")
    return clean or "mein-okf-modell"


def list_exports() -> List[Dict[str, Any]]:
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for folder in sorted(EXPORTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        gguf_files = list(folder.glob("*.gguf"))
        meta_file = folder / "export_meta.json"
        meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if not gguf_files and not meta and not (folder / "apple_mlx").exists() and not (folder / "openvino_npu").exists():
            continue
        gguf_path = gguf_files[0] if gguf_files else None
        mlx_dir = folder / "apple_mlx"
        ov_dir = folder / "openvino_npu"
        has_mlx = mlx_dir.exists() and mlx_dir.is_dir()
        has_openvino = ov_dir.exists() and ov_dir.is_dir()
        if gguf_path:
            size_gb = round(gguf_path.stat().st_size / (1024**3), 2)
        elif has_openvino:
            ov_bytes = sum(f.stat().st_size for f in ov_dir.rglob("*") if f.is_file())
            size_gb = round(ov_bytes / (1024**3), 2)
        elif has_mlx:
            mlx_bytes = sum(f.stat().st_size for f in mlx_dir.rglob("*") if f.is_file())
            size_gb = round(mlx_bytes / (1024**3), 2)
        else:
            size_gb = float(meta.get("size_gb") or 0.0)
        items.append(
            {
                "name": folder.name,
                "folder": str(folder),
                "gguf_file": str(gguf_path) if gguf_path else "",
                "gguf_name": gguf_path.name if gguf_path else "",
                "has_mlx": has_mlx,
                "mlx_dir": str(mlx_dir) if has_mlx else "",
                "has_openvino": has_openvino,
                "openvino_dir": str(ov_dir) if has_openvino else "",
                "export_format": meta.get("export_format", "gguf"),
                "size_gb": size_gb,
                "base_model": meta.get("base_model", ""),
                "adapter_name": meta.get("adapter_name", ""),
                "gguf_outtype": meta.get("gguf_outtype", ""),
                "ollama_model": meta.get("ollama_model", ""),
                "ollama_imported": bool(meta.get("ollama_imported", False)),
                "created": meta.get(
                    "created",
                    datetime.fromtimestamp(folder.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                ),
            }
        )
    return items


def delete_export(name: str) -> Dict[str, Any]:
    """Safely delete a finished GGUF export directory and all files inside it."""
    safe = Path(name).name
    if not safe or safe in {".", ".."}:
        raise FileNotFoundError(f"Ungültiger Export-Name: '{name}'")

    exports_root = EXPORTS_DIR.resolve()
    target = (exports_root / safe).resolve()
    if target.parent != exports_root or not target.exists() or not target.is_dir():
        raise FileNotFoundError(f"GGUF-Export '{name}' nicht gefunden.")

    total_bytes = 0
    for f in target.rglob("*"):
        if f.is_file():
            try:
                total_bytes += f.stat().st_size
            except OSError:
                pass

    def _on_rm_error(func, path, _exc_info):
        try:
            os.chmod(path, 0o700)
            func(path)
        except OSError:
            pass

    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            shutil.rmtree(target, onerror=_on_rm_error)
            if not target.exists():
                last_err = None
                break
        except OSError as e:
            last_err = e
        time.sleep(0.25 * (attempt + 1))

    # Check what actually remains (e.g. Windows Explorer holding a handle on the now-empty folder)
    remaining_files = [p for p in target.rglob("*") if p.is_file()] if target.exists() else []
    if remaining_files:
        locked_names = ", ".join(p.name for p in remaining_files[:3])
        raise PermissionError(
            f"Datei(en) noch durch ein anderes Programm gesperrt ({locked_names}). "
            "Bitte Explorer-Fenster, LM Studio oder Ollama-Prozesse schließen und erneut versuchen."
        )

    freed_gb = round(total_bytes / (1024**3), 2)
    warning = ""
    if target.exists():
        # Try one final rmdir now that all files are gone
        try:
            target.rmdir()
        except OSError:
            warning = (
                "Alle Export-Dateien wurden gelöscht. Der leere Ordner war noch in "
                "Windows Explorer oder einem Terminal geöffnet."
            )

    return {
        "ok": True,
        "deleted": safe,
        "freed_gb": freed_gb,
        "warning": warning,
    }


class ExportService:
    """1-click pipeline: Merge LoRA -> Convert to GGUF -> Write Modelfile & Guide -> Optional Ollama import."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | merging | converting | importing | completed | error
            "step": 0,
            "total_steps": 4,
            "export_name": "",
            "gguf_path": "",
            "export_folder": "",
            "ollama_model": "",
            "started_at": None,
            "elapsed_sec": 0.0,
            "message": "Bereit für GGUF / Ollama Export.",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self.state, logs=list(self.state["logs"][-60:]))
            if st["status"] in {"merging", "converting", "importing"} and st["started_at"]:
                st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
            return st

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def start_export(self, params: Dict[str, Any], unload_callback=None) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] in {"merging", "converting", "importing"}:
                raise RuntimeError("Es läuft bereits ein GGUF-Export.")
            export_name = _safe_name(params.get("export_name") or params.get("adapter_name", "mein_modell"))
            ollama_model = _safe_ollama_name(params.get("ollama_model") or export_name)
            self.state = {
                "status": "merging",
                "step": 1,
                "total_steps": 4,
                "export_name": export_name,
                "gguf_path": "",
                "export_folder": str(EXPORTS_DIR / export_name),
                "ollama_model": ollama_model,
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "message": "Starte Export-Pipeline...",
                "error": None,
                "logs": [],
            }

        params = dict(params, export_name=export_name, ollama_model=ollama_model)
        self._thread = threading.Thread(
            target=self._run, args=(params, unload_callback), daemon=True
        )
        self._thread.start()
        return self.get_status()

    def _run(self, params: Dict[str, Any], unload_callback) -> None:
        base_model = None
        peft_model = None
        merged_model = None
        tokenizer = None

        try:
            if unload_callback:
                unload_callback()
            free_cuda_memory()

            adapter_path = Path(params["adapter_path"])
            if not adapter_path.exists():
                raise FileNotFoundError(f"Adapter nicht gefunden: {adapter_path}")

            base_model_id = params["base_model"].strip()
            export_name = params["export_name"]
            ollama_model = params["ollama_model"]
            export_format = str(params.get("export_format") or "gguf").strip().lower()
            if export_format not in {"gguf", "mlx", "openvino", "both", "all"}:
                export_format = "gguf"
            mlx_bits = int(params.get("mlx_bits", 4) or 4)
            ov_weight_fmt = str(params.get("openvino_weight_format") or "int4_sym").strip().lower()
            want_gguf = export_format in {"gguf", "both", "all"}
            want_mlx = export_format in {"mlx", "both", "all"}
            want_openvino = export_format in {"openvino", "all"}
            gguf_outtype = params.get("gguf_outtype", "q8_0")  # q8_0 | bf16 | f16
            ollama_quantize = (params.get("ollama_quantize") or "q4_K_M").strip()
            auto_ollama = bool(params.get("auto_ollama_import", True)) and want_gguf
            cleanup_merged = bool(params.get("cleanup_merged", True))
            system_prompt = (params.get("system_prompt") or "").strip()
            temperature = float(params.get("temperature", 0.3))

            export_dir = EXPORTS_DIR / export_name
            export_dir.mkdir(parents=True, exist_ok=True)
            merged_dir = export_dir / "hf_merged"
            mlx_dir = export_dir / "apple_mlx"
            ov_dir = export_dir / "openvino_npu"
            gguf_file = export_dir / f"{export_name}-{gguf_outtype}.gguf"

            # --- STEP 1: Merge LoRA into Base Model ---
            self._log(
                f"Schritt 1/4: Lade Basismodell '{base_model_id}' (BF16, Low-RAM) und schmelze LoRA '{adapter_path.name}' ein..."
            )
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(str(adapter_path))
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map={"": "cpu"},
            )
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))
            merged_model = peft_model.merge_and_unload()

            merged_dir.mkdir(parents=True, exist_ok=True)
            self._log(f"Speichere verschmolzenes Modell nach {merged_dir} ...")
            merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))

            # Free RAM before running GGUF converter subprocess
            del merged_model, peft_model, base_model, tokenizer
            merged_model = peft_model = base_model = tokenizer = None
            free_cuda_memory()

            # --- STEP 2: Convert Hugging Face -> GGUF (if requested) ---
            with self._lock:
                self.state["status"] = "converting"
                self.state["step"] = 2

            size_gb = 0.0
            if want_gguf:
                converter = LLAMA_CPP_DIR / "convert_hf_to_gguf.py"
                if not converter.exists():
                    raise FileNotFoundError(
                        f"Konverter nicht gefunden unter {converter}. Bitte prüfen, ob llama.cpp installiert ist."
                    )

                self._log(
                    f"Schritt 2/4: Konvertiere nach GGUF ({gguf_outtype}) → {gguf_file.name} ..."
                )
                cmd = [
                    sys.executable,
                    str(converter),
                    str(merged_dir),
                    "--outfile",
                    str(gguf_file),
                    "--outtype",
                    gguf_outtype,
                ]
                env = dict(os.environ)
                gguf_py = LLAMA_CPP_DIR / "gguf-py"
                if gguf_py.exists():
                    env["PYTHONPATH"] = str(gguf_py) + os.pathsep + env.get("PYTHONPATH", "")

                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    timeout=1800,
                )
                if proc.returncode != 0:
                    err_tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-10:])
                    raise RuntimeError(f"GGUF-Konvertierung fehlgeschlagen:\n{err_tail}")

                size_gb = round(gguf_file.stat().st_size / (1024**3), 2)
                self._log(f"GGUF erfolgreich erstellt: {gguf_file.name} ({size_gb} GB)")
            else:
                self._log("Schritt 2/4: GGUF übersprungen (reiner Apple-MLX-Export gewählt).")

            # --- STEP 2b: Apple Silicon MLX Export (if requested) ---
            mlx_quantized_native = False
            if want_mlx:
                self._log("Erstelle Apple-Silicon-MLX-Paket (apple_mlx/)...")
                if mlx_dir.exists():
                    shutil.rmtree(mlx_dir, ignore_errors=True)
                converted_native = False
                if platform.system() == "Darwin":
                    try:
                        proc_mlx = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "mlx_lm.convert",
                                "--hf-path",
                                str(merged_dir),
                                "--mlx-path",
                                str(mlx_dir),
                                "-q",
                                "--q-bits",
                                str(mlx_bits),
                            ],
                            capture_output=True,
                            text=True,
                            timeout=1800,
                        )
                        if proc_mlx.returncode == 0 and mlx_dir.exists():
                            converted_native = True
                            mlx_quantized_native = True
                            self._log(f"Apple MLX ({mlx_bits}-Bit) nativ auf macOS erstellt: apple_mlx/")
                    except Exception:
                        converted_native = False

                if not converted_native:
                    # On Windows/Linux, Apple's Metal mlx binary is not available;
                    # package the clean BF16 Safetensors + Tokenizer directly as apple_mlx/ (natively readable by mlx-lm & LM Studio MLX on Mac)
                    # plus a 1-click macOS .command script for optional 4-bit MLX quantization on the Mac.
                    if not want_gguf and not want_openvino and cleanup_merged:
                        shutil.move(str(merged_dir), str(mlx_dir))
                    else:
                        shutil.copytree(str(merged_dir), str(mlx_dir))
                    self._log(
                        "Apple-MLX-Paket (BF16 Safetensors + Tokenizer) erstellt unter apple_mlx/ inkl. Mac-1-Klick-Skript."
                    )

                mac_cmd = f"""#!/bin/bash
# Doppelklick auf einem Apple Silicon Mac (M1/M2/M3/M4), um das Modell auf kompaktes {mlx_bits}-Bit Apple MLX zu quantisieren
cd "$(dirname "$0")"
echo "Prüfe mlx-lm..."
python3 -m pip install -q -U mlx-lm
echo "Quantisiere ./apple_mlx nach ./apple_mlx_{mlx_bits}bit ({mlx_bits}-Bit MLX)..."
python3 -m mlx_lm.convert --hf-path ./apple_mlx --mlx-path ./apple_mlx_{mlx_bits}bit -q --q-bits {mlx_bits}
echo "Fertig! Starte Test-Chat mit:"
echo "  python3 -m mlx_lm.generate --model ./apple_mlx_{mlx_bits}bit --prompt 'Hallo'"
read -p "Enter zum Schließen..."
"""
                (export_dir / "convert_to_mlx_4bit.command").write_text(mac_cmd, encoding="utf-8", newline="\n")

                mlx_guide = f"""# 🍎 Apple Silicon (MLX) Export: {export_name}

- **Ordner:** `apple_mlx/` (Safetensors + Tokenizer, kompatibel mit **Apple MLX / mlx-lm** & **LM Studio MLX** auf M1/M2/M3/M4 Macs)
- **Basismodell:** `{base_model_id}`
- **LoRA-Adapter:** `{adapter_path.name}`

## 1. Direkt auf dem Mac nutzen (ohne Umwandlung)
Kopiere den Ordner `apple_mlx/` auf deinen Mac und starte direkt:
```bash
pip install -U mlx-lm
python3 -m mlx_lm.generate --model ./apple_mlx --prompt "Stelle deine Fachfrage..."
```
Oder als lokalen OpenAI-kompatiblen Server auf dem Mac:
```bash
python3 -m mlx_lm.server --model ./apple_mlx --port 8080
```

## 2. Optional: Auf dem Mac in kompaktes {mlx_bits}-Bit Apple MLX umwandeln (~75 % kleiner & extrem schnell)
Einfach auf dem Mac **`convert_to_mlx_4bit.command`** doppelt anklicken (oder im Terminal):
```bash
python3 -m mlx_lm.convert --hf-path ./apple_mlx --mlx-path ./apple_mlx_{mlx_bits}bit -q --q-bits {mlx_bits}
```
Danach kannst du `apple_mlx_{mlx_bits}bit/` auch direkt in **LM Studio (macOS MLX Engine)** laden!
"""
                (export_dir / "ANLEITUNG_APPLE_MLX.md").write_text(mlx_guide, encoding="utf-8")
                if size_gb == 0.0 and mlx_dir.exists():
                    size_gb = round(
                        sum(f.stat().st_size for f in mlx_dir.rglob("*") if f.is_file()) / (1024**3),
                        2,
                    )

            # --- STEP 2c: Intel NPU / OpenVINO IR Export (INT4 symmetric for Intel Core Ultra NPU) ---
            openvino_exported_ir = False
            if want_openvino:
                self._log("Erstelle Intel-NPU / OpenVINO-IR-Modell (INT4 symmetrisch, group-size 128)...")
                if ov_dir.exists():
                    shutil.rmtree(ov_dir, ignore_errors=True)

                # Ensure optimum-intel[openvino] + nncf are installed in active .venv (non-admin)
                optimum_cli = Path(sys.executable).parent / ("optimum-cli.exe" if os.name == "nt" else "optimum-cli")
                if not optimum_cli.exists():
                    found_cli = shutil.which("optimum-cli")
                    if found_cli:
                        optimum_cli = Path(found_cli)
                if not optimum_cli.exists():
                    self._log("Installiere optimum-intel[openvino] & nncf in die lokale .venv (einmalig, ohne Admin)...")
                    pip_proc = subprocess.run(
                        [sys.executable, "-m", "pip", "install", "-q", "optimum-intel[openvino]", "nncf", "openvino-tokenizers"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=600,
                    )
                    if pip_proc.returncode == 0:
                        cand_cli = Path(sys.executable).parent / ("optimum-cli.exe" if os.name == "nt" else "optimum-cli")
                        if cand_cli.exists():
                            optimum_cli = cand_cli

                if optimum_cli.exists() and merged_dir.exists():
                    is_multimodal = any(
                        k in base_model.lower()
                        for k in ("gemma-4", "gemma4", "gemma-3", "gemma3", "-vl", "pixtral", "llava", "smolvlm")
                    )
                    ov_task = "image-text-to-text" if is_multimodal else "text-generation-with-past"
                    ov_cmd = [
                        str(optimum_cli),
                        "export",
                        "openvino",
                        "--model",
                        str(merged_dir),
                        "--task",
                        ov_task,
                    ]
                    if ov_weight_fmt == "int8":
                        ov_cmd.extend(["--weight-format", "int8"])
                        self._log("Konvertiere Safetensors → OpenVINO IR (INT8 für Intel Arc GPU & CPU)...")
                    else:
                        ov_cmd.extend(["--weight-format", "int4", "--sym", "--group-size", "128", "--ratio", "1.0"])
                        self._log("Konvertiere Safetensors → OpenVINO IR (INT4-sym für Intel Core Ultra NPU)...")
                    ov_cmd.append(str(ov_dir))
                    ov_proc = subprocess.run(
                        ov_cmd,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=2400,
                    )
                    if ov_proc.returncode == 0 and (ov_dir / "openvino_model.xml").exists():
                        openvino_exported_ir = True
                        ov_gb = round(
                            sum(f.stat().st_size for f in ov_dir.rglob("*") if f.is_file()) / (1024**3),
                            2,
                        )
                        if size_gb == 0.0:
                            size_gb = ov_gb
                        self._log(f"✅ OpenVINO-NPU-Modell erfolgreich erstellt: openvino_npu/ ({ov_gb} GB)")
                    else:
                        err_tail = "\n".join((ov_proc.stderr or ov_proc.stdout or "").splitlines()[-8:])
                        self._log(
                            f"Hinweis: Direkte OpenVINO-Konvertierung meldete ein Problem ({err_tail[:260]}). "
                            "Sichere Safetensors + 1-Klick-Konvertierungsskript in openvino_npu/."
                        )

                if not openvino_exported_ir and merged_dir.exists():
                    if ov_dir.exists():
                        shutil.rmtree(ov_dir, ignore_errors=True)
                    shutil.copytree(str(merged_dir), str(ov_dir))

                is_multimodal_bat = any(
                    k in base_model.lower()
                    for k in ("gemma-4", "gemma4", "gemma-3", "gemma3", "-vl", "pixtral", "llava", "smolvlm")
                )
                ov_task_bat = "image-text-to-text" if is_multimodal_bat else "text-generation-with-past"
                ov_bat = f"""@echo off
cd /d "%~dp0"
echo Konvertiere nach Intel NPU OpenVINO IR (INT4 symmetrisch)...
optimum-cli export openvino --model ./openvino_npu --task {ov_task_bat} --weight-format int4 --sym --group-size 128 --ratio 1.0 ./openvino_npu_ir
pause
"""
                (export_dir / "convert_to_openvino_npu.bat").write_text(ov_bat, encoding="utf-8")

                ov_guide = f"""# ⚡ Intel NPU / OpenVINO Export: {export_name}

- **Ordner:** `openvino_npu/` (OpenVINO IR INT4 symmetrisch, `--sym --group-size 128 --ratio 1.0` – optimiert für **Intel Core Ultra NPU**, Intel Arc iGPU & CPU)
- **Status:** `{"Fertiges OpenVINO IR (openvino_model.xml/.bin)" if openvino_exported_ir else "Merged Safetensors + convert_to_openvino_npu.bat"}`
- **Basismodell:** `{base_model_id}`
- **LoRA-Adapter:** `{adapter_path.name}`

## 1. Direkt auf der Intel NPU ausführen (`openvino-genai`)
```bash
pip install openvino-genai
```
```python
import openvino_genai as ov_genai

# "NPU" nutzt direkt die Intel Core Ultra NPU (alternativ "GPU" fuer Intel Arc oder "CPU")
pipe = ov_genai.LLMPipeline("./openvino_npu", "NPU")
print(pipe.generate("Stelle deine Fachfrage...", max_new_tokens=256))
```

## 2. Als lokalen OpenAI-kompatiblen Server (OpenVINO Model Server / OVMS)
Der Ordner `openvino_npu/` lässt sich direkt mit **OpenVINO Model Server (OVMS)** oder **OpenVINO GenAI** auf Laptops mit Intel Core Ultra NPU (Meteor Lake / Lunar Lake / Arrow Lake) betreiben.
"""
                (export_dir / "ANLEITUNG_INTEL_NPU_OPENVINO.md").write_text(ov_guide, encoding="utf-8")

            # --- STEP 3: Write Modelfile & Ollama/LM Studio Guide ---
            with self._lock:
                self.state["step"] = 3
                self.state["gguf_path"] = str(gguf_file)

            modelfile_lines = [
                f"FROM ./{gguf_file.name}",
                f"PARAMETER temperature {temperature}",
            ]
            if system_prompt:
                modelfile_lines.append(f'SYSTEM """\n{system_prompt}\n"""')
            modelfile_path = export_dir / "Modelfile"
            modelfile_path.write_text("\n".join(modelfile_lines) + "\n", encoding="utf-8")

            wants_quant = bool(
                ollama_quantize
                and ollama_quantize.lower() != "none"
                and gguf_outtype in {"bf16", "f16", "f32", "auto"}
            )
            ollama_cmd_str = f"ollama create {ollama_model} -f Modelfile"

            guide_text = f"""# Export-Anleitung: {export_name}

- **GGUF-Datei:** `{gguf_file}` ({size_gb} GB, Typ: `{gguf_outtype}`)
- **Basismodell:** `{base_model_id}`
- **LoRA-Adapter:** `{adapter_path.name}`

## 1. In Ollama importieren & starten
Öffne PowerShell in diesem Ordner (`cd "{export_dir}"`) und führe aus:
```powershell
{ollama_cmd_str}
ollama run {ollama_model}
```
Danach ist das Modell in allen Tools über die lokale Ollama-API (`http://localhost:11434`) als **`{ollama_model}`** verfügbar.

## 2. In LM Studio nutzen
1. Öffne LM Studio → **My Models** → **Import / Open Models Directory**.
2. Kopiere `{gguf_file.name}` in einen Unterordner (z. B. `local/{export_name}/{gguf_file.name}`).
3. Lade das Modell direkt in LM Studio Chat oder über den lokalen OpenAI-kompatiblen Server.

## 3. In llama.cpp nutzen (inkl. eigener Quantisierung)
```powershell
# Optional auf Q4_K_M verkleinern:
llama-quantize {gguf_file.name} {export_name}-Q4_K_M.gguf Q4_K_M

# OpenAI-kompatiblen Server starten:
llama-server -m {gguf_file.name} --host 0.0.0.0 --port 8080 -ngl 99
```

## 4. Rechenzentrum & Enterprise-Serving (vLLM, SGLang, TensorRT-LLM, SAP AI Core)
- **Full-Merged Safetensors:** Wenn beim Export *„Temporären hf_merged-Ordner löschen“* deaktiviert wurde, liegt der fertige Hugging-Face-Ordner unter `./hf_merged`:
  ```bash
  vllm serve ./hf_merged --served-model-name {ollama_model} --port 8000
  ```
- **Multi-LoRA (GPU-sparend für viele Fach-Adapter):** Nutze den Adapter unter `{adapter_path}` direkt mit `vllm serve {base_model_id} --enable-lora --lora-modules {ollama_model}={adapter_path}`.
"""
            (export_dir / "ANLEITUNG_OLLAMA_LMSTUDIO.md").write_text(guide_text, encoding="utf-8")
            self._log("Schritt 3/4: Modelfile & Anleitung (Ollama + LM Studio) erstellt.")

            # --- STEP 4: Optional Auto-Import into Ollama ---
            ollama_imported = False
            with self._lock:
                self.state["status"] = "importing"
                self.state["step"] = 4

            ollama_exe = shutil.which("ollama")
            if auto_ollama and ollama_exe:
                ansi_re = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")

                def _run_ollama_create(cmd: List[str]) -> tuple[bool, str]:
                    self._log(f"Schritt 4/4: Importiere direkt in Ollama ({' '.join(cmd[1:])})...")
                    proc = subprocess.run(
                        cmd,
                        cwd=str(export_dir),
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=900,
                    )
                    out_clean = ansi_re.sub("", (proc.stderr or proc.stdout or "")).strip()
                    return proc.returncode == 0, out_clean

                # Ollama only supports --quantize when importing from safetensors (hf_merged), not from GGUF!
                if wants_quant and merged_dir.exists():
                    sf_modelfile = export_dir / "Modelfile.safetensors"
                    sf_lines = [
                        "FROM ./hf_merged",
                        f"PARAMETER temperature {temperature}",
                    ]
                    if system_prompt:
                        sf_lines.append(f'SYSTEM """\n{system_prompt}\n"""')
                    sf_modelfile.write_text("\n".join(sf_lines) + "\n", encoding="utf-8")
                    ollama_cmd = [
                        ollama_exe,
                        "create",
                        ollama_model,
                        "-f",
                        "Modelfile.safetensors",
                        "--quantize",
                        ollama_quantize,
                    ]
                else:
                    ollama_cmd = [ollama_exe, "create", ollama_model, "-f", "Modelfile"]

                ok, err_txt = _run_ollama_create(ollama_cmd)

                # Ollama 0.40+ (u. a. Gemma 4 Safetensors) unterstützt nur int4/int8/nvfp4/mxfp4/mxfp8 statt q4_K_M/q8_0
                if not ok and wants_quant and "unsupported --quantize" in err_txt.lower() and merged_dir.exists():
                    q_low = ollama_quantize.lower()
                    mapped_q = "int4" if ("q4" in q_low or "4" in q_low) else "int8"
                    self._log(
                        f"Ollama-Version unterstützt '{ollama_quantize}' nicht für Safetensors → wechsle automatisch auf '--quantize {mapped_q}'..."
                    )
                    retry_cmd = [
                        ollama_exe,
                        "create",
                        ollama_model,
                        "-f",
                        "Modelfile.safetensors",
                        "--quantize",
                        mapped_q,
                    ]
                    ok, err_txt = _run_ollama_create(retry_cmd)

                # Letzter Fallback: bereits erzeugte GGUF-Datei direkt ohne --quantize importieren
                if not ok and wants_quant and gguf_file.exists():
                    self._log(
                        "Safetensors-Quantisierung fehlgeschlagen → importiere stattdessen die fertige GGUF-Datei (Modelfile)..."
                    )
                    ok, err_txt = _run_ollama_create([ollama_exe, "create", ollama_model, "-f", "Modelfile"])

                if ok:
                    ollama_imported = True
                    self._log(
                        f"Fertig! Modell '{ollama_model}' ist sofort in Ollama verfügbar (ollama run {ollama_model})."
                    )
                else:
                    self._log(
                        f"Hinweis: GGUF ist fertig, aber Ollama-Import meldete: {err_txt[:300]} (Du kannst '{ollama_cmd_str}' manuell ausführen)."
                    )
            else:
                self._log("Schritt 4/4: Fertig! GGUF + Modelfile + Anleitung liegen im Export-Ordner bereit.")

            # Clean up temporary hf_merged AFTER Ollama import has finished
            if cleanup_merged and merged_dir.exists():
                shutil.rmtree(merged_dir, ignore_errors=True)
                sf_mf = export_dir / "Modelfile.safetensors"
                if sf_mf.exists():
                    sf_mf.unlink(missing_ok=True)
                self._log("Temporären hf_merged-Ordner gelöscht (Speicherplatz auf E: freigegeben).")

            meta = {
                "export_name": export_name,
                "export_format": export_format,
                "has_mlx": want_mlx and mlx_dir.exists(),
                "mlx_dir": str(mlx_dir) if (want_mlx and mlx_dir.exists()) else "",
                "mlx_quantized_native": mlx_quantized_native,
                "has_openvino": want_openvino and ov_dir.exists(),
                "openvino_dir": str(ov_dir) if (want_openvino and ov_dir.exists()) else "",
                "openvino_exported_ir": openvino_exported_ir,
                "base_model": base_model_id,
                "adapter_name": adapter_path.name,
                "gguf_file": str(gguf_file) if (want_gguf and gguf_file.exists()) else "",
                "gguf_outtype": gguf_outtype if want_gguf else "",
                "ollama_model": ollama_model if want_gguf else "",
                "ollama_imported": ollama_imported,
                "ollama_command": ollama_cmd_str if want_gguf else "",
                "size_gb": size_gb,
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            (export_dir / "export_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            with self._lock:
                self.state["status"] = "completed"
                self.state["elapsed_sec"] = round(
                    time.time() - (self.state["started_at"] or time.time()), 1
                )
        except Exception as e:
            err_type = type(e).__name__
            err_detail = f"{err_type}: {e}" if str(e) else err_type
            print(traceback.format_exc(), flush=True)
            self._log(f"Export-Fehler: {err_detail}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = err_detail
        finally:
            if merged_model is not None:
                del merged_model
            if peft_model is not None:
                del peft_model
            if base_model is not None:
                del base_model
            if tokenizer is not None:
                del tokenizer
            free_cuda_memory()


export_service = ExportService()
