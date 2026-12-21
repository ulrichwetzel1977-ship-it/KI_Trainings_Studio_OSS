import io
import json
import re
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image, ImageOps

from .config import VLM_ADAPTERS_DIR, VLM_DATASETS_DIR
from .device_utils import build_model_load_kwargs, detect_accelerator
from .gpu_monitor import free_cuda_memory

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def _safe_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip()).strip("_")
    return clean or f"vlm_{datetime.now().strftime('%Y%m%d_%H%M')}"


def _dataset_file(use_case_id: str) -> Path:
    safe = _safe_name(use_case_id)
    VLM_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    return VLM_DATASETS_DIR / f"{safe}.jsonl"


def list_vlm_annotations(use_case_id: str) -> List[Dict[str, Any]]:
    path = _dataset_file(use_case_id)
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _write_vlm_annotations(use_case_id: str, rows: List[Dict[str, Any]]) -> None:
    path = _dataset_file(use_case_id)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_vlm_annotation(
    use_case_id: str,
    image_path: str,
    user_prompt: str,
    assistant: str,
    system_prompt: str = "",
    case_id: str = "",
    case_title: str = "",
    structured_fields: Optional[Dict[str, str]] = None,
    source_report: str = "",
) -> Dict[str, Any]:
    norm_img = str(Path(image_path).resolve())
    rows = list_vlm_annotations(use_case_id)
    entry: Dict[str, Any] = {
        "image": norm_img,
        "system": system_prompt.strip(),
        "user": user_prompt.strip(),
        "assistant": assistant.strip(),
        "case_id": (case_id or "").strip(),
        "case_title": (case_title or "").strip(),
        "structured_fields": structured_fields or {},
        "source_report": (source_report or "").strip(),
        "updated": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    updated = False
    for i, r in enumerate(rows):
        try:
            if str(Path(r.get("image", "")).resolve()) == norm_img:
                rows[i] = entry
                updated = True
                break
        except Exception:
            continue
    if not updated:
        rows.append(entry)
    _write_vlm_annotations(use_case_id, rows)
    return {"ok": True, "count": len(rows), "entry": entry}


def list_vlm_cases(use_case_id: str) -> List[Dict[str, Any]]:
    """Group all saved VLM annotations by damage case (e.g. 30-40 photos belonging to one report)."""
    rows = list_vlm_annotations(use_case_id)
    grouped: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        cid = (r.get("case_id") or "").strip() or "_einzelfotos"
        ctitle = (r.get("case_title") or "").strip() or (
            "Einzelfotos (ohne Fall-Zuordnung)" if cid == "_einzelfotos" else cid
        )
        if cid not in grouped:
            grouped[cid] = {
                "case_id": cid,
                "case_title": ctitle,
                "source_report": r.get("source_report", ""),
                "photo_count": 0,
                "updated": r.get("updated", ""),
                "photos": [],
            }
        g = grouped[cid]
        g["photo_count"] += 1
        if r.get("updated", "") > g["updated"]:
            g["updated"] = r.get("updated", "")
        if r.get("source_report") and not g["source_report"]:
            g["source_report"] = r.get("source_report")
        img_p = r.get("image", "")
        g["photos"].append(
            {
                "path": img_p,
                "name": Path(img_p).name if img_p else "",
                "exists": bool(img_p and Path(img_p).exists()),
                "annotated": bool(r.get("assistant")),
                "user": r.get("user", ""),
                "user_prompt": r.get("user", ""),
                "assistant": r.get("assistant", ""),
                "system": r.get("system", ""),
                "case_id": r.get("case_id", ""),
                "case_title": r.get("case_title", ""),
                "structured_fields": r.get("structured_fields") or {},
                "source_report": r.get("source_report", ""),
            }
        )
    return sorted(grouped.values(), key=lambda x: x["updated"], reverse=True)


def delete_vlm_annotation(use_case_id: str, image_path: str) -> Dict[str, Any]:
    norm_img = str(Path(image_path).resolve())
    rows = [
        r
        for r in list_vlm_annotations(use_case_id)
        if str(Path(r.get("image", "")).resolve()) != norm_img
    ]
    _write_vlm_annotations(use_case_id, rows)
    return {"ok": True, "count": len(rows)}


def scan_vlm_photos(folder_path: str, use_case_id: str) -> Dict[str, Any]:
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Foto-Ordner nicht gefunden: {folder_path}")

    ann_map: Dict[str, Dict[str, Any]] = {}
    for r in list_vlm_annotations(use_case_id):
        try:
            ann_map[str(Path(r["image"]).resolve())] = r
        except Exception:
            continue

    photos: List[Dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        norm = str(p.resolve())
        ann = ann_map.get(norm)
        photos.append(
            {
                "path": norm,
                "name": p.name,
                "rel_path": str(p.relative_to(root)).replace("\\", "/"),
                "annotated": bool(ann and ann.get("assistant")),
                "user": ann.get("user", "") if ann else "",
                "user_prompt": ann.get("user", "") if ann else "",
                "assistant": ann.get("assistant", "") if ann else "",
                "system": ann.get("system", "") if ann else "",
                "case_id": ann.get("case_id", "") if ann else "",
                "case_title": ann.get("case_title", "") if ann else "",
                "structured_fields": (ann.get("structured_fields") or {}) if ann else {},
                "source_report": ann.get("source_report", "") if ann else "",
            }
        )

    annotated_count = sum(1 for x in photos if x["annotated"])
    return {
        "folder_path": str(root),
        "use_case_id": use_case_id,
        "total_photos": len(photos),
        "annotated_in_folder": annotated_count,
        "total_annotations": len(ann_map),
        "photos": photos,
        "images": photos,
    }


def list_vlm_adapters() -> List[Dict[str, Any]]:
    VLM_ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for folder in sorted(VLM_ADAPTERS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        meta_file = folder / "vlm_meta.json"
        if not meta_file.exists():
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        items.append(
            {
                "name": folder.name,
                "path": str(folder),
                "use_case_id": meta.get("use_case_id", ""),
                "base_model": meta.get("base_model", ""),
                "num_samples": meta.get("num_samples", 0),
                "epochs": meta.get("epochs", 0),
                "final_loss": meta.get("final_loss"),
                "created": meta.get("created", ""),
            }
        )
    return items


def delete_vlm_adapter(name: str) -> Dict[str, Any]:
    safe = Path(name).name
    target = (VLM_ADAPTERS_DIR / safe).resolve()
    if target.parent != VLM_ADAPTERS_DIR.resolve() or not target.exists():
        raise FileNotFoundError(f"VLM-Adapter '{name}' nicht gefunden.")
    shutil.rmtree(target)
    return {"ok": True, "deleted": safe}


def _load_vlm_model_and_processor(base_model: str, quantization: str = "4bit_nf4"):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_kwargs, accel, eff_q = build_model_load_kwargs(base_model, quantization)
    processor = AutoProcessor.from_pretrained(base_model)
    model = AutoModelForImageTextToText.from_pretrained(base_model, **model_kwargs)
    return model, processor, accel, eff_q


def _prepare_pil_image(img: Image.Image, max_side: int = 768) -> Image.Image:
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    img = img.convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    return img


class VlmInferenceService:
    """Runs multimodal image+text inference (auto-drafting training reports & live damage analysis)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model: Any = None
        self._processor: Any = None
        self._loaded_base: Optional[str] = None
        self._loaded_adapter: Optional[str] = None

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._processor is not None:
                del self._processor
                self._processor = None
            self._loaded_base = None
            self._loaded_adapter = None
        free_cuda_memory()

    def _ensure_loaded(self, base_model: str, adapter_path: Optional[str] = None) -> None:
        adapter_norm = str(Path(adapter_path)) if adapter_path else None
        with self._lock:
            if (
                self._model is not None
                and self._loaded_base == base_model
                and self._loaded_adapter == adapter_norm
            ):
                return

        self.unload()
        model, processor, _, _ = _load_vlm_model_and_processor(base_model, "4bit_nf4")
        if adapter_norm and Path(adapter_norm).exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_norm)
        model.eval()

        with self._lock:
            self._model = model
            self._processor = processor
            self._loaded_base = base_model
            self._loaded_adapter = adapter_norm

    def analyze_image(
        self,
        base_model: str,
        image: Image.Image,
        prompt: str,
        system_prompt: str = "",
        adapter_path: Optional[str] = None,
        max_new_tokens: int = 600,
        temperature: float = 0.3,
    ) -> str:
        import torch

        self._ensure_loaded(base_model, adapter_path)
        pil_img = _prepare_pil_image(image, max_side=768)

        messages: List[Dict[str, Any]] = []
        if system_prompt.strip():
            messages.append(
                {"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]}
            )
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt.strip()},
                ],
            }
        )

        with self._lock:
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(self._model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            input_len = inputs["input_ids"].shape[-1]
            do_sample = temperature > 0.01
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9

            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kwargs)

            tokenizer = getattr(self._processor, "tokenizer", self._processor)
            reply = tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()
        return reply

    def _generate_text_only(
        self,
        base_model: str,
        messages: List[Dict[str, Any]],
        adapter_path: Optional[str] = None,
        max_new_tokens: int = 900,
        temperature: float = 0.25,
    ) -> str:
        import torch

        self._ensure_loaded(base_model, adapter_path)
        with self._lock:
            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            inputs = {
                k: v.to(self._model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            input_len = inputs["input_ids"].shape[-1]
            do_sample = temperature > 0.01
            gen_kwargs: Dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
            if do_sample:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9
            with torch.no_grad():
                out = self._model.generate(**inputs, **gen_kwargs)
            tokenizer = getattr(self._processor, "tokenizer", self._processor)
            return tokenizer.decode(out[0][input_len:], skip_special_tokens=True).strip()

    def analyze_case_images(
        self,
        base_model: str,
        images_with_names: List[tuple[str, Image.Image]],
        prompt: str,
        system_prompt: str = "",
        adapter_path: Optional[str] = None,
        consolidate: bool = True,
        max_new_tokens: int = 600,
        temperature: float = 0.25,
    ) -> Dict[str, Any]:
        """Analyze 1..40 damage photos sequentially (VRAM-safe) and optionally synthesize one consolidated expert report."""
        per_photo: List[Dict[str, str]] = []
        total = len(images_with_names)
        for idx, (fname, img) in enumerate(images_with_names, start=1):
            p_text = (
                f"Foto {idx}/{total} ({fname}): {prompt.strip()}"
                if total > 1
                else prompt.strip()
            )
            ans = self.analyze_image(
                base_model=base_model,
                image=img,
                prompt=p_text,
                system_prompt=system_prompt,
                adapter_path=adapter_path,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            per_photo.append({"index": str(idx), "name": fname, "analysis": ans})

        consolidated = ""
        if consolidate and total > 1:
            joined = "\n\n".join(
                f"### Foto {p['index']}: {p['name']}\n{p['analysis']}" for p in per_photo
            )
            synth_msgs: List[Dict[str, Any]] = []
            if system_prompt.strip():
                synth_msgs.append(
                    {"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]}
                )
            synth_msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"Erstelle aus den folgenden {total} Einzel-Fotobefunden ein konsolidiertes, "
                                f"widerspruchsfreies Gesamt-Schadensgutachten mit:\n"
                                f"1. Betroffene Bauteile & Positionen (mit Foto-Nummern)\n"
                                f"2. Schadensbilder & Indikatoren\n"
                                f"3. Benötigte / ersetzte Teile (Stückliste)\n"
                                f"4. Erforderliche / durchgeführte Arbeitsschritte\n"
                                f"5. Gesamtbewertung & Kosteneinschätzung\n\n"
                                f"{joined[:14000]}"
                            ),
                        }
                    ],
                }
            )
            consolidated = self._generate_text_only(
                base_model=base_model,
                messages=synth_msgs,
                adapter_path=adapter_path,
                max_new_tokens=1000,
                temperature=temperature,
            )

        reply = consolidated if consolidated else (per_photo[0]["analysis"] if per_photo else "")
        return {
            "total_photos": total,
            "per_photo": per_photo,
            "consolidated_report": consolidated,
            "reply": reply,
        }

    def followup_chat(
        self,
        base_model: str,
        report_context: str,
        history: List[Dict[str, str]],
        question: str,
        system_prompt: str = "",
        adapter_path: Optional[str] = None,
        max_new_tokens: int = 700,
        temperature: float = 0.25,
    ) -> str:
        """Interactive follow-up Q&A on previously analyzed damage photos / consolidated report."""
        msgs: List[Dict[str, Any]] = []
        sys_txt = (
            (system_prompt.strip() + "\n\n" if system_prompt.strip() else "")
            + "Du beantwortest Rückfragen zu dem folgenden analysierten Schadensfall / Gutachten. "
            + "Beziehe dich präzise auf die Foto-Befunde, Bauteile, Indikatoren, Teile und Arbeiten.\n\n"
            + f"=== ANALYSE-KONTEXT ===\n{report_context[:12000]}"
        )
        msgs.append({"role": "system", "content": [{"type": "text", "text": sys_txt}]})
        for turn in history[-8:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
        msgs.append({"role": "user", "content": [{"type": "text", "text": question.strip()}]})
        return self._generate_text_only(
            base_model=base_model,
            messages=msgs,
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )


class VlmTrainerService:
    """Trains multimodal VLM LoRA adapters on (Image + Prompt -> Structured Report) datasets."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | loading | training | saving | completed | stopped | error
            "use_case_id": "",
            "model_id": "",
            "adapter_name": "",
            "current_step": 0,
            "total_steps": 0,
            "current_epoch": 0,
            "total_epochs": 0,
            "latest_loss": None,
            "loss_history": [],
            "started_at": None,
            "elapsed_sec": 0.0,
            "message": "Bereit für VLM-Training.",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(
                self.state,
                loss_history=list(self.state["loss_history"]),
                logs=list(self.state["logs"][-60:]),
            )
            if st["status"] in {"loading", "training", "saving"} and st["started_at"]:
                st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
            return st

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop_training(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._log("Stopp-Signal gesendet – beende nach aktuellem Step...")
        return self.get_status()

    def start_training(self, params: Dict[str, Any], unload_callback=None) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] in {"loading", "training", "saving"}:
                raise RuntimeError("Es läuft bereits ein VLM-Training.")
            self._stop_event.clear()
            adapter_name = _safe_name(params.get("adapter_name", "vlm_adapter_v1"))
            self.state = {
                "status": "loading",
                "use_case_id": params["use_case_id"],
                "model_id": params["model_id"],
                "adapter_name": adapter_name,
                "current_step": 0,
                "total_steps": 0,
                "current_epoch": 0,
                "total_epochs": int(params.get("epochs", 3)),
                "latest_loss": None,
                "loss_history": [],
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "message": "Bereite VLM-Datensatz & GPU vor...",
                "error": None,
                "logs": [],
            }

        params = dict(params, adapter_name=adapter_name)
        self._thread = threading.Thread(
            target=self._run, args=(params, unload_callback), daemon=True
        )
        self._thread.start()
        return self.get_status()

    def _run(self, params: Dict[str, Any], unload_callback) -> None:
        model = None
        processor = None
        try:
            if unload_callback:
                unload_callback()
            vlm_inference.unload()
            free_cuda_memory()

            import torch
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

            use_case_id = params["use_case_id"]
            rows = [
                r
                for r in list_vlm_annotations(use_case_id)
                if r.get("image") and Path(r["image"]).exists() and r.get("assistant")
            ]
            if not rows:
                raise ValueError(
                    f"Keine gültigen annotierten Bilder für '{use_case_id}' gefunden. "
                    "Bitte zuerst mindestens ein paar Fotos im Bild-Gutachten-Editor beschriften und speichern."
                )

            model_id = params["model_id"]
            quant = params.get("quantization", "4bit_nf4")
            epochs = max(1, int(params.get("epochs", 3)))
            grad_accum = max(1, int(params.get("grad_accum", 4)))
            lr = float(params.get("learning_rate", 1.5e-4))
            lora_r = int(params.get("lora_r", 16))
            lora_alpha = int(params.get("lora_alpha", 32))
            max_side = int(params.get("max_image_size", 512))

            self._log(
                f"Datensatz geladen: {len(rows)} annotierte Fotos für '{use_case_id}'."
            )
            self._log(f"Lade VLM ({quant}): {model_id} ...")

            model, processor, accel, eff_q = _load_vlm_model_and_processor(model_id, quant)
            self._log(f"VLM geladen ({eff_q} auf {accel['vendor']}). Bereite LoRA vor...")

            if quant in {"4bit_nf4", "4bit_fp4", "8bit"} and accel["supports_bnb_4bit"]:
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
            else:
                if hasattr(model, "gradient_checkpointing_enable"):
                    model.gradient_checkpointing_enable()

            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules="all-linear",
            )
            model = get_peft_model(model, lora_cfg)
            model.train()

            optimizer = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=lr
            )
            total_steps = len(rows) * epochs
            with self._lock:
                self.state["status"] = "training"
                self.state["total_steps"] = total_steps

            self._log(
                f"VLM-Training gestartet ({epochs} Epochen, {total_steps} Foto-Steps, Grad. Accum {grad_accum})."
            )

            global_step = 0
            optimizer.zero_grad()

            for epoch in range(1, epochs + 1):
                if self._stop_event.is_set():
                    break
                with self._lock:
                    self.state["current_epoch"] = epoch

                for idx, row in enumerate(rows, start=1):
                    if self._stop_event.is_set():
                        break

                    pil_img = _prepare_pil_image(Image.open(row["image"]), max_side=max_side)
                    prompt_msgs: List[Dict[str, Any]] = []
                    if row.get("system"):
                        prompt_msgs.append(
                            {"role": "system", "content": [{"type": "text", "text": row["system"]}]}
                        )
                    prompt_msgs.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": pil_img},
                                {"type": "text", "text": row.get("user", "Analysiere dieses Bild.")},
                            ],
                        }
                    )
                    full_msgs = prompt_msgs + [
                        {"role": "assistant", "content": [{"type": "text", "text": row["assistant"]}]}
                    ]

                    prompt_inputs = processor.apply_chat_template(
                        prompt_msgs,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    full_inputs = processor.apply_chat_template(
                        full_msgs,
                        add_generation_prompt=False,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )

                    prompt_len = prompt_inputs["input_ids"].shape[-1]
                    labels = full_inputs["input_ids"].clone()
                    labels[:, :prompt_len] = -100

                    batch = {
                        k: v.to(model.device) if hasattr(v, "to") else v
                        for k, v in full_inputs.items()
                    }
                    batch["labels"] = labels.to(model.device)

                    outputs = model(**batch)
                    loss = outputs.loss / grad_accum
                    loss.backward()

                    if (idx % grad_accum == 0) or (idx == len(rows)):
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                        optimizer.zero_grad()

                    global_step += 1
                    loss_val = round(float(outputs.loss.item()), 4)
                    with self._lock:
                        self.state["current_step"] = global_step
                        self.state["latest_loss"] = loss_val
                        self.state["loss_history"].append(
                            {"step": global_step, "epoch": epoch, "loss": loss_val}
                        )
                    self._log(
                        f"Epoche {epoch}/{epochs} | Step {global_step}/{total_steps} | Loss: {loss_val:.4f}"
                    )

            with self._lock:
                self.state["status"] = "saving"
            out_dir = VLM_ADAPTERS_DIR / params["adapter_name"]
            out_dir.mkdir(parents=True, exist_ok=True)
            self._log(f"Speichere VLM-LoRA-Adapter nach {out_dir} ...")
            model.save_pretrained(str(out_dir))
            processor.save_pretrained(str(out_dir))

            meta = {
                "adapter_name": params["adapter_name"],
                "use_case_id": use_case_id,
                "base_model": model_id,
                "num_samples": len(rows),
                "epochs": self.state["current_epoch"],
                "final_loss": self.state["latest_loss"],
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            (out_dir / "vlm_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            with self._lock:
                self.state["status"] = "stopped" if self._stop_event.is_set() else "completed"
                self.state["elapsed_sec"] = round(
                    time.time() - (self.state["started_at"] or time.time()), 1
                )
            self._log(f"Fertig! VLM-Adapter '{params['adapter_name']}' gespeichert.")
        except Exception as e:
            err_type = type(e).__name__
            err_detail = f"{err_type}: {e}" if str(e) else err_type
            print(traceback.format_exc(), flush=True)
            self._log(f"VLM-Trainingsfehler: {err_detail}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = err_detail
        finally:
            if model is not None:
                del model
            if processor is not None:
                del processor
            free_cuda_memory()


vlm_inference = VlmInferenceService()
vlm_trainer = VlmTrainerService()
