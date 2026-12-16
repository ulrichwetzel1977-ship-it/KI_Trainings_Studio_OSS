import json
import re
import threading
import time
from typing import Any, Dict, List, Optional

from .dataset_manager import read_dataset, write_dataset
from .device_utils import build_model_load_kwargs
from .gpu_monitor import free_cuda_memory

LANGUAGE_LABELS: Dict[str, str] = {
    "en": "English",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
    "pl": "Polish",
}


class DatasetTranslatorService:
    """Translates JSONL Q&A datasets into one or more target languages using a local LLM."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | running | completed | stopped | error
            "source_dataset": "",
            "target_dataset": "",
            "target_languages": [],
            "total_tasks": 0,
            "completed_tasks": 0,
            "written_entries": 0,
            "message": "",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state, logs=list(self.state["logs"][-50:]))

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._log("Abbruch angefordert – stoppe nach dem aktuellen Eintrag...")
        return self.get_status()

    def start_translation(
        self,
        source_dataset: str,
        target_languages: List[str],
        target_dataset: str,
        append: bool = False,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        unload_callback=None,
    ) -> Dict[str, Any]:
        langs = [l.strip() for l in target_languages if l.strip()]
        if not langs:
            raise ValueError("Bitte mindestens eine Zielsprache auswählen.")

        rows = read_dataset(source_dataset)
        if not rows:
            raise ValueError(f"Datensatz '{source_dataset}' enthält keine Einträge.")

        with self._lock:
            if self.state["status"] == "running":
                raise RuntimeError("Es läuft bereits eine Übersetzung.")
            self._stop_event.clear()
            self.state = {
                "status": "running",
                "source_dataset": source_dataset,
                "target_dataset": target_dataset,
                "target_languages": langs,
                "total_tasks": len(rows) * len(langs),
                "completed_tasks": 0,
                "written_entries": 0,
                "message": "Starte lokale KI-Übersetzung...",
                "error": None,
                "logs": [],
            }

        self._thread = threading.Thread(
            target=self._run,
            args=(rows, langs, target_dataset, append, model_id, unload_callback),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def _run(
        self,
        rows: List[Dict[str, Any]],
        langs: List[str],
        target_dataset: str,
        append: bool,
        model_id: str,
        unload_callback,
    ) -> None:
        model = None
        tokenizer = None
        translated_rows: List[Dict[str, Any]] = []

        try:
            if unload_callback:
                unload_callback()
            free_cuda_memory()

            model_kwargs, accel, eff_q = build_model_load_kwargs(model_id, "4bit_nf4")
            self._log(f"Lade Übersetzungsmodell {model_id} ({eff_q}) auf {accel['vendor']}...")
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            model.eval()
            self._log(
                f"Modell geladen. Übersetze {len(rows)} Einträge in {len(langs)} Sprache(n)..."
            )

            done = 0
            for lang in langs:
                if self._stop_event.is_set():
                    break
                lang_name = LANGUAGE_LABELS.get(lang.lower(), lang)
                self._log(f"--- Zielsprache: {lang_name} ({lang}) ---")

                for idx, row in enumerate(rows, start=1):
                    if self._stop_event.is_set():
                        break
                    tr = self._translate_pair(row, lang_name, lang, model, tokenizer)
                    if tr:
                        translated_rows.append(tr)
                    done += 1
                    with self._lock:
                        self.state["completed_tasks"] = done
                        self.state["written_entries"] = len(translated_rows)
                    self._log(
                        f"[{lang}] Eintrag {idx}/{len(rows)} übersetzt ({done}/{self.state['total_tasks']})"
                    )

            if translated_rows:
                res = write_dataset(target_dataset, translated_rows, append=append)
                self._log(
                    f"Gespeichert: {res['written']} übersetzte Einträge in {res['name']}."
                )

            with self._lock:
                self.state["status"] = "stopped" if self._stop_event.is_set() else "completed"
        except Exception as e:
            self._log(f"Fehler bei der Übersetzung: {e}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = str(e)
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            free_cuda_memory()

    def _translate_pair(
        self,
        row: Dict[str, Any],
        lang_name: str,
        lang_code: str,
        model: Any,
        tokenizer: Any,
    ) -> Optional[Dict[str, Any]]:
        import torch

        payload = {
            "user": row.get("user", ""),
            "assistant": row.get("assistant", ""),
        }
        if row.get("system"):
            payload["system"] = row["system"]

        prompt_text = (
            f"You are a precise technical translator.\n"
            f"Translate all values of the following JSON object naturally and accurately into {lang_name}.\n"
            f"Keep technical identifiers, code, transaction codes, SAP Notes, and markdown formatting intact.\n"
            f"Return ONLY a valid JSON object with the exact same keys.\n\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )

        messages = [{"role": "user", "content": prompt_text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1100,
                do_sample=False,
            )
        decoded = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

        obj_match = re.search(r"\{.*\}", decoded, re.DOTALL)
        if not obj_match:
            return None
        try:
            parsed = json.loads(obj_match.group(0))
            user_tr = str(parsed.get("user", "")).strip()
            asst_tr = str(parsed.get("assistant", "")).strip()
            if not user_tr or not asst_tr:
                return None
            meta = dict(row.get("meta") or {})
            meta["lang"] = lang_code
            meta["translated"] = True
            return {
                "system": str(parsed.get("system", row.get("system", ""))).strip(),
                "user": user_tr,
                "assistant": asst_tr,
                "meta": meta,
            }
        except Exception:
            return None


translator_service = DatasetTranslatorService()
