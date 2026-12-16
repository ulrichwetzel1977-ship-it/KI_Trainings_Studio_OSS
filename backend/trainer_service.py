import json
import re
import shutil
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ADAPTERS_DIR, DATASETS_DIR, LEGACY_ADAPTER_DIR
from .device_utils import build_model_load_kwargs
from .gpu_monitor import DEFAULT_KWH_PRICE_EUR, free_cuda_memory, sample_power_watts


def _safe_adapter_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\-]", "_", name.strip()).strip("_")
    return clean or f"lora_{datetime.now().strftime('%Y%m%d_%H%M')}"


def list_adapters() -> List[Dict[str, Any]]:
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    adapters: List[Dict[str, Any]] = []

    candidates: List[Path] = []
    if LEGACY_ADAPTER_DIR.exists() and (LEGACY_ADAPTER_DIR / "adapter_config.json").exists():
        candidates.append(LEGACY_ADAPTER_DIR)

    for p in sorted(ADAPTERS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.is_dir() and (p / "adapter_config.json").exists():
            candidates.append(p)

    for p in candidates:
        meta_file = p / "training_meta.json"
        meta: Dict[str, Any] = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        cfg_file = p / "adapter_config.json"
        base_model = meta.get("base_model", "")
        if not base_model and cfg_file.exists():
            try:
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                base_model = cfg.get("base_model_name_or_path", "Qwen/Qwen2.5-3B-Instruct")
            except Exception:
                base_model = "Qwen/Qwen2.5-3B-Instruct"

        stat = p.stat()
        adapters.append(
            {
                "name": p.name,
                "path": str(p),
                "base_model": base_model,
                "dataset": meta.get("dataset", "unbekannt"),
                "epochs": meta.get("epochs"),
                "final_loss": meta.get("final_loss"),
                "energy": meta.get("energy"),
                "created": meta.get(
                    "created", datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
                ),
            }
        )
    return adapters


def delete_adapter(name: str) -> Dict[str, Any]:
    """Safely delete a saved LoRA adapter directory."""
    safe = Path(name).name
    target: Optional[Path] = None
    if LEGACY_ADAPTER_DIR.exists() and LEGACY_ADAPTER_DIR.name == safe:
        target = LEGACY_ADAPTER_DIR.resolve()
    else:
        cand = (ADAPTERS_DIR / safe).resolve()
        if cand.parent == ADAPTERS_DIR.resolve() and cand.exists() and cand.is_dir():
            target = cand

    if target is None or not target.exists():
        raise FileNotFoundError(f"LoRA-Adapter '{name}' nicht gefunden.")

    shutil.rmtree(target)
    return {"ok": True, "deleted": safe}


def _find_latest_checkpoint(adapter_dir: Path) -> Optional[Path]:
    """Find the highest-step checkpoint-* directory inside an adapter folder."""
    if not adapter_dir.exists() or not adapter_dir.is_dir():
        return None
    ckpts: List[tuple[int, Path]] = []
    for p in adapter_dir.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            suffix = p.name.split("-", 1)[1]
            if suffix.isdigit():
                ckpts.append((int(suffix), p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda x: x[0], reverse=True)
    return ckpts[0][1]


def list_resumable_checkpoints() -> List[Dict[str, Any]]:
    """Return all paused or crash-interrupted trainings that have a valid checkpoint-* on disk."""
    ADAPTERS_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for folder in sorted(ADAPTERS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not folder.is_dir():
            continue
        cfg_path = folder / "training_checkpoint_config.json"
        latest_ckpt = _find_latest_checkpoint(folder)
        if not cfg_path.exists() or latest_ckpt is None:
            continue
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        step = int(cfg.get("last_step") or 0)
        total_steps = int(cfg.get("total_steps") or 0)
        epoch = float(cfg.get("last_epoch") or 0.0)
        latest_loss = cfg.get("latest_loss")

        state_file = latest_ckpt / "trainer_state.json"
        if state_file.exists():
            try:
                ts = json.loads(state_file.read_text(encoding="utf-8"))
                step = int(ts.get("global_step") or step)
                total_steps = int(ts.get("max_steps") or total_steps)
                epoch = round(float(ts.get("epoch") or epoch), 2)
                for entry in reversed(ts.get("log_history") or []):
                    if "loss" in entry:
                        latest_loss = round(float(entry["loss"]), 4)
                        break
            except Exception:
                pass

        pct = min(100, round((step / total_steps) * 100)) if total_steps > 0 else 0
        raw_status = cfg.get("status", "interrupted")
        items.append(
            {
                "adapter_name": folder.name,
                "model_id": cfg.get("model_id", ""),
                "dataset": cfg.get("dataset", ""),
                "quantization": cfg.get("quantization", "4bit_nf4"),
                "epochs": cfg.get("epochs", 2),
                "step": step,
                "total_steps": total_steps,
                "percent": pct,
                "epoch": epoch,
                "latest_loss": latest_loss,
                "status": "paused" if raw_status == "paused" else "interrupted",
                "checkpoint_name": latest_ckpt.name,
                "updated_at": cfg.get(
                    "updated_at",
                    datetime.fromtimestamp(latest_ckpt.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                ),
            }
        )
    return items


def delete_resumable_checkpoint(adapter_name: str) -> Dict[str, Any]:
    """Delete temporary checkpoint-* folders and checkpoint config for an adapter."""
    safe = Path(adapter_name).name
    folder = (ADAPTERS_DIR / safe).resolve()
    if folder.parent != ADAPTERS_DIR.resolve() or not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Checkpoint für '{adapter_name}' nicht gefunden.")

    for p in list(folder.iterdir()):
        if p.is_dir() and p.name.startswith("checkpoint-"):
            shutil.rmtree(p, ignore_errors=True)
    cfg_path = folder / "training_checkpoint_config.json"
    if cfg_path.exists():
        cfg_path.unlink(missing_ok=True)
    # If there is no finished adapter in this folder, remove the empty/unfinished folder
    if not (folder / "adapter_config.json").exists() and not (folder / "training_meta.json").exists():
        shutil.rmtree(folder, ignore_errors=True)
    return {"ok": True, "deleted": safe}


def _empty_energy() -> Dict[str, Any]:
    return {
        "gpu_w": 0.0,
        "system_w": 0.0,
        "avg_gpu_w": 0.0,
        "peak_gpu_w": 0.0,
        "avg_system_w": 0.0,
        "gpu_wh": 0.0,
        "system_wh": 0.0,
        "gpu_kwh": 0.0,
        "system_kwh": 0.0,
        "est_cost_eur": 0.0,
        "samples": 0,
        "price_eur_kwh": DEFAULT_KWH_PRICE_EUR,
    }


class TrainerService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._energy_stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | loading | training | saving | paused | completed | stopped | error
            "model_id": "",
            "dataset": "",
            "adapter_name": "",
            "current_step": 0,
            "total_steps": 0,
            "current_epoch": 0.0,
            "total_epochs": 0,
            "latest_loss": None,
            "learning_rate": None,
            "loss_history": [],
            "started_at": None,
            "elapsed_sec": 0.0,
            "energy": _empty_energy(),
            "message": "Bereit für das Training.",
            "error": None,
            "logs": [],
        }

    def _start_energy_sampler(self) -> threading.Thread:
        self._energy_stop_event.clear()

        def _loop() -> None:
            last_ts = time.monotonic()
            while not self._energy_stop_event.wait(3.0):
                now = time.monotonic()
                dt_h = max(0.0, now - last_ts) / 3600.0
                last_ts = now
                try:
                    sample = sample_power_watts()
                except Exception:
                    continue
                gw = sample["gpu_w"]
                sw = sample["system_w"]
                with self._lock:
                    en = self.state.get("energy") or _empty_energy()
                    n = int(en.get("samples", 0))
                    en["gpu_w"] = gw
                    en["system_w"] = sw
                    en["gpu_wh"] = round(float(en.get("gpu_wh", 0.0)) + gw * dt_h, 3)
                    en["system_wh"] = round(float(en.get("system_wh", 0.0)) + sw * dt_h, 3)
                    en["gpu_kwh"] = round(en["gpu_wh"] / 1000.0, 4)
                    en["system_kwh"] = round(en["system_wh"] / 1000.0, 4)
                    en["peak_gpu_w"] = round(max(float(en.get("peak_gpu_w", 0.0)), gw), 1)
                    en["avg_gpu_w"] = round(((float(en.get("avg_gpu_w", 0.0)) * n) + gw) / (n + 1), 1)
                    en["avg_system_w"] = round(((float(en.get("avg_system_w", 0.0)) * n) + sw) / (n + 1), 1)
                    en["samples"] = n + 1
                    price = float(en.get("price_eur_kwh", DEFAULT_KWH_PRICE_EUR))
                    en["est_cost_eur"] = round(en["system_kwh"] * price, 3)
                    self.state["energy"] = en

        t = threading.Thread(target=_loop, daemon=True)
        t.start()
        return t

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self.state)
            st["loss_history"] = list(self.state["loss_history"])
            st["logs"] = list(self.state["logs"][-60:])
            if st["status"] in {"loading", "training", "saving"} and st["started_at"]:
                st["elapsed_sec"] = round(time.time() - st["started_at"], 1)
            return st

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop_training(self) -> Dict[str, Any]:
        self._pause_event.clear()
        self._stop_event.set()
        self._log("Stopp-Signal gesendet – Training beendet nach dem aktuellen Step und speichert den bisherigen Adapter...")
        return self.get_status()

    def pause_training(self) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] not in {"loading", "training"}:
                raise RuntimeError("Aktuell läuft kein Training, das pausiert werden könnte.")
        self._stop_event.clear()
        self._pause_event.set()
        self._log("⏸ Pause angefordert – speichere vollständigen Checkpoint nach dem aktuellen Step (danach wird VRAM freigegeben)...")
        return self.get_status()

    def start_training(self, params: Dict[str, Any], unload_callback=None) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] in {"loading", "training", "saving"}:
                raise RuntimeError("Es läuft bereits ein Training.")
            self._stop_event.clear()
            self._pause_event.clear()
            adapter_name = _safe_adapter_name(params.get("adapter_name", "mein_lora"))
            self.state = {
                "status": "loading",
                "model_id": params["model_id"],
                "dataset": params["dataset"],
                "adapter_name": adapter_name,
                "current_step": 0,
                "total_steps": 0,
                "current_epoch": 0.0,
                "total_epochs": int(params.get("epochs", 5)),
                "latest_loss": None,
                "learning_rate": float(params.get("learning_rate", 2e-4)),
                "loss_history": [],
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "energy": _empty_energy(),
                "message": "Bereite GPU & Modell vor...",
                "error": None,
                "logs": [],
            }

        params = dict(params, adapter_name=adapter_name)
        self._thread = threading.Thread(
            target=self._run_training,
            args=(params, unload_callback, None),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def resume_training(self, adapter_name: str, unload_callback=None) -> Dict[str, Any]:
        safe = _safe_adapter_name(adapter_name)
        folder = (ADAPTERS_DIR / safe).resolve()
        cfg_path = folder / "training_checkpoint_config.json"
        latest_ckpt = _find_latest_checkpoint(folder)
        if not cfg_path.exists() or latest_ckpt is None:
            raise FileNotFoundError(
                f"Kein fortsetzbarer Checkpoint für '{adapter_name}' gefunden."
            )
        saved_params = json.loads(cfg_path.read_text(encoding="utf-8"))

        prev_loss_history: List[Dict[str, Any]] = []
        prev_step = int(saved_params.get("last_step") or 0)
        prev_total = int(saved_params.get("total_steps") or 0)
        prev_epoch = float(saved_params.get("last_epoch") or 0.0)
        prev_loss = saved_params.get("latest_loss")

        state_file = latest_ckpt / "trainer_state.json"
        if state_file.exists():
            try:
                ts = json.loads(state_file.read_text(encoding="utf-8"))
                prev_step = int(ts.get("global_step") or prev_step)
                prev_total = int(ts.get("max_steps") or prev_total)
                prev_epoch = round(float(ts.get("epoch") or prev_epoch), 2)
                for entry in ts.get("log_history") or []:
                    if "loss" in entry and "step" in entry:
                        prev_loss = round(float(entry["loss"]), 4)
                        prev_loss_history.append(
                            {
                                "step": int(entry["step"]),
                                "epoch": round(float(entry.get("epoch", 0.0)), 2),
                                "loss": prev_loss,
                            }
                        )
            except Exception:
                pass

        with self._lock:
            if self.state["status"] in {"loading", "training", "saving"}:
                raise RuntimeError("Es läuft bereits ein Training.")
            self._stop_event.clear()
            self._pause_event.clear()
            self.state = {
                "status": "loading",
                "model_id": saved_params["model_id"],
                "dataset": saved_params["dataset"],
                "adapter_name": safe,
                "current_step": prev_step,
                "total_steps": prev_total,
                "current_epoch": prev_epoch,
                "total_epochs": int(saved_params.get("epochs", 2)),
                "latest_loss": prev_loss,
                "learning_rate": float(saved_params.get("learning_rate", 2e-4)),
                "loss_history": prev_loss_history[-300:],
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "energy": dict(_empty_energy(), **(saved_params.get("energy") or {})),
                "message": f"Setze Training ab {latest_ckpt.name} (Step {prev_step}) fort...",
                "error": None,
                "logs": [],
            }

        self._thread = threading.Thread(
            target=self._run_training,
            args=(saved_params, unload_callback, str(latest_ckpt)),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def _run_training(
        self,
        params: Dict[str, Any],
        unload_callback,
        resume_from_checkpoint: Optional[str] = None,
    ) -> None:
        model = None
        tokenizer = None
        trainer = None
        energy_thread = self._start_energy_sampler()
        try:
            if unload_callback:
                self._log("Gebe ggf. geladenes Chat-Modell aus VRAM frei...")
                unload_callback()
            free_cuda_memory()

            import torch
            from datasets import Dataset
            from peft import LoraConfig
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                TrainerCallback,
            )
            from trl import SFTConfig, SFTTrainer

            data_file = DATASETS_DIR / params["dataset"]
            if not data_file.exists():
                raise FileNotFoundError(f"Datensatz nicht gefunden: {data_file}")

            output_dir = ADAPTERS_DIR / params["adapter_name"]
            output_dir.mkdir(parents=True, exist_ok=True)

            self._log(f"Lade Datensatz: {params['dataset']}")
            records: List[Dict[str, Any]] = []
            skipped = 0
            with data_file.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        skipped += 1
                        continue
                    msgs = obj.get("messages")
                    if isinstance(msgs, list) and msgs:
                        clean_msgs = [
                            {
                                "role": str(m.get("role", "")),
                                "content": str(m.get("content", "")),
                            }
                            for m in msgs
                            if isinstance(m, dict) and m.get("role") and m.get("content") is not None
                        ]
                        if clean_msgs:
                            records.append({"messages": clean_msgs})
                        else:
                            skipped += 1
                    else:
                        skipped += 1
            if not records:
                raise ValueError(f"Keine gültigen 'messages'-Einträge in {params['dataset']} gefunden.")
            dataset = Dataset.from_list(records)
            skip_note = f" ({skipped} ungültige Zeilen übersprungen)" if skipped else ""
            self._log(f"Datensatz geladen: {len(dataset)} Beispiele{skip_note}.")

            quant_mode = str(params.get("quantization", "4bit_nf4")).strip().lower()
            model_id = params["model_id"]
            # Pop transient hf_token so it is NEVER written to checkpoint JSON on disk
            hf_token = (params.pop("hf_token", None) or "").strip() or None
            params.pop("forward_hf_token", None)
            model_kwargs, accel, effective_quant = build_model_load_kwargs(model_id, quant_mode)
            if hf_token:
                model_kwargs["token"] = hf_token
            self._log(
                f"Backend: {accel['vendor']} ({accel['device_name']}) | Lade Basismodell ({effective_quant}): {model_id} ..."
            )
            tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
            if hasattr(model, "config"):
                model.config.use_cache = False
            self._log("Basismodell erfolgreich geladen. Bereite LoRA-Adapter & Datensatz vor...")

            lora_r = int(params.get("lora_r", 16))
            lora_alpha = int(params.get("lora_alpha", 32))
            exclude_modules: Optional[Any] = (
                ".*(vision_tower|audio_tower|embed_vision|embed_audio|multi_modal_projector).*"
            )

            # When resuming from an existing checkpoint, mirror its exact adapter_config.json
            # (especially exclude_modules / r / lora_alpha) so optimizer.pt parameter groups match 100%.
            if resume_from_checkpoint:
                ckpt_adapter_cfg = Path(resume_from_checkpoint) / "adapter_config.json"
                if ckpt_adapter_cfg.exists():
                    try:
                        acfg = json.loads(ckpt_adapter_cfg.read_text(encoding="utf-8"))
                        exclude_modules = acfg.get("exclude_modules", None)
                        lora_r = int(acfg.get("r", lora_r))
                        lora_alpha = int(acfg.get("lora_alpha", lora_alpha))
                    except Exception:
                        pass

            lora_kwargs: Dict[str, Any] = {
                "r": lora_r,
                "lora_alpha": lora_alpha,
                "lora_dropout": 0.05,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                # "all-linear" targets actual Linear/Linear4bit layers across Gemma 4 (Gemma4ClippableLinear.linear), Qwen 3.5, Ministral 3 & Llama
                "target_modules": "all-linear",
            }
            if exclude_modules:
                lora_kwargs["exclude_modules"] = exclude_modules
            lora_config = LoraConfig(**lora_kwargs)

            epochs = int(params.get("epochs", 5))
            batch_size = int(params.get("batch_size", 1))
            grad_accum = int(params.get("grad_accum", 8))
            lr = float(params.get("learning_rate", 2e-4))
            grad_ckpt = bool(params.get("gradient_checkpointing", True))
            max_length = max(256, min(4096, int(params.get("max_length", 768))))

            use_bf16 = bool(accel["supports_bf16"])
            use_fp16 = (not use_bf16) and accel["backend"] in {"cuda", "rocm", "xpu"}
            optim_name = "paged_adamw_8bit" if accel["supports_bnb_4bit"] else "adamw_torch"
            save_steps = max(25, min(250, int(params.get("checkpoint_steps", 100))))

            # Persist training config so a paused or crash-interrupted run can always be resumed
            ckpt_cfg_path = output_dir / "training_checkpoint_config.json"
            ckpt_cfg = {
                "adapter_name": params["adapter_name"],
                "model_id": model_id,
                "dataset": params["dataset"],
                "quantization": quant_mode,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "learning_rate": lr,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "gradient_checkpointing": grad_ckpt,
                "max_length": max_length,
                "checkpoint_steps": save_steps,
                "status": "running",
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            ckpt_cfg_path.write_text(
                json.dumps(ckpt_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            training_args = SFTConfig(
                output_dir=str(output_dir),
                num_train_epochs=epochs,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=grad_accum,
                learning_rate=lr,
                max_length=max_length,
                bf16=use_bf16,
                fp16=use_fp16,
                gradient_checkpointing=grad_ckpt,
                gradient_checkpointing_kwargs={"use_reentrant": False} if grad_ckpt else None,
                logging_steps=1,
                save_strategy="steps",
                save_steps=save_steps,
                save_total_limit=2,
                optim=optim_name,
                report_to="none",
            )

            service = self

            class LiveProgressCallback(TrainerCallback):
                def on_train_begin(self, args, state, control, **kwargs):
                    with service._lock:
                        service.state["status"] = "training"
                        service.state["total_steps"] = int(state.max_steps)
                    resume_txt = f" (Fortsetzung ab {Path(resume_from_checkpoint).name})" if resume_from_checkpoint else ""
                    service._log(
                        f"Training gestartet{resume_txt} ({state.max_steps} Steps, {epochs} Epochen · Auto-Checkpoint alle {save_steps} Steps)."
                    )

                def on_log(self, args, state, control, logs=None, **kwargs):
                    if not logs:
                        return
                    loss = logs.get("loss")
                    lr_val = logs.get("learning_rate")
                    epoch = logs.get("epoch", state.epoch or 0.0)
                    with service._lock:
                        service.state["current_step"] = int(state.global_step)
                        service.state["total_steps"] = int(state.max_steps)
                        service.state["current_epoch"] = round(float(epoch), 2)
                        if loss is not None:
                            loss_f = round(float(loss), 4)
                            service.state["latest_loss"] = loss_f
                            service.state["loss_history"].append(
                                {
                                    "step": int(state.global_step),
                                    "epoch": round(float(epoch), 2),
                                    "loss": loss_f,
                                }
                            )
                        if lr_val is not None:
                            service.state["learning_rate"] = float(lr_val)
                    if loss is not None:
                        service._log(
                            f"Step {state.global_step}/{state.max_steps} | Epoche {epoch:.2f} | Loss: {loss:.4f}"
                        )

                def on_save(self, args, state, control, **kwargs):
                    service._log(
                        f"💾 Checkpoint gespeichert (Step {state.global_step}/{state.max_steps})."
                    )

                def on_step_end(self, args, state, control, **kwargs):
                    if service._pause_event.is_set():
                        control.should_save = True
                        control.should_training_stop = True
                    elif service._stop_event.is_set():
                        control.should_training_stop = True

            trainer = SFTTrainer(
                model=model,
                args=training_args,
                train_dataset=dataset,
                processing_class=tokenizer,
                peft_config=lora_config,
                callbacks=[LiveProgressCallback()],
            )

            trainer.train(resume_from_checkpoint=resume_from_checkpoint)

            if self._pause_event.is_set():
                # Ensure checkpoint exists even if paused on step 0/1
                latest_ckpt = _find_latest_checkpoint(output_dir)
                cur_step = self.state["current_step"]
                if latest_ckpt is None:
                    fallback_dir = output_dir / f"checkpoint-{max(1, cur_step)}"
                    trainer.save_model(str(fallback_dir))
                    trainer.state.save_to_json(str(fallback_dir / "trainer_state.json"))
                    latest_ckpt = fallback_dir

                ckpt_cfg.update(
                    {
                        "status": "paused",
                        "last_step": cur_step,
                        "total_steps": self.state["total_steps"],
                        "last_epoch": self.state["current_epoch"],
                        "latest_loss": self.state["latest_loss"],
                        "latest_checkpoint": latest_ckpt.name if latest_ckpt else "",
                        "energy": dict(self.state.get("energy") or _empty_energy()),
                        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    }
                )
                ckpt_cfg_path.write_text(
                    json.dumps(ckpt_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                with self._lock:
                    self.state["status"] = "paused"
                    self.state["elapsed_sec"] = round(
                        time.time() - (self.state["started_at"] or time.time()), 1
                    )
                self._log(
                    f"⏸ Training pausiert bei Step {cur_step}/{self.state['total_steps']} ({latest_ckpt.name}). "
                    "VRAM wird freigegeben – du kannst jederzeit genau hier fortsetzen!"
                )
                return

            with self._lock:
                self.state["status"] = "saving"
            self._log(f"Speichere LoRA-Adapter nach {output_dir} ...")
            trainer.save_model(str(output_dir))
            tokenizer.save_pretrained(str(output_dir))

            final_loss = self.state["latest_loss"]
            meta = {
                "adapter_name": params["adapter_name"],
                "base_model": model_id,
                "quantization": quant_mode,
                "dataset": params["dataset"],
                "dataset_size": len(dataset),
                "epochs": epochs,
                "learning_rate": lr,
                "lora_r": lora_r,
                "lora_alpha": lora_alpha,
                "final_loss": final_loss,
                "energy": dict(self.state.get("energy") or _empty_energy()),
                "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
            (output_dir / "training_meta.json").write_text(
                json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
            )

            # Clean up temporary checkpoint-* directories once final adapter is saved
            if not self._stop_event.is_set():
                for p in list(output_dir.iterdir()):
                    if p.is_dir() and p.name.startswith("checkpoint-"):
                        shutil.rmtree(p, ignore_errors=True)
                ckpt_cfg_path.unlink(missing_ok=True)

            with self._lock:
                self.state["status"] = "stopped" if self._stop_event.is_set() else "completed"
                self.state["elapsed_sec"] = round(time.time() - (self.state["started_at"] or time.time()), 1)
            self._log(f"Fertig! Adapter '{params['adapter_name']}' gespeichert (Final Loss: {final_loss}).")
        except Exception as e:
            err_type = type(e).__name__
            err_detail = f"{err_type}: {e}" if str(e) else err_type
            tb_lines = traceback.format_exc().strip().splitlines()
            short_tb = "\n".join(tb_lines[-6:])
            print(traceback.format_exc(), flush=True)
            if err_type == "MemoryError":
                err_detail += (
                    " (System-RAM von 16 GB beim Einlesen des Modells voll – "
                    "bitte Browser-Tabs/Apps schließen oder ein kompakteres Modell wie Gemma 4 E2B / Qwen 3.5 4B wählen.)"
                )
            elif err_type == "OutOfMemoryError":
                err_detail += (
                    " (GPU-VRAM voll – bitte ggf. 'VRAM freigeben' klicken, Batch-Größe auf 1 setzen "
                    "oder Gradient Checkpointing aktiv lassen.)"
                )
            self._log(f"Fehler beim Training: {err_detail}\n{short_tb}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = err_detail
            # Break traceback frame references so partially loaded GPU tensors can be freed immediately
            if getattr(e, "__traceback__", None) is not None:
                traceback.clear_frames(e.__traceback__)
        finally:
            self._energy_stop_event.set()
            if energy_thread is not None:
                energy_thread.join(timeout=1.5)
            if trainer is not None:
                del trainer
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            free_cuda_memory()


trainer_service = TrainerService()
