import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .device_utils import build_model_load_kwargs
from .gpu_monitor import free_cuda_memory


class InferenceService:
    """Manages loading a base model + optional LoRA adapter for chat & side-by-side comparison."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._model: Any = None
        self._tokenizer: Any = None
        self._loaded_base: Optional[str] = None
        self._loaded_adapter: Optional[str] = None
        self._has_adapter: bool = False

    def cancel(self) -> None:
        """Signal the currently running generation to stop immediately at the next token."""
        self._cancel_event.set()

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "loaded": self._model is not None,
                "base_model": self._loaded_base,
                "adapter_path": self._loaded_adapter,
                "has_adapter": self._has_adapter,
            }

    def unload(self) -> None:
        with self._lock:
            if self._model is not None:
                del self._model
                self._model = None
            if self._tokenizer is not None:
                del self._tokenizer
                self._tokenizer = None
            self._loaded_base = None
            self._loaded_adapter = None
            self._has_adapter = False
        free_cuda_memory()

    def load(self, base_model: str, adapter_path: Optional[str] = None) -> Dict[str, Any]:
        adapter_norm = str(Path(adapter_path)) if adapter_path else None
        with self._lock:
            if (
                self._model is not None
                and self._loaded_base == base_model
                and self._loaded_adapter == adapter_norm
            ):
                return self.status()

        # Unload previous model before loading new one
        self.unload()

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok_src = adapter_norm if adapter_norm and Path(adapter_norm).exists() else base_model
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model_kwargs, _, _ = build_model_load_kwargs(base_model, "4bit_nf4")
        model = AutoModelForCausalLM.from_pretrained(base_model, **model_kwargs)

        has_adapter = False
        if adapter_norm and Path(adapter_norm).exists():
            model = PeftModel.from_pretrained(model, adapter_norm)
            has_adapter = True

        model.eval()

        with self._lock:
            self._model = model
            self._tokenizer = tokenizer
            self._loaded_base = base_model
            self._loaded_adapter = adapter_norm
            self._has_adapter = has_adapter

        return self.status()

    def _generate_once(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        temperature: float,
    ) -> str:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        cancel_event = self._cancel_event

        class CancelCriteria(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs) -> bool:
                return cancel_event.is_set()

        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        do_sample = temperature > 0.01
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": 1.1,
            "stopping_criteria": StoppingCriteriaList([CancelCriteria()]),
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.9

        with torch.no_grad():
            output = self._model.generate(**inputs, **gen_kwargs)

        return self._tokenizer.decode(
            output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

    def chat(
        self,
        base_model: str,
        adapter_path: Optional[str],
        messages: List[Dict[str, str]],
        compare_base: bool = False,
        max_new_tokens: int = 300,
        temperature: float = 0.3,
    ) -> Dict[str, Any]:
        self._cancel_event.clear()
        self.load(base_model, adapter_path)

        if self._cancel_event.is_set():
            return {"reply": "", "base_reply": None, "has_adapter": self._has_adapter, "cancelled": True}

        with self._lock:
            tuned_reply = self._generate_once(messages, max_new_tokens, temperature)
            base_reply: Optional[str] = None
            if compare_base and self._has_adapter and not self._cancel_event.is_set():
                with self._model.disable_adapter():
                    base_reply = self._generate_once(messages, max_new_tokens, temperature)

        return {
            "reply": tuned_reply,
            "base_reply": base_reply,
            "has_adapter": self._has_adapter,
            "cancelled": self._cancel_event.is_set(),
        }


inference_service = InferenceService()
