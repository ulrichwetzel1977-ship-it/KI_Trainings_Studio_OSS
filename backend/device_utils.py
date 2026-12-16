import gc
from typing import Any, Dict, Tuple


def detect_accelerator() -> Dict[str, Any]:
    """Detect the active compute backend: NVIDIA CUDA, AMD ROCm, Intel XPU, Apple MPS, or CPU."""
    info: Dict[str, Any] = {
        "backend": "cpu",  # cuda | rocm | xpu | mps | cpu
        "vendor": "CPU",
        "device_str": "cpu",
        "device_name": "CPU (keine GPU aktiv)",
        "supports_bf16": False,
        "supports_bnb_4bit": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            is_rocm = bool(getattr(torch.version, "hip", None))
            name = torch.cuda.get_device_name(0)
            bf16_ok = bool(torch.cuda.is_bf16_supported()) if hasattr(torch.cuda, "is_bf16_supported") else True
            bnb_ok = not is_rocm
            if is_rocm:
                # Some newer bitsandbytes builds support ROCm; probe safely
                try:
                    import bitsandbytes  # noqa: F401
                    bnb_ok = True
                except Exception:
                    bnb_ok = False
            info.update(
                {
                    "backend": "rocm" if is_rocm else "cuda",
                    "vendor": "AMD ROCm" if is_rocm else "NVIDIA CUDA",
                    "device_str": "cuda:0",
                    "device_name": name,
                    "supports_bf16": bf16_ok,
                    "supports_bnb_4bit": bnb_ok,
                }
            )
            return info

        if hasattr(torch, "xpu") and torch.xpu.is_available():
            name = torch.xpu.get_device_name(0) if hasattr(torch.xpu, "get_device_name") else "Intel Arc XPU"
            bf16_ok = bool(torch.xpu.is_bf16_supported()) if hasattr(torch.xpu, "is_bf16_supported") else True
            info.update(
                {
                    "backend": "xpu",
                    "vendor": "Intel XPU",
                    "device_str": "xpu:0",
                    "device_name": name,
                    "supports_bf16": bf16_ok,
                    "supports_bnb_4bit": False,
                }
            )
            return info

        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info.update(
                {
                    "backend": "mps",
                    "vendor": "Apple MPS",
                    "device_str": "mps",
                    "device_name": "Apple Silicon GPU",
                    "supports_bf16": True,
                    "supports_bnb_4bit": False,
                }
            )
            return info
    except Exception:
        pass

    return info


def build_model_load_kwargs(
    model_id: str, quantization: str = "4bit_nf4"
) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """
    Build hardware-appropriate kwargs for AutoModelForCausalLM.from_pretrained.
    Returns (model_kwargs, accel_info, effective_quant_label).
    """
    import torch

    accel = detect_accelerator()
    backend = accel["backend"]
    dtype = torch.bfloat16 if accel["supports_bf16"] else torch.float16
    quant = (quantization or "4bit_nf4").strip().lower()

    kwargs: Dict[str, Any] = {"low_cpu_mem_usage": True}
    if backend in {"cuda", "rocm"}:
        # Use explicit single-GPU mapping so accelerate does not mistakenly offload
        # quantized 4-bit layers (e.g. Gemma 4 E4B) to CPU/disk on 16 GB Windows GPUs.
        kwargs["device_map"] = {"": 0}
    elif backend == "xpu":
        kwargs["device_map"] = {"": "xpu:0"}
    elif backend == "mps":
        kwargs["device_map"] = {"": "mps"}
    else:
        kwargs["device_map"] = {"": "cpu"}
        dtype = torch.float32

    effective_quant = quant
    use_bnb = quant in {"4bit_nf4", "4bit_fp4", "8bit"} and accel["supports_bnb_4bit"]

    if use_bnb:
        from transformers import BitsAndBytesConfig

        # Also pass dtype=bfloat16/float16 so non-quantized layers (embeddings,
        # Gemma 4 per-layer embeddings, norms, lm_head) stay in BF16 instead of FP32!
        kwargs["dtype"] = dtype
        if quant == "4bit_nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quant == "4bit_fp4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="fp4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        elif quant == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    else:
        kwargs["dtype"] = dtype
        if quant in {"4bit_nf4", "4bit_fp4", "8bit"} and not accel["supports_bnb_4bit"]:
            effective_quant = f"bf16_fallback ({accel['vendor']})"

    if "gemma-2" in model_id.lower():
        kwargs["attn_implementation"] = "eager"

    return kwargs, accel, effective_quant


def free_accelerator_memory() -> None:
    """Free VRAM/memory across NVIDIA CUDA, AMD ROCm, Intel XPU, and Apple MPS."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            torch.xpu.empty_cache()
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass
