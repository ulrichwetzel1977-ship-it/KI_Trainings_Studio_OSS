import json
import threading
from datetime import datetime
from typing import Any, Dict, Optional

from .config import TRAINING_ROOT

USAGE_FILE = TRAINING_ROOT / "usage_stats.json"
CHECKPOINT_FILE = TRAINING_ROOT / "generator_checkpoint.json"

DEFAULT_PROVIDERS: Dict[str, Dict[str, Any]] = {
    "claude_cli": {
        "label": "Claude Code CLI",
        "used_tokens": 0,
        "used_requests": 0,
        "used_usd": 0.0,
    },
    "chatgpt": {
        "label": "ChatGPT / OpenAI",
        "used_tokens": 0,
        "used_requests": 0,
        "used_usd": 0.0,
    },
    "antigravity": {
        "label": "Antigravity / Gemini",
        "used_tokens": 0,
        "used_requests": 0,
        "used_usd": 0.0,
    },
    "ollama": {
        "label": "Ollama (lokal)",
        "used_tokens": 0,
        "used_requests": 0,
        "used_usd": 0.0,
    },
}


class UsageTracker:
    """Tracks consumed tokens, request counts, and reported USD cost per external provider."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Dict[str, Dict[str, Any]] = self._load()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        base = {k: dict(v) for k, v in DEFAULT_PROVIDERS.items()}
        if USAGE_FILE.exists():
            try:
                raw = json.loads(USAGE_FILE.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    for k, v in raw.items():
                        if k in base and isinstance(v, dict):
                            base[k]["used_tokens"] = int(v.get("used_tokens", 0) or 0)
                            base[k]["used_requests"] = int(v.get("used_requests", 0) or 0)
                            base[k]["used_usd"] = float(v.get("used_usd", 0.0) or 0.0)
            except Exception:
                pass
        return base

    def _save(self) -> None:
        USAGE_FILE.write_text(
            json.dumps(self._data, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "providers": {k: dict(v) for k, v in self._data.items()},
                "checkpoint": load_checkpoint(),
            }

    def record_usage(
        self, provider: str, input_tokens: int, output_tokens: int, cost_usd: float = 0.0
    ) -> Dict[str, Any]:
        with self._lock:
            if provider not in self._data:
                return {}
            e = self._data[provider]
            e["used_tokens"] = int(e.get("used_tokens", 0)) + max(0, int(input_tokens)) + max(0, int(output_tokens))
            e["used_requests"] = int(e.get("used_requests", 0)) + 1
            e["used_usd"] = round(float(e.get("used_usd", 0.0)) + max(0.0, float(cost_usd)), 5)
            self._save()
            return dict(e)

    def reset_provider(self, provider: str) -> Dict[str, Any]:
        with self._lock:
            if provider not in self._data:
                raise ValueError(f"Unbekannter Provider: {provider}")
            e = self._data[provider]
            e["used_tokens"] = 0
            e["used_requests"] = 0
            e["used_usd"] = 0.0
            self._save()
            return dict(e)


def save_checkpoint(data: Dict[str, Any]) -> None:
    payload = dict(data, saved_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    CHECKPOINT_FILE.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def load_checkpoint() -> Optional[Dict[str, Any]]:
    if not CHECKPOINT_FILE.exists():
        return None
    try:
        return json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_checkpoint() -> None:
    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink(missing_ok=True)


usage_tracker = UsageTracker()
