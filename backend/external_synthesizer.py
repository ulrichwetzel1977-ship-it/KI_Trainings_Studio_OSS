import json
import os
import re
import shutil
import socket
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from .usage_tracker import usage_tracker

DEFAULT_OLLAMA_URL = "http://localhost:11434"
OLLAMA_NUM_CTX = 8192  # Ollama kürzt sonst still bei 2048-4096 Token (OKF-Notizen sind länger)
OLLAMA_NUM_PREDICT = 2048
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def detect_cli_providers() -> Dict[str, Any]:
    """Detect which local AI CLIs are installed on this machine."""
    claude_path = shutil.which("claude")
    codex_path = shutil.which("codex")
    agy_path = shutil.which("agy") or shutil.which("antigravity")
    gemini_path = shutil.which("gemini")
    return {
        "claude_cli": {
            "installed": bool(claude_path),
            "path": claude_path or "",
        },
        "codex_cli": {
            "installed": bool(codex_path),
            "path": codex_path or "",
        },
        "antigravity_cli": {
            "installed": bool(agy_path or gemini_path),
            "path": agy_path or gemini_path or "",
        },
    }


def normalize_ollama_url(url: str = "") -> str:
    """Ermittelt die Basis-URL des Ollama-Servers (Eingabe > OLLAMA_HOST > localhost:11434)."""
    base = (url or "").strip() or os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_URL
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    parsed = urllib.parse.urlparse(base)
    host = parsed.hostname or "localhost"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    port = parsed.port or 11434
    return f"{parsed.scheme}://{host}:{port}"


def _ollama_request(url: str, payload: Optional[Dict[str, Any]] = None, timeout: float = 5) -> Dict[str, Any]:
    # Eigener Opener ohne System-Proxy: Ollama läuft lokal/im LAN und darf nie über einen Firmen-Proxy gehen.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def list_ollama_models(base_url: str = "") -> Dict[str, Any]:
    """Listet alle auf dem Ollama-Server installierten Modelle und markiert die aktuell geladenen."""
    base = normalize_ollama_url(base_url)
    result: Dict[str, Any] = {
        "base_url": base,
        "reachable": False,
        "version": "",
        "models": [],
        "error": "",
    }
    try:
        tags = _ollama_request(base + "/api/tags", timeout=4)
    except urllib.error.HTTPError as e:
        result["error"] = f"Ollama antwortet mit HTTP {e.code}"
        return result
    except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        result["error"] = (
            f"Kein Ollama-Server unter {base} erreichbar ({reason}). "
            "Läuft Ollama (`ollama serve`) und stimmt die Adresse?"
        )
        return result
    except Exception as e:  # noqa: BLE001
        result["error"] = f"Unerwartete Antwort von {base}: {e}"
        return result

    result["reachable"] = True

    loaded: Dict[str, Dict[str, Any]] = {}
    try:
        ps = _ollama_request(base + "/api/ps", timeout=3)
        for m in ps.get("models", []) or []:
            loaded[str(m.get("name") or m.get("model") or "")] = m
    except Exception:
        pass
    try:
        result["version"] = str(_ollama_request(base + "/api/version", timeout=3).get("version", ""))
    except Exception:
        pass

    models: List[Dict[str, Any]] = []
    for m in tags.get("models", []) or []:
        name = str(m.get("name") or m.get("model") or "").strip()
        if not name:
            continue
        details = m.get("details") or {}
        family = str(details.get("family") or "")
        families = [str(f).lower() for f in (details.get("families") or [])]
        is_embedding = "embed" in name.lower() or "bert" in family.lower() or "bert" in " ".join(families)
        run_info = loaded.get(name)
        models.append(
            {
                "name": name,
                "size_gb": round(float(m.get("size", 0) or 0) / (1024**3), 1),
                "parameter_size": str(details.get("parameter_size") or ""),
                "quantization": str(details.get("quantization_level") or ""),
                "family": family,
                "embedding": is_embedding,
                "loaded": run_info is not None,
                "vram_gb": round(float((run_info or {}).get("size_vram", 0) or 0) / (1024**3), 1),
            }
        )
    models.sort(key=lambda x: (not x["loaded"], x["embedding"], x["name"].lower()))
    result["models"] = models
    return result


def _run_ollama(prompt: str, base_url: str, model: str) -> Tuple[str, int, int, float]:
    base = normalize_ollama_url(base_url)
    if not model.strip():
        raise RuntimeError(
            "Kein Ollama-Modell gewählt. Bitte oben in der Liste ein installiertes Modell auswählen (\"Modelle laden\")."
        )
    payload = {
        "model": model.strip(),
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.4,
            "num_ctx": OLLAMA_NUM_CTX,
            "num_predict": OLLAMA_NUM_PREDICT,
        },
    }
    try:
        data = _ollama_request(base + "/api/chat", payload, timeout=900)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Ollama HTTP {e.code} (Modell '{model}'): {detail}")
    except (urllib.error.URLError, ConnectionError, socket.timeout, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise RuntimeError(f"Ollama nicht erreichbar unter {base}: {reason}")

    text = str((data.get("message") or {}).get("content", ""))
    text = THINK_BLOCK_RE.sub("", text).strip()  # Reasoning-Modelle (qwen3, deepseek-r1, ...)
    in_tok = int(data.get("prompt_eval_count", 0) or 0) or max(1, len(prompt) // 4)
    out_tok = int(data.get("eval_count", 0) or 0) or max(1, len(text) // 4)
    return text, in_tok, out_tok, 0.0


def _extract_json_array(text: str) -> List[Dict[str, Any]]:
    arr_match = re.search(r"\[.*\]", text, re.DOTALL)
    if not arr_match:
        return []
    try:
        parsed = json.loads(arr_match.group(0))
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except Exception:
        pass
    return []


def _run_claude_cli(prompt: str, model: str = "", cli_path: str = "") -> Tuple[str, int, int, float]:
    exe = cli_path.strip() or shutil.which("claude")
    if not exe:
        raise RuntimeError(
            "Claude Code CLI ('claude') wurde nicht gefunden. Bitte prüfen, ob claude.exe im PATH liegt."
        )
    cmd = [exe, "-p", "--output-format", "json"]
    if model.strip():
        cmd.extend(["--model", model.strip()])

    proc = subprocess.run(
        cmd,
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Claude Code CLI Fehler (Code {proc.returncode}): {err[:400]}")

    raw_out = proc.stdout.strip()
    try:
        obj = json.loads(raw_out)
        text = str(obj.get("result", "")).strip()
        usage = obj.get("usage") or {}
        in_tok = int(usage.get("input_tokens", 0) or 0) + int(usage.get("cache_read_input_tokens", 0) or 0)
        out_tok = int(usage.get("output_tokens", 0) or 0)
        cost = float(obj.get("total_cost_usd", 0.0) or 0.0)
        if in_tok == 0:
            in_tok = max(1, len(prompt) // 4)
        if out_tok == 0:
            out_tok = max(1, len(text) // 4)
        return text, in_tok, out_tok, cost
    except Exception:
        return raw_out, max(1, len(prompt) // 4), max(1, len(raw_out) // 4), 0.0


def _run_openai_compat_api(
    prompt: str, base_url: str, api_key: str, model: str
) -> Tuple[str, int, int, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.4,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.strip()}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens", 0) or max(1, len(prompt) // 4))
            out_tok = int(usage.get("completion_tokens", 0) or max(1, len(text) // 4))
            return text, in_tok, out_tok, 0.0
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"API HTTP {e.code}: {detail}")
    except Exception as e:
        raise RuntimeError(f"API Verbindungsfehler: {e}")


def _run_codex_cli(prompt: str, cli_path: str = "") -> str:
    exe = cli_path.strip() or shutil.which("codex")
    if not exe:
        raise RuntimeError(
            "OpenAI Codex CLI ('codex') nicht gefunden. Bitte entweder Codex installieren oder oben einen OpenAI API-Key eintragen."
        )
    proc = subprocess.run(
        [exe, "exec", "-"],
        input=prompt,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Codex CLI Fehler (Code {proc.returncode}): {err[:400]}")
    return proc.stdout.strip()


def _run_antigravity_or_gemini_cli(prompt: str, cli_path: str = "") -> str:
    exe = cli_path.strip() or shutil.which("agy") or shutil.which("gemini")
    if not exe:
        raise RuntimeError(
            "Weder Antigravity CLI ('agy') noch Gemini CLI ('gemini') im PATH gefunden. "
            "Bitte einen Google Gemini API-Key eintragen oder den CLI-Pfad angeben."
        )
    cmd = [exe, "-p", prompt]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Antigravity/Gemini CLI Fehler (Code {proc.returncode}): {err[:400]}")
    return proc.stdout.strip()


def synthesize_qa_external(
    mode: str,
    title: str,
    excerpt: str,
    rel_path: str,
    pairs_per_note: int,
    lang_name: str,
    lang_code: str,
    api_key: str = "",
    external_model: str = "",
    cli_path: str = "",
    ollama_url: str = "",
) -> List[Dict[str, Any]]:
    """
    Generate Q&A training pairs via:
      - claude_cli: local Claude Code CLI (`claude -p`)
      - chatgpt: OpenAI/ChatGPT API (if api_key set) or local Codex CLI
      - antigravity: Google Gemini API (if api_key set) or local agy/gemini CLI
      - ollama: lokaler (oder im LAN erreichbarer) Ollama-Server
    Alle Fehler werden als RuntimeError gemeldet, damit der Lauf pausieren und der Anbieter
    gewechselt werden kann, statt abzubrechen.
    """
    prompt = (
        f"You are an expert in creating high-quality Q&A training datasets for domain LLMs.\n"
        f"Create exactly {pairs_per_note} precise, realistic question-answer pairs written in {lang_name} "
        f"based EXCLUSIVELY on the following Obsidian knowledge note (translate facts accurately into {lang_name} if needed).\n"
        f"Keep technical identifiers, SAP Notes, transaction codes, and code snippets intact.\n"
        f"Reply ONLY as a valid JSON array with no markdown fences and no extra prose:\n"
        f'[{{"user": "Question...", "assistant": "Answer..."}}]\n\n'
        f"Note title: {title}\n"
        f"Content:\n{excerpt}"
    )

    in_tok = max(1, len(prompt) // 4)
    out_tok = 0
    cost_usd = 0.0

    try:
        raw, in_tok, out_tok, cost_usd = _dispatch_provider(
            mode, prompt, api_key, external_model, cli_path, ollama_url, in_tok
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"Zeitüberschreitung beim Anbieter '{mode}' (CLI antwortet nicht innerhalb von 180 s).")

    usage_tracker.record_usage(mode, in_tok, out_tok, cost_usd)

    parsed = _extract_json_array(raw)
    pairs: List[Dict[str, Any]] = []
    for item in parsed:
        if item.get("user") and item.get("assistant"):
            pairs.append(
                {
                    "user": str(item["user"]).strip(),
                    "assistant": str(item["assistant"]).strip(),
                    "meta": {
                        "source": rel_path,
                        "mode": mode,
                        "model": external_model.strip(),
                        "lang": lang_code,
                    },
                }
            )
    return pairs[:pairs_per_note]


def _dispatch_provider(
    mode: str,
    prompt: str,
    api_key: str,
    external_model: str,
    cli_path: str,
    ollama_url: str,
    in_tok: int,
) -> Tuple[str, int, int, float]:
    out_tok = 0
    cost_usd = 0.0
    if mode == "ollama":
        raw, in_tok, out_tok, cost_usd = _run_ollama(prompt, ollama_url, external_model)
    elif mode == "lm_studio":
        lm_base = (ollama_url or "http://127.0.0.1:1234").strip().rstrip("/")
        if not lm_base.endswith("/v1"):
            lm_base += "/v1"
        model = external_model.strip() or "local-model"
        raw, in_tok, out_tok, cost_usd = _run_openai_compat_api(
            prompt,
            base_url=lm_base,
            api_key=api_key.strip() or "lm-studio",
            model=model,
        )
    elif mode == "claude_cli":
        raw, in_tok, out_tok, cost_usd = _run_claude_cli(prompt, model=external_model, cli_path=cli_path)
    elif mode == "chatgpt":
        key = api_key.strip() or os.environ.get("OPENAI_API_KEY", "").strip()
        if key:
            model = external_model.strip() or "gpt-6.2-sol"
            raw, in_tok, out_tok, cost_usd = _run_openai_compat_api(
                prompt,
                base_url="https://api.openai.com/v1",
                api_key=key,
                model=model,
            )
        else:
            raw = _run_codex_cli(prompt, cli_path=cli_path)
            out_tok = max(1, len(raw) // 4)
    elif mode == "antigravity":
        key = (
            api_key.strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        if key:
            model = external_model.strip() or "gemini-4-neon"
            raw, in_tok, out_tok, cost_usd = _run_openai_compat_api(
                prompt,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                api_key=key,
                model=model,
            )
        else:
            raw = _run_antigravity_or_gemini_cli(prompt, cli_path=cli_path)
            out_tok = max(1, len(raw) // 4)
    else:
        raise ValueError(f"Unbekannter Synthese-Modus: {mode}")
    return raw, in_tok, out_tok, cost_usd
