import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from .dataset_manager import write_dataset
from .device_utils import build_model_load_kwargs
from .external_synthesizer import synthesize_qa_external
from .gpu_monitor import free_cuda_memory
from .usage_tracker import (
    clear_checkpoint,
    load_checkpoint,
    save_checkpoint,
    usage_tracker,
)

IGNORED_DIRS = {
    ".obsidian",
    ".agents",
    ".claudian",
    ".git",
    ".trash",
    "90_Vorlagen",
    "99_archiv",
    "node_modules",
}

FRONTMATTER_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|$)", re.DOTALL)
WIKILINK_ALIAS_RE = re.compile(r"\[\[[^\]|]+\|([^\]]+)\]\]")
WIKILINK_PLAIN_RE = re.compile(r"\[\[([^\]]+)\]\]")
MERMAID_BLOCK_RE = re.compile(r"```mermaid.*?```", re.DOTALL | re.IGNORECASE)
IMAGE_EMBED_RE = re.compile(r"!\[\[[^\]]+\]\]")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


def parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw_yaml = match.group(1)
    body = text[match.end() :]
    try:
        meta = yaml.safe_load(raw_yaml)
        if not isinstance(meta, dict):
            meta = {}
    except Exception:
        meta = {}
    return meta, body


def _normalize_list(val: Any) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    if isinstance(val, str):
        return [v.strip() for v in val.split(",") if v.strip()]
    return [str(val).strip()]


def clean_markdown(body: str, strip_mermaid: bool = True) -> str:
    text = body
    if strip_mermaid:
        text = MERMAID_BLOCK_RE.sub("", text)
    text = IMAGE_EMBED_RE.sub("", text)
    text = WIKILINK_ALIAS_RE.sub(r"\1", text)
    text = WIKILINK_PLAIN_RE.sub(r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_wikilink_value(val: Any) -> str:
    if not val:
        return ""
    s = str(val).strip()
    s = WIKILINK_ALIAS_RE.sub(r"\1", s)
    s = WIKILINK_PLAIN_RE.sub(r"\1", s)
    return s.strip()


def scan_vault(vault_path: str) -> Dict[str, Any]:
    root = Path(vault_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Obsidian-Vault nicht gefunden: {vault_path}")

    notes: List[Dict[str, Any]] = []
    folders = set()
    types = set()
    statuses = set()
    languages = set()
    tags_counter: Dict[str, int] = {}

    for md in root.rglob("*.md"):
        rel = md.relative_to(root)
        parts = rel.parts
        if any(p in IGNORED_DIRS or p.startswith(".") for p in parts[:-1]):
            continue

        top_folder = parts[0] if len(parts) > 1 else "(Root)"
        rel_folder = str(rel.parent).replace("\\", "/") if len(parts) > 1 else "(Root)"
        folders.add(rel_folder)

        try:
            raw = md.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        meta, body = parse_frontmatter(raw)
        cleaned = clean_markdown(body, strip_mermaid=True)
        word_count = len(cleaned.split())
        if word_count < 15:
            continue

        note_type = str(meta.get("type", "untyped")).strip() or "untyped"
        status = str(meta.get("status", "unknown")).strip() or "unknown"
        obsidian_status = str(meta.get("x-obsidian-status", "")).strip()
        language = str(meta.get("language", "")).strip() or "de"
        tags = _normalize_list(meta.get("tags"))
        aliases = _normalize_list(meta.get("aliases"))
        parent = _clean_wikilink_value(meta.get("parent"))

        # Extract H1 title or fallback to filename stem
        h1_match = re.search(r"^#\s+(.+?)\s*$", body, re.MULTILINE)
        title = h1_match.group(1).strip() if h1_match else md.stem

        types.add(note_type)
        statuses.add(status)
        languages.add(language)
        for t in tags:
            tags_counter[t] = tags_counter.get(t, 0) + 1

        notes.append(
            {
                "rel_path": str(rel).replace("\\", "/"),
                "folder": rel_folder,
                "top_folder": top_folder,
                "title": title,
                "type": note_type,
                "status": status,
                "obsidian_status": obsidian_status,
                "language": language,
                "tags": tags,
                "aliases": aliases,
                "parent": parent,
                "word_count": word_count,
            }
        )

    top_tags = [
        {"tag": k, "count": v}
        for k, v in sorted(tags_counter.items(), key=lambda x: x[1], reverse=True)[:40]
    ]

    return {
        "vault_path": str(root),
        "total_notes": len(notes),
        "folders": sorted(folders),
        "types": sorted(types),
        "statuses": sorted(statuses),
        "languages": sorted(languages),
        "top_tags": top_tags,
        "notes": sorted(notes, key=lambda n: n["rel_path"]),
    }


def _split_sections(body: str) -> List[Tuple[int, str, str]]:
    """Split cleaned markdown into (level, heading, content) tuples."""
    matches = list(HEADING_RE.finditer(body))
    if not matches:
        return [(1, "Inhalt", body.strip())]
    sections: List[Tuple[int, str, str]] = []
    for i, m in enumerate(matches):
        level = len(m.group(1))
        heading = m.group(2).strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        content = body[start:end].strip()
        if content:
            sections.append((level, heading, content))
    return sections


LANGUAGE_PROMPTS: Dict[str, Dict[str, str]] = {
    "de": {
        "name": "Deutsch",
        "overview_q": "Was ist '{title}'? Erkläre es kurz und präzise.",
        "alias_q": "Unter welchen Begriffen oder Aliasen ist '{title}' bekannt und worum geht es dabei?",
        "alias_prefix": "'{title}' ist auch bekannt unter: {aliases}.\n\n",
        "section_q": "Erkläre den Bereich '{heading}' im Kontext von '{title}'.",
        "context_q": "Wie ordnet sich '{title}' thematisch ein?",
        "context_prefix": "'{title}' gehört zum übergeordneten Thema '{parent}'.{tags}\n\n",
        "tag_hint": " Relevante Themenbereiche sind: {tags}.",
    },
    "en": {
        "name": "English",
        "overview_q": "What is '{title}'? Explain it clearly and concisely.",
        "alias_q": "Under which terms or aliases is '{title}' known, and what is it about?",
        "alias_prefix": "'{title}' is also known as: {aliases}.\n\n",
        "section_q": "Explain the section '{heading}' in the context of '{title}'.",
        "context_q": "How does '{title}' fit into the broader topic structure?",
        "context_prefix": "'{title}' belongs to the parent topic '{parent}'.{tags}\n\n",
        "tag_hint": " Relevant tags/topics are: {tags}.",
    },
    "fr": {
        "name": "Français",
        "overview_q": "Qu'est-ce que '{title}' ? Explique-le de manière claire et concise.",
        "alias_q": "Sous quels termes ou alias '{title}' est-il connu ?",
        "alias_prefix": "'{title}' est également connu sous : {aliases}.\n\n",
        "section_q": "Explique la section '{heading}' dans le contexte de '{title}'.",
        "context_q": "Comment '{title}' s'inscrit-il dans son contexte thématique ?",
        "context_prefix": "'{title}' appartient au thème parent '{parent}'.{tags}\n\n",
        "tag_hint": " Thèmes associés : {tags}.",
    },
    "es": {
        "name": "Español",
        "overview_q": "¿Qué es '{title}'? Explícalo de forma clara y concisa.",
        "alias_q": "¿Con qué términos o alias se conoce '{title}' y de qué trata?",
        "alias_prefix": "'{title}' también se conoce como: {aliases}.\n\n",
        "section_q": "Explica el apartado '{heading}' en el contexto de '{title}'.",
        "context_q": "¿Cómo se clasifica temáticamente '{title}'?",
        "context_prefix": "'{title}' pertenece al tema principal '{parent}'.{tags}\n\n",
        "tag_hint": " Temas relevantes: {tags}.",
    },
    "it": {
        "name": "Italiano",
        "overview_q": "Che cos'è '{title}'? Spiegalo in modo chiaro e conciso.",
        "alias_q": "Con quali termini o alias è noto '{title}' e di cosa tratta?",
        "alias_prefix": "'{title}' è noto anche come: {aliases}.\n\n",
        "section_q": "Spiega la sezione '{heading}' nel contesto di '{title}'.",
        "context_q": "Come si colloca tematicamente '{title}'?",
        "context_prefix": "'{title}' appartiene all'argomento principale '{parent}'.{tags}\n\n",
        "tag_hint": " Argomenti correlati: {tags}.",
    },
}


def _generate_structural_qa_for_note(
    vault_root: Path, rel_path: str, max_pairs: int = 5, target_language: str = "auto"
) -> List[Dict[str, Any]]:
    md = vault_root / rel_path
    if not md.exists():
        return []
    raw = md.read_text(encoding="utf-8", errors="ignore")
    meta, body = parse_frontmatter(raw)
    cleaned = clean_markdown(body, strip_mermaid=True)

    note_lang = str(meta.get("language", "de")).strip().lower() or "de"
    lang = note_lang if target_language == "auto" else target_language.lower()
    tpl = LANGUAGE_PROMPTS.get(lang, LANGUAGE_PROMPTS["en" if lang != "de" else "de"])

    h1_match = re.search(r"^#\s+(.+?)\s*$", cleaned, re.MULTILINE)
    title = h1_match.group(1).strip() if h1_match else md.stem
    aliases = _normalize_list(meta.get("aliases"))
    parent = _clean_wikilink_value(meta.get("parent"))
    tags = _normalize_list(meta.get("tags"))

    sections = _split_sections(cleaned)
    pairs: List[Dict[str, Any]] = []

    # 1. "Kurz erklärt" or first substantial overview section
    overview = ""
    for level, heading, content in sections:
        if heading.lower() in {"kurz erklärt", "zusammenfassung", "überblick", "definition", "summary", "overview"}:
            overview = content
            break
    if not overview and sections:
        for _, _, content in sections:
            if len(content.split()) >= 12:
                overview = content
                break

    if overview:
        answer = overview[:1400].strip()
        pairs.append(
            {
                "user": tpl["overview_q"].format(title=title),
                "assistant": answer,
                "meta": {"source": rel_path, "mode": "structure", "section": "overview", "lang": lang},
            }
        )
        if aliases:
            alias_str = ", ".join(aliases[:4])
            pairs.append(
                {
                    "user": tpl["alias_q"].format(title=title),
                    "assistant": tpl["alias_prefix"].format(title=title, aliases=alias_str) + answer,
                    "meta": {"source": rel_path, "mode": "structure", "section": "aliases", "lang": lang},
                }
            )

    # 2. Subsections (H2 / H3) -> specific Q&A
    for level, heading, content in sections:
        if len(pairs) >= max_pairs:
            break
        h_low = heading.lower()
        if level < 2 or h_low in {
            "kurz erklärt",
            "wissen",
            "quellen",
            "referenzen",
            "verwandte notizen",
            "siehe auch",
            "links",
            "sources",
            "references",
            "see also",
        }:
            continue
        if len(content.split()) < 15:
            continue
        clean_heading = re.sub(r"^\d+[\.\)]\s*", "", heading).strip()
        pairs.append(
            {
                "user": tpl["section_q"].format(heading=clean_heading, title=title),
                "assistant": content[:1600].strip(),
                "meta": {"source": rel_path, "mode": "structure", "section": clean_heading, "lang": lang},
            }
        )

    # 3. Parent / Ontology context if room left
    if parent and len(pairs) < max_pairs and overview:
        tag_hint = tpl["tag_hint"].format(tags=", ".join(tags[:6])) if tags else ""
        pairs.append(
            {
                "user": tpl["context_q"].format(title=title),
                "assistant": tpl["context_prefix"].format(title=title, parent=parent, tags=tag_hint)
                + overview[:600].strip(),
                "meta": {"source": rel_path, "mode": "structure", "section": "context", "lang": lang},
            }
        )

    return pairs[:max_pairs]


EXTERNAL_MODES = {"claude_cli", "chatgpt", "antigravity", "ollama"}
LIGHT_MODES = EXTERNAL_MODES | {"structure"}  # brauchen kein Laden/Entladen eines GPU-Modells
ALL_MODES = LIGHT_MODES | {"llm"}
MODE_LABELS = {
    "structure": "Struktur-Modus",
    "llm": "Lokales GPU-Modell",
    "claude_cli": "Claude Code CLI",
    "chatgpt": "ChatGPT / OpenAI",
    "antigravity": "Antigravity / Gemini",
    "ollama": "Ollama (lokal)",
}
QUOTA_KEYWORDS = (
    "429",
    "rate limit",
    "usage limit",
    "quota",
    "too many requests",
    "limit reached",
    "resource_exhausted",
    "insufficient_quota",
    "credit balance",
)
SWITCHABLE_KEYS = ("mode", "model_id", "external_api_key", "external_model", "cli_path", "ollama_url")


def provider_label(cfg: Dict[str, Any]) -> str:
    mode = cfg.get("mode", "structure")
    label = MODE_LABELS.get(mode, mode)
    if mode in EXTERNAL_MODES and str(cfg.get("external_model", "")).strip():
        return f"{label} · {str(cfg['external_model']).strip()}"
    if mode == "llm" and str(cfg.get("model_id", "")).strip():
        return f"{label} · {cfg['model_id']}"
    return label


class ObsidianGeneratorService:
    """Instant structural extraction + background Q&A synthesis (lokales GPU-Modell, Ollama oder externe KI).

    Der Anbieter kann jederzeit gewechselt werden:
      * live während eines Laufs (``switch_provider``) – gilt ab der nächsten Notiz,
      * nach Pause/Stopp/Fehler über ``resume_from_checkpoint(overrides=...)``.
    Jede Notiz wird sofort in die Datei geschrieben und im Checkpoint vermerkt, daher geht beim Wechsel nichts verloren.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._override: Optional[Dict[str, Any]] = None
        self._unload_callback = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | running | switching | completed | stopped | paused_budget | paused_error | error
            "mode": "structure",
            "provider_label": "",
            "total_notes": 0,
            "processed_notes": 0,
            "generated_pairs": 0,
            "current_note": "",
            "dataset_name": "",
            "message": "",
            "error": None,
            "paused_reason": "",
            "switch_pending": False,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state, logs=list(self.state["logs"][-40:]))

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop(self) -> None:
        self._stop_event.set()
        self._log("Abbruch angefordert – stoppe nach aktueller Notiz...")

    # ------------------------------------------------------------------ Start / Resume / Switch
    def start_generation(
        self,
        vault_path: str,
        rel_paths: List[str],
        dataset_name: str,
        mode: str = "structure",
        pairs_per_note: int = 4,
        append: bool = False,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        system_prompt: str = "",
        target_language: str = "auto",
        external_api_key: str = "",
        external_model: str = "",
        cli_path: str = "",
        allow_full_budget: bool = False,
        unload_callback=None,
        ollama_url: str = "",
    ) -> Dict[str, Any]:
        if mode not in ALL_MODES:
            raise ValueError(f"Unbekannter Generierungs-Modus: {mode}")
        cfg = {
            "mode": mode,
            "model_id": model_id,
            "external_api_key": external_api_key,
            "external_model": external_model,
            "cli_path": cli_path,
            "ollama_url": ollama_url,
        }
        with self._lock:
            if self.state["status"] in {"running"}:
                raise RuntimeError("Es läuft bereits eine Datengenerierung.")
            self._stop_event.clear()
            self._unload_callback = unload_callback or self._unload_callback
            self.state = {
                "status": "running",
                "mode": mode,
                "provider_label": provider_label(cfg),
                "total_notes": len(rel_paths),
                "processed_notes": 0,
                "generated_pairs": 0,
                "current_note": "",
                "dataset_name": dataset_name,
                "message": "Starte Generierung...",
                "error": None,
                "paused_reason": "",
                "switch_pending": False,
                "logs": [],
            }

        self._thread = threading.Thread(
            target=self._run,
            args=(
                vault_path,
                rel_paths,
                dataset_name,
                pairs_per_note,
                append,
                system_prompt,
                target_language,
                cfg,
                self._unload_callback,
            ),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def resume_from_checkpoint(
        self,
        overrides: Optional[Dict[str, Any]] = None,
        unload_callback=None,
    ) -> Dict[str, Any]:
        """Setzt exakt an der gemerkten Stelle fort – optional mit anderem Anbieter/Modell."""
        cp = load_checkpoint()
        if not cp or not cp.get("remaining_paths"):
            raise ValueError("Kein gespeicherter Fortsetzungs-Punkt vorhanden.")

        ov = {k: v for k, v in (overrides or {}).items() if k in SWITCHABLE_KEYS and v is not None}
        mode = ov.get("mode") or cp.get("mode") or "structure"
        if mode not in ALL_MODES:
            raise ValueError(f"Unbekannter Generierungs-Modus: {mode}")
        mode_changed = mode != cp.get("mode")

        def pick(key: str, default: Any = "") -> Any:
            if key in ov:
                return ov[key]
            # Modellnamen/Pfade eines anderen Anbieters nie in den neuen Anbieter mitschleppen
            if mode_changed and key in {"external_model", "cli_path", "ollama_url"}:
                return ""
            return cp.get(key, default)

        if mode_changed:
            self._log(
                f"🔄 Anbieterwechsel beim Fortsetzen: {MODE_LABELS.get(cp.get('mode'), cp.get('mode'))} → {MODE_LABELS[mode]}"
            )

        return self.start_generation(
            vault_path=cp["vault_path"],
            rel_paths=cp["remaining_paths"],
            dataset_name=cp["dataset_name"],
            mode=mode,
            pairs_per_note=int(cp.get("pairs_per_note", 4)),
            append=True,  # Beim Fortsetzen immer anhängen, damit bisheriger Fortschritt bleibt
            model_id=pick("model_id", "google/gemma-4-E2B-it"),
            system_prompt=cp.get("system_prompt", ""),
            target_language=cp.get("target_language", "auto"),
            external_api_key=ov.get("external_api_key", ""),
            external_model=pick("external_model"),
            cli_path=pick("cli_path"),
            ollama_url=pick("ollama_url"),
            allow_full_budget=True,
            unload_callback=unload_callback,
        )

    def switch_provider(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Wechselt Anbieter/Modell eines LAUFENDEN Jobs – wirksam ab der nächsten Notiz, ohne Neustart von vorn."""
        ov = {k: v for k, v in overrides.items() if k in SWITCHABLE_KEYS and v is not None}
        mode = ov.get("mode")
        if mode not in ALL_MODES:
            raise ValueError(f"Unbekannter Generierungs-Modus: {mode}")
        with self._lock:
            if self.state["status"] not in {"running", "switching"}:
                raise RuntimeError(
                    "Es läuft aktuell keine Generierung. Wähle den neuen Anbieter und klicke auf „Fortsetzen“."
                )
            self._override = ov
            self.state["switch_pending"] = True
        self._log(f"🔄 Anbieterwechsel vorgemerkt → {provider_label(ov)} (gilt ab der nächsten Notiz).")
        return self.get_status()

    def _take_override(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            ov, self._override = self._override, None
            if ov:
                self.state["switch_pending"] = False
            return ov

    # ------------------------------------------------------------------ Worker
    def _run(
        self,
        vault_path: str,
        rel_paths: List[str],
        dataset_name: str,
        pairs_per_note: int,
        append: bool,
        system_prompt: str,
        target_language: str,
        cfg: Dict[str, Any],
        unload_callback,
    ) -> None:
        vault_root = Path(vault_path)
        all_rows: List[Dict[str, Any]] = []
        model = None
        tokenizer = None
        restart_overrides: Optional[Dict[str, Any]] = None

        def write_checkpoint(remaining: List[str], processed: int, reason: str) -> None:
            save_checkpoint(
                {
                    "vault_path": vault_path,
                    "dataset_name": dataset_name,
                    "mode": cfg["mode"],
                    "pairs_per_note": pairs_per_note,
                    "model_id": cfg["model_id"],
                    "system_prompt": system_prompt,
                    "target_language": target_language,
                    "external_model": cfg["external_model"],
                    "cli_path": cfg["cli_path"],
                    "ollama_url": cfg["ollama_url"],
                    "processed_count": processed,
                    "total_count": len(rel_paths),
                    "remaining_paths": remaining,
                    "reason": reason,
                }
            )

        def announce_provider() -> None:
            with self._lock:
                self.state["mode"] = cfg["mode"]
                self.state["provider_label"] = provider_label(cfg)

        try:
            if cfg["mode"] == "llm":
                if unload_callback:
                    unload_callback()
                model_kwargs, accel, eff_q = build_model_load_kwargs(cfg["model_id"], "4bit_nf4")
                self._log(f"Lade lokales Modell {cfg['model_id']} ({eff_q}) auf {accel['vendor']}...")
                from transformers import AutoModelForCausalLM, AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
                model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], **model_kwargs)
                model.eval()
                self._log("Modell geladen. Starte Q&A-Synthese aus OKF-Notizen...")
            elif cfg["mode"] in EXTERNAL_MODES:
                self._log(
                    f"Starte Q&A-Generierung via {provider_label(cfg)} für {len(rel_paths)} OKF-Notizen..."
                )
            else:
                self._log(f"Starte Struktur-Extraktion für {len(rel_paths)} OKF-Notizen...")

            paused_kind = ""
            paused_reason = ""
            processed_idx = 0
            first_write_done = False

            # Sofort einen Checkpoint schreiben, damit selbst ein plötzlicher Neustart ab Notiz 1 fortsetzen kann
            write_checkpoint(list(rel_paths), 0, "Lauf unterbrochen / Neustart")

            for idx, rel in enumerate(rel_paths, start=1):
                if self._stop_event.is_set():
                    break

                # --- Anbieterwechsel zur Laufzeit (zwischen zwei Notizen) ---
                ov = self._take_override()
                if ov:
                    new_cfg = {**cfg, **ov}
                    heavy_change = (
                        "llm" in (cfg["mode"], new_cfg["mode"])
                        and (cfg["mode"] != new_cfg["mode"] or cfg["model_id"] != new_cfg["model_id"])
                    )
                    if cfg["mode"] != new_cfg["mode"]:
                        # Modellnamen/Pfade des alten Anbieters nicht mitschleppen
                        for k in ("external_model", "cli_path", "ollama_url"):
                            if k not in ov:
                                new_cfg[k] = ""
                        # Ein API-Key gehört immer zu genau einem Anbieter -> nur den neu eingegebenen verwenden
                        new_cfg["external_api_key"] = ov.get("external_api_key", "")
                    elif not ov.get("external_api_key"):
                        # Gleicher Anbieter, Key-Feld leer (z. B. nach F5) -> vorhandenen Key behalten
                        new_cfg["external_api_key"] = cfg["external_api_key"]
                    if heavy_change:
                        # GPU-Modell muss geladen bzw. VRAM freigegeben werden -> sauberer Neustart ab dieser Notiz
                        cfg.update(new_cfg)
                        restart_overrides = dict(ov)
                        break
                    cfg.update(new_cfg)
                    announce_provider()
                    self._log(f"✅ Anbieter gewechselt → {provider_label(cfg)}")

                with self._lock:
                    self.state["current_note"] = rel

                mode = cfg["mode"]
                if mode == "structure":
                    pairs = _generate_structural_qa_for_note(
                        vault_root, rel, max_pairs=pairs_per_note, target_language=target_language
                    )
                elif mode in EXTERNAL_MODES:
                    md = vault_root / rel
                    if not md.exists():
                        pairs = []
                    else:
                        raw = md.read_text(encoding="utf-8", errors="ignore")
                        meta, body = parse_frontmatter(raw)
                        cleaned = clean_markdown(body, strip_mermaid=True)
                        note_lang = str(meta.get("language", "de")).strip().lower() or "de"
                        lang_code = note_lang if target_language == "auto" else target_language.strip()
                        lang_name = LANGUAGE_PROMPTS.get(lang_code.lower(), {}).get("name", lang_code)
                        try:
                            pairs = synthesize_qa_external(
                                mode=mode,
                                title=md.stem,
                                excerpt=cleaned[:6000],
                                rel_path=rel,
                                pairs_per_note=pairs_per_note,
                                lang_name=lang_name,
                                lang_code=lang_code,
                                api_key=cfg["external_api_key"],
                                external_model=cfg["external_model"],
                                cli_path=cfg["cli_path"],
                                ollama_url=cfg["ollama_url"],
                            )
                        except RuntimeError as ext_err:
                            low_err = str(ext_err).lower()
                            quota_hit = any(k in low_err for k in QUOTA_KEYWORDS)
                            paused_kind = "paused_budget" if quota_hit else "paused_error"
                            what = "Anbieter-Limit erreicht" if quota_hit else "Anbieter-Fehler"
                            paused_reason = (
                                f"{what} bei {provider_label(cfg)}: {str(ext_err)[:300]} "
                                f"(Notiz {idx}/{len(rel_paths)}). Du kannst jetzt Anbieter/Modell wechseln und exakt hier fortsetzen."
                            )
                            self._log(f"⏸️ {paused_reason}")
                            break
                        if not pairs and mode == "ollama":
                            # Kleine lokale Modelle liefern gelegentlich kein valides JSON -> Notiz nicht verlieren
                            self._log(f"⚠️ Ollama lieferte kein gültiges JSON für {rel} – nutze Struktur-Fallback.")
                            pairs = _generate_structural_qa_for_note(
                                vault_root, rel, max_pairs=min(2, pairs_per_note), target_language=target_language
                            )
                else:
                    pairs = self._synthesize_with_llm(
                        vault_root, rel, model, tokenizer, pairs_per_note, target_language=target_language
                    )

                note_rows: List[Dict[str, Any]] = []
                for p in pairs:
                    if system_prompt.strip():
                        p["system"] = system_prompt.strip()
                    note_rows.append(p)
                    all_rows.append(p)

                # Jede Notiz sofort sichern: Abstürze/Wechsel verlieren 0 Fortschritt
                if note_rows:
                    write_dataset(dataset_name, note_rows, append=(append or first_write_done))
                    first_write_done = True

                processed_idx = idx
                remaining_now = rel_paths[processed_idx:]
                if remaining_now:
                    write_checkpoint(remaining_now, processed_idx, "Zwischenstand automatisch gesichert")
                else:
                    clear_checkpoint()

                with self._lock:
                    self.state["processed_notes"] = idx
                    self.state["generated_pairs"] = len(all_rows)
                self._log(f"({idx}/{len(rel_paths)}) {rel} → {len(pairs)} Paare (gesichert)")

            remaining = rel_paths[processed_idx:]
            if remaining and (paused_kind or restart_overrides or self._stop_event.is_set()):
                if restart_overrides:
                    reason = f"Anbieterwechsel auf {provider_label(cfg)}"
                else:
                    reason = paused_reason or "Manuell gestoppt"
                write_checkpoint(remaining, processed_idx, reason)
                self._log(f"Checkpoint gespeichert: {len(remaining)} offene Notizen können exakt hier fortgesetzt werden.")
            elif not remaining:
                clear_checkpoint()
                self._log(f"Fertig! Alle {len(rel_paths)} Notizen ({len(all_rows)} Paare) in {dataset_name} gespeichert.")

            with self._lock:
                if restart_overrides:
                    self.state["status"] = "switching"
                    self.state["message"] = f"Wechsle auf {provider_label(cfg)}..."
                elif paused_kind:
                    self.state["status"] = paused_kind
                    self.state["paused_reason"] = paused_reason
                elif self._stop_event.is_set():
                    self.state["status"] = "stopped"
                else:
                    self.state["status"] = "completed"
                self.state["current_note"] = ""
        except Exception as e:
            self._log(f"Fehler: {e}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = str(e)
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            free_cuda_memory()
            with self._lock:
                self._override = None
                self.state["switch_pending"] = False

        # GPU-Speicher ist frei -> neuen Lauf mit dem neuen Anbieter ab der gemerkten Stelle starten
        if restart_overrides is not None:
            try:
                self.resume_from_checkpoint(overrides=cfg, unload_callback=unload_callback)
            except Exception as e:  # noqa: BLE001
                self._log(f"Fehler beim Anbieterwechsel: {e}")
                with self._lock:
                    self.state["status"] = "error"
                    self.state["error"] = str(e)

    def _synthesize_with_llm(
        self,
        vault_root: Path,
        rel_path: str,
        model: Any,
        tokenizer: Any,
        pairs_per_note: int,
        target_language: str = "auto",
    ) -> List[Dict[str, Any]]:
        import torch

        md = vault_root / rel_path
        if not md.exists():
            return []
        raw = md.read_text(encoding="utf-8", errors="ignore")
        meta, body = parse_frontmatter(raw)
        cleaned = clean_markdown(body, strip_mermaid=True)
        # Keep context compact for fast 4060 Ti generation
        excerpt = cleaned[:3500]
        title = md.stem

        note_lang = str(meta.get("language", "de")).strip().lower() or "de"
        lang_code = note_lang if target_language == "auto" else target_language.strip()
        lang_name = LANGUAGE_PROMPTS.get(lang_code.lower(), {}).get("name", lang_code)

        prompt_text = (
            f"You are an expert in creating high-quality Q&A training datasets for domain LLMs.\n"
            f"Create exactly {pairs_per_note} precise, realistic question-answer pairs written in {lang_name} "
            f"based EXCLUSIVELY on the following knowledge note (translate facts accurately into {lang_name} if the note is in another language).\n"
            f"Keep technical identifiers, SAP Notes, transaction codes, and code snippets intact.\n"
            f"Reply ONLY as a valid JSON array in the format:\n"
            f'[{{"user": "Question...", "assistant": "Answer..."}}]\n\n'
            f"Note title: {title}\n"
            f"Content:\n{excerpt}"
        )

        messages = [{"role": "user", "content": prompt_text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=900,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
            )
        decoded = tokenizer.decode(
            out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        ).strip()

        # Extract JSON array from model response
        arr_match = re.search(r"\[.*\]", decoded, re.DOTALL)
        if not arr_match:
            return _generate_structural_qa_for_note(
                vault_root, rel_path, max_pairs=min(2, pairs_per_note), target_language=target_language
            )
        try:
            parsed = json.loads(arr_match.group(0))
            pairs = []
            for item in parsed:
                if isinstance(item, dict) and item.get("user") and item.get("assistant"):
                    pairs.append(
                        {
                            "user": str(item["user"]).strip(),
                            "assistant": str(item["assistant"]).strip(),
                            "meta": {"source": rel_path, "mode": "llm", "lang": lang_code},
                        }
                    )
            return pairs[:pairs_per_note]
        except Exception:
            return _generate_structural_qa_for_note(
                vault_root, rel_path, max_pairs=min(2, pairs_per_note), target_language=target_language
            )


obsidian_generator = ObsidianGeneratorService()
