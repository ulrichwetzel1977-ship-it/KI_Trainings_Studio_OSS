"""KI-Themen-Recherche & Trainingskatalog-Generator:
Erstellt Trainingsdaten (.jsonl) zu einem frei wählbaren Thema per KI + optionaler Web-Recherche
(DuckDuckGo / Wikipedia) über Ollama, Claude Code CLI, ChatGPT/OpenAI oder Antigravity/Gemini.
Unterstützt Lehrplan-Planung, Live-Anbieterwechsel, Checkpoint-Fortsetzung und sofortiges Speichern.
"""

import html
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import TRAINING_ROOT
from .dataset_manager import write_dataset
from .external_synthesizer import _dispatch_provider, _extract_json_array
from .obsidian_okf import EXTERNAL_MODES, MODE_LABELS, QUOTA_KEYWORDS
from .usage_tracker import usage_tracker

TOPIC_CHECKPOINT_FILE = TRAINING_ROOT / "topic_research_checkpoint.json"
TOPIC_MIXES_FILE = TRAINING_ROOT / "topic_task_mixes.json"
SWITCHABLE_KEYS = ("mode", "external_api_key", "external_model", "cli_path", "ollama_url")

SUPPORTED_DOC_EXTENSIONS = {
    ".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm", ".docx", ".pdf",
}

BUILTIN_TASK_TYPES: List[Dict[str, str]] = [
    # --- Fachthemen & Recherche ---
    {
        "id": "fachantwort",
        "label": "Fachantwort & Erklärung",
        "category": "fach",
        "prompt": "Fundierte, strukturierte Fachantworten mit klaren Definitionen, Zusammenhängen, Beispielen und Praxisbezug",
    },
    {
        "id": "fach_recherche",
        "label": "Tiefenrecherche & Fakten",
        "category": "fach",
        "prompt": "Tiefenrecherche und Faktenanalyse mit Hintergrundwissen, aktuellem Stand, Vor-/Nachteilen und Quellenbezug",
    },
    {
        "id": "vergleich_bewertung",
        "label": "Vergleich & Bewertung",
        "category": "fach",
        "prompt": "Systematischer Vergleich von Optionen/Methoden mit Entscheidungsmatrix, Kriterien und klarer Empfehlung",
    },
    {
        "id": "fallstudie_praxis",
        "label": "Fallstudien & Praxis",
        "category": "fach",
        "prompt": "Konkrete Praxisfälle und Szenarien mit realistischer Problemstellung und schrittweiser Expertenlösung",
    },
    {
        "id": "prozess_anleitung",
        "label": "Prozesse & Checklisten",
        "category": "fach",
        "prompt": "Klare Prozessabläufe, Schritt-für-Schritt-Leitfäden, Verantwortlichkeiten und sofort nutzbare Checklisten",
    },
    {
        "id": "recht_compliance",
        "label": "Richtlinien & Compliance",
        "category": "fach",
        "prompt": "Regelwerke, Normen, gesetzliche/interne Anforderungen, Risiken und konkrete Prüf- & Umsetzungspunkte",
    },
    {
        "id": "kommunikation_beratung",
        "label": "Beratung & Kommunikation",
        "category": "fach",
        "prompt": "Verständliche Beratung, Management-Summary, Einwandbehandlung und adressatengerechte Kommunikation",
    },
    # --- Eigene Dokumente & Wissensbasis ---
    {
        "id": "doc_qa",
        "label": "Dokumenten-Q&A",
        "category": "docs",
        "prompt": "Präzise Beantwortung konkreter Fragen direkt auf Basis der eigenen Dokumente inkl. Quellen-/Dokumentenangabe",
    },
    {
        "id": "doc_summary",
        "label": "Zusammenfassung",
        "category": "docs",
        "prompt": "Kompakte Zusammenfassungen, Executive Summaries, Kernaussagen und offene Punkte aus Dokumenten",
    },
    {
        "id": "doc_extraction",
        "label": "Fakten- & Risiko-Extraktion",
        "category": "docs",
        "prompt": "Strukturierte Extraktion von Kennzahlen, Fristen, Pflichten, Anforderungen und Risiken aus Dokumenten",
    },
    {
        "id": "doc_cross_check",
        "label": "Abgleich & Prüfung",
        "category": "docs",
        "prompt": "Abgleich mehrerer Dokumente, Aufdecken von Lücken, Widersprüchen und Handlungsbedarf",
    },
    # --- Software, IT & SAP ---
    {
        "id": "code_generation",
        "label": "Code-Generierung",
        "category": "software",
        "prompt": "Code-Generierung & produktionsreife Praxisbeispiele",
    },
    {
        "id": "code_review_refactoring",
        "label": "Review & Refactoring",
        "category": "software",
        "prompt": "Code-Review & Refactoring (Anti-Pattern → Best Practice)",
    },
    {
        "id": "debugging_performance",
        "label": "Debugging & Performance",
        "category": "software",
        "prompt": "Fehleranalyse, Debugging & Performance-Optimierung",
    },
    {
        "id": "architecture",
        "label": "Architektur & Design",
        "category": "software",
        "prompt": "Architektur- & Design-Entscheidungen",
    },
    {
        "id": "customizing",
        "label": "Customizing / Konfig",
        "category": "software",
        "prompt": "Customizing, Konfiguration & Prozess-Einstellungen",
    },
    {
        "id": "best_practice",
        "label": "Best Practices",
        "category": "software",
        "prompt": "Konzepte, Standards & Best Practices",
    },
]

BUILTIN_TASK_MIXES: List[Dict[str, Any]] = [
    {
        "id": "fachthemen_experte",
        "name": "📚 Fachthemen & Experten-Recherche",
        "description": "Fundierte Fachantworten, Tiefenrecherche, Vergleiche, Fallstudien & Checklisten (ohne Code-Fokus).",
        "task_types": ["fachantwort", "fach_recherche", "vergleich_bewertung", "fallstudie_praxis", "prozess_anleitung"],
        "default_system_prompt": "Du bist ein erfahrener Fachexperte. Antworte präzise, strukturiert, faktenbasiert und praxisnah mit klaren Überschriften und konkreten Handlungsempfehlungen.",
        "custom_instructions": "",
        "builtin": True,
    },
    {
        "id": "dokumente_wissen",
        "name": "📄 Eigene Dokumente & Wissensbasis",
        "description": "Durchsucht deine eigenen Dateien für präzise Dokumenten-Q&A, Zusammenfassungen, Extraktion & Abgleich.",
        "task_types": ["doc_qa", "doc_summary", "doc_extraction", "doc_cross_check", "fachantwort"],
        "default_system_prompt": "Du bist ein präziser Dokumenten- und Wissensanalyst. Stütze deine Antworten strikt auf die vorliegenden Dokumente, nenne Quellen/Dokumentnamen und erfinde keine nicht belegten Fakten.",
        "custom_instructions": "Beziehe dich konkret auf die Inhalte der bereitgestellten Dokumente und kennzeichne Annahmen klar.",
        "builtin": True,
    },
    {
        "id": "business_beratung",
        "name": "💼 Business, Prozesse & Compliance",
        "description": "Ideal für Fachabteilungen, Richtlinien, Risikoanalyse, Entscheidungsmatrizen & Beratung.",
        "task_types": ["fachantwort", "prozess_anleitung", "recht_compliance", "vergleich_bewertung", "kommunikation_beratung"],
        "default_system_prompt": "Du bist ein Senior Fach- und Prozessberater. Liefere klare, prüfsichere Antworten mit strukturierten Abläufen, Risiken und konkreten Empfehlungen.",
        "custom_instructions": "",
        "builtin": True,
    },
    {
        "id": "software_sap",
        "name": "💻 Software, Code & SAP",
        "description": "Klassischer Entwickler-Mix: Code-Generierung, Review, Debugging, Architektur & Best Practices.",
        "task_types": ["code_generation", "code_review_refactoring", "debugging_performance", "architecture", "best_practice"],
        "default_system_prompt": "Du bist ein erfahrener Software- und SAP-Experte und schreibst präzise, produktionsreife Lösungen nach aktuellen Standards.",
        "custom_instructions": "",
        "builtin": True,
    },
    {
        "id": "allrounder",
        "name": "🌟 Allrounder (Fach + Dokumente + Praxis)",
        "description": "Ausgewogener Mix aus Fachantworten, Recherche, eigenen Dokumenten, Fallstudien & Best Practices.",
        "task_types": ["fachantwort", "fach_recherche", "doc_qa", "doc_summary", "fallstudie_praxis", "best_practice"],
        "default_system_prompt": "Du bist ein vielseitiger Fachexperte und Berater. Kombiniere fundiertes Fachwissen, Quellenanalyse und praxisnahe Beispiele zu klaren, hilfreichen Antworten.",
        "custom_instructions": "",
        "builtin": True,
    },
]

TASK_TYPE_LABELS = {t["id"]: t["prompt"] for t in BUILTIN_TASK_TYPES}
SOFTWARE_TASK_IDS = {"code_generation", "code_review_refactoring", "debugging_performance", "architecture", "customizing"}


def _slugify_id(name: str, prefix: str = "custom") -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
    return f"{prefix}_{slug or int(time.time())}"


def _load_custom_mix_store() -> Dict[str, Any]:
    if not TOPIC_MIXES_FILE.exists():
        return {"mixes": [], "task_types": []}
    try:
        data = json.loads(TOPIC_MIXES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {
                "mixes": data.get("mixes") if isinstance(data.get("mixes"), list) else [],
                "task_types": data.get("task_types") if isinstance(data.get("task_types"), list) else [],
            }
    except Exception:
        pass
    return {"mixes": [], "task_types": []}


def _save_custom_mix_store(store: Dict[str, Any]) -> None:
    TOPIC_MIXES_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOPIC_MIXES_FILE.write_text(json.dumps(store, indent=2, ensure_ascii=False), encoding="utf-8")


def get_task_mixes_and_types() -> Dict[str, Any]:
    store = _load_custom_mix_store()
    all_types = [dict(t, builtin=True) for t in BUILTIN_TASK_TYPES] + [
        dict(t, builtin=False) for t in store["task_types"]
    ]
    all_mixes = [dict(m, builtin=True) for m in BUILTIN_TASK_MIXES] + [
        dict(m, builtin=False) for m in store["mixes"]
    ]
    return {"task_types": all_types, "mixes": all_mixes}


def save_custom_mix(
    name: str,
    task_types: List[str],
    description: str = "",
    default_system_prompt: str = "",
    custom_instructions: str = "",
    mix_id: str = "",
) -> Dict[str, Any]:
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Bitte einen Namen für den Aufgabenmix angeben.")
    clean_types = [str(t).strip() for t in (task_types or []) if str(t).strip()]
    if not clean_types:
        raise ValueError("Bitte mindestens einen Aufgabentyp für den Mix auswählen.")

    store = _load_custom_mix_store()
    builtin_ids = {m["id"] for m in BUILTIN_TASK_MIXES}
    target_id = mix_id.strip() if mix_id and mix_id.strip() not in builtin_ids else ""
    if not target_id:
        base_id = _slugify_id(clean_name, "mix")
        existing_ids = {m["id"] for m in store["mixes"]} | builtin_ids
        target_id = base_id
        n = 2
        while target_id in existing_ids:
            target_id = f"{base_id}_{n}"
            n += 1

    entry = {
        "id": target_id,
        "name": clean_name,
        "description": description.strip() or f"Eigener Mix mit {len(clean_types)} Aufgabentypen",
        "task_types": clean_types,
        "default_system_prompt": default_system_prompt.strip(),
        "custom_instructions": custom_instructions.strip(),
        "builtin": False,
    }
    store["mixes"] = [m for m in store["mixes"] if m.get("id") != target_id]
    store["mixes"].append(entry)
    _save_custom_mix_store(store)
    return entry


def delete_custom_mix(mix_id: str) -> bool:
    store = _load_custom_mix_store()
    before = len(store["mixes"])
    store["mixes"] = [m for m in store["mixes"] if m.get("id") != mix_id]
    if len(store["mixes"]) == before:
        return False
    _save_custom_mix_store(store)
    return True


def save_custom_task_type(label: str, prompt: str, category: str = "custom", type_id: str = "") -> Dict[str, Any]:
    clean_label = label.strip()
    clean_prompt = prompt.strip() or clean_label
    if not clean_label:
        raise ValueError("Bitte einen Namen für den eigenen Aufgabentyp angeben.")

    store = _load_custom_mix_store()
    builtin_ids = {t["id"] for t in BUILTIN_TASK_TYPES}
    target_id = type_id.strip() if type_id and type_id.strip() not in builtin_ids else ""
    if not target_id:
        base_id = _slugify_id(clean_label, "task")
        existing_ids = {t["id"] for t in store["task_types"]} | builtin_ids
        target_id = base_id
        n = 2
        while target_id in existing_ids:
            target_id = f"{base_id}_{n}"
            n += 1

    entry = {
        "id": target_id,
        "label": clean_label,
        "category": category if category in {"fach", "docs", "software", "custom"} else "custom",
        "prompt": clean_prompt,
        "builtin": False,
    }
    store["task_types"] = [t for t in store["task_types"] if t.get("id") != target_id]
    store["task_types"].append(entry)
    _save_custom_mix_store(store)
    return entry


def delete_custom_task_type(type_id: str) -> bool:
    store = _load_custom_mix_store()
    before = len(store["task_types"])
    store["task_types"] = [t for t in store["task_types"] if t.get("id") != type_id]
    if len(store["task_types"]) == before:
        return False
    _save_custom_mix_store(store)
    return True


def _resolve_task_descriptions(task_ids: List[str]) -> str:
    store = _load_custom_mix_store()
    lookup = dict(TASK_TYPE_LABELS)
    for t in store["task_types"]:
        lookup[t["id"]] = t.get("prompt") or t.get("label") or t["id"]
    return "; ".join(lookup.get(tid, tid) for tid in task_ids)


def _read_document_text(path: Path, max_chars: int = 120_000) -> str:
    ext = path.suffix.lower()
    try:
        if ext == ".docx":
            with zipfile.ZipFile(path, "r") as zf:
                xml_bytes = zf.read("word/document.xml")
            root = ET.fromstring(xml_bytes)
            texts = [el.text for el in root.iter() if el.text and el.tag.endswith("}t")]
            return " ".join(texts)[:max_chars]
        if ext == ".pdf":
            for mod_name in ("pypdf", "PyPDF2"):
                try:
                    mod = __import__(mod_name)
                    reader = mod.PdfReader(str(path))
                    parts = []
                    for page in reader.pages[:80]:
                        txt = page.extract_text() or ""
                        if txt:
                            parts.append(txt)
                        if sum(len(p) for p in parts) >= max_chars:
                            break
                    return "\n".join(parts)[:max_chars]
                except Exception:
                    continue
            try:
                import fitz  # type: ignore
                doc = fitz.open(str(path))
                parts = [page.get_text("text") for page in doc[:80]]
                doc.close()
                return "\n".join(parts)[:max_chars]
            except Exception:
                return ""
        raw = path.read_text(encoding="utf-8", errors="replace")
        if ext in {".html", ".htm"}:
            raw = html.unescape(TAG_RE.sub(" ", raw))
        return raw[:max_chars]
    except Exception:
        return ""


def _iter_doc_files(docs_path: str, max_files: int = 400) -> List[Path]:
    p = Path(docs_path.strip())
    if not docs_path.strip() or not p.exists():
        return []
    if p.is_file():
        return [p] if p.suffix.lower() in SUPPORTED_DOC_EXTENSIONS else []
    files: List[Path] = []
    for item in p.rglob("*"):
        if len(files) >= max_files:
            break
        if item.is_file() and item.suffix.lower() in SUPPORTED_DOC_EXTENSIONS:
            if any(part.startswith(".") or part in {"node_modules", "__pycache__", ".venv"} for part in item.parts):
                continue
            files.append(item)
    return files


def scan_local_documents(docs_path: str) -> Dict[str, Any]:
    p = Path(docs_path.strip())
    if not docs_path.strip() or not p.exists():
        return {"exists": False, "count": 0, "by_ext": {}, "sample_files": [], "files": [], "pdf_supported": _has_pdf_reader()}
    files = _iter_doc_files(docs_path)
    by_ext: Dict[str, int] = {}
    file_entries: List[Dict[str, Any]] = []
    for f in files:
        ext = f.suffix.lower()
        by_ext[ext] = by_ext.get(ext, 0) + 1
        if len(file_entries) < 80:
            try:
                kb = round(f.stat().st_size / 1024, 1)
            except Exception:
                kb = 0.0
            file_entries.append({"name": f.name, "path": str(f), "ext": ext, "size_kb": kb})
    return {
        "exists": True,
        "count": len(files),
        "by_ext": by_ext,
        "sample_files": [f.name for f in files[:8]],
        "files": file_entries,
        "pdf_supported": _has_pdf_reader(),
    }


def read_local_document_preview(file_path: str, max_chars: int = 30_000) -> Dict[str, Any]:
    p = Path(file_path.strip())
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Dokument nicht gefunden: {file_path}")
    if p.suffix.lower() not in SUPPORTED_DOC_EXTENSIONS:
        raise ValueError(f"Dateityp '{p.suffix}' wird für die Vorschau nicht unterstützt.")
    content = _read_document_text(p, max_chars=max_chars + 1)
    truncated = len(content) > max_chars
    return {
        "name": p.name,
        "path": str(p),
        "ext": p.suffix.lower(),
        "chars": len(content),
        "truncated": truncated,
        "content": content[:max_chars],
    }


def _has_pdf_reader() -> bool:
    for mod in ("pypdf", "PyPDF2", "fitz"):
        try:
            __import__(mod)
            return True
        except Exception:
            continue
    return False


def search_local_documents(docs_path: str, query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Durchsucht eigene lokale Dokumente (MD, TXT, DOCX, PDF, CSV, JSON, HTML) nach relevanten Textstellen."""
    files = _iter_doc_files(docs_path)
    if not files:
        return []
    tokens = [w for w in re.findall(r"[a-zA-ZäöüÄÖÜß0-9]{3,}", (query or "").lower())]
    uniq_tokens = list(dict.fromkeys(tokens))[:18]

    scored: List[tuple[float, Dict[str, str]]] = []
    chunk_size = 1200
    step = 950
    for f in files:
        text = _read_document_text(f)
        if not text or len(text.strip()) < 30:
            continue
        name_low = f.name.lower()
        name_bonus = sum(2.5 for t in uniq_tokens if t in name_low)
        for start in range(0, len(text), step):
            chunk = text[start : start + chunk_size].strip()
            if len(chunk) < 40:
                continue
            low = chunk.lower()
            if uniq_tokens:
                distinct_hits = sum(1 for t in uniq_tokens if t in low)
                freq_hits = sum(min(4, low.count(t)) for t in uniq_tokens)
                score = name_bonus + distinct_hits * 3.0 + freq_hits * 0.6
            else:
                score = 1.0
            if score > 0:
                scored.append((score, {"file": f.name, "path": str(f), "snippet": re.sub(r"\s+", " ", chunk)[:1100]}))
            if start > 40_000:
                break

    scored.sort(key=lambda x: x[0], reverse=True)
    # Diversify: max 2 chunks per file
    out: List[Dict[str, str]] = []
    per_file: Dict[str, int] = {}
    for _score, item in scored:
        fn = item["file"]
        if per_file.get(fn, 0) >= 2:
            continue
        per_file[fn] = per_file.get(fn, 0) + 1
        out.append(item)
        if len(out) >= max_results:
            break
    return out


def _format_doc_context(snippets: List[Dict[str, str]]) -> str:
    if not snippets:
        return ""
    lines = [
        "Relevante Auszüge aus den EIGENEN DOKUMENTEN des Nutzers "
        "(bevorzuge diese Fakten, nenne bei Bedarf den Dokumentnamen und erfinde nichts hinzu):"
    ]
    for i, s in enumerate(snippets, start=1):
        lines.append(f"[Dok {i}: {s.get('file', '')}] {s.get('snippet', '')}")
    return "\n".join(lines)

LANG_NAMES = {
    "de": "German",
    "en": "English",
    "de_en_code": "German for explanations and questions, English for code, identifiers and technical comments",
    "fr": "French",
    "es": "Spanish",
}

TAG_RE = re.compile(r"<[^>]+>")


def _save_topic_checkpoint(data: Dict[str, Any]) -> None:
    payload = dict(data, saved_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    TOPIC_CHECKPOINT_FILE.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_topic_checkpoint() -> Optional[Dict[str, Any]]:
    if not TOPIC_CHECKPOINT_FILE.exists():
        return None
    try:
        return json.loads(TOPIC_CHECKPOINT_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_topic_checkpoint() -> None:
    if TOPIC_CHECKPOINT_FILE.exists():
        TOPIC_CHECKPOINT_FILE.unlink(missing_ok=True)


def search_web_snippets(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Leichtgewichtige Web-Recherche ohne API-Key (DuckDuckGo HTML + Wikipedia Fallback)."""
    results: List[Dict[str, str]] = []
    q = query.strip()
    if not q:
        return results

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Accept-Language": "de-DE,de;q=0.9,en;q=0.8",
    }

    # 1. DuckDuckGo HTML endpoint
    try:
        url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": q})
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=10) as resp:
            page = resp.read().decode("utf-8", errors="replace")

        titles = re.findall(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', page, re.DOTALL)
        snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|div|span)>', page, re.DOTALL)
        for idx, (href, raw_title) in enumerate(titles[:max_results]):
            title = html.unescape(TAG_RE.sub("", raw_title)).strip()
            snippet = html.unescape(TAG_RE.sub("", snippets[idx])).strip() if idx < len(snippets) else ""
            if title or snippet:
                results.append({"title": title, "snippet": snippet, "url": href})
    except Exception:
        pass

    # 2. Wikipedia API fallback if DuckDuckGo returned fewer than 2 hits
    if len(results) < 2:
        try:
            wiki_url = (
                "https://de.wikipedia.org/w/api.php?"
                + urllib.parse.urlencode(
                    {
                        "action": "query",
                        "list": "search",
                        "srsearch": q,
                        "srlimit": max(2, max_results - len(results)),
                        "format": "json",
                    }
                )
            )
            req = urllib.request.Request(wiki_url, headers=headers, method="GET")
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            for item in (data.get("query") or {}).get("search", []):
                title = str(item.get("title", "")).strip()
                snippet = html.unescape(TAG_RE.sub("", str(item.get("snippet", "")))).strip()
                if title:
                    results.append(
                        {
                            "title": f"Wikipedia: {title}",
                            "snippet": snippet,
                            "url": f"https://de.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}",
                        }
                    )
        except Exception:
            pass

    return results[:max_results]


def _format_web_context(snippets: List[Dict[str, str]]) -> str:
    if not snippets:
        return ""
    lines = ["Aktuelle Web-Recherche-Ergebnisse (nutze relevante Fakten, erfinde nichts dazu):"]
    for i, s in enumerate(snippets, start=1):
        lines.append(f"[{i}] {s.get('title', '')}: {s.get('snippet', '')}")
    return "\n".join(lines)


def _provider_label(cfg: Dict[str, Any]) -> str:
    mode = cfg.get("mode", "ollama")
    base = MODE_LABELS.get(mode, mode)
    model = str(cfg.get("external_model", "")).strip()
    return f"{base} · {model}" if model else base


def plan_subtopics(
    topic: str,
    goal: str,
    subtopic_count: int,
    mode: str,
    target_language: str = "de_en_code",
    use_web_research: bool = True,
    use_local_docs: bool = False,
    docs_path: str = "",
    external_api_key: str = "",
    external_model: str = "",
    cli_path: str = "",
    ollama_url: str = "",
) -> Dict[str, Any]:
    """Lässt das gewählte KI-Modell einen strukturierten Lehrplan (Unterthemen) für das Thema entwerfen."""
    if mode not in EXTERNAL_MODES:
        raise ValueError(f"Für die KI-Themen-Recherche unterstützte Modi: {sorted(EXTERNAL_MODES)}")

    count = max(3, min(40, int(subtopic_count or 10)))
    web_hits = search_web_snippets(f"{topic} {goal[:80]}", max_results=5) if use_web_research else []
    web_ctx = _format_web_context(web_hits)
    doc_hits = search_local_documents(docs_path, f"{topic} {goal}", max_results=6) if (use_local_docs and docs_path.strip()) else []
    doc_ctx = _format_doc_context(doc_hits)
    lang_desc = LANG_NAMES.get(target_language, "German")

    context_blocks = "\n\n".join(b for b in (doc_ctx, web_ctx) if b)

    prompt = (
        f"You are a senior curriculum designer for fine-tuning domain-specific LLMs.\n"
        f"Create a comprehensive, non-overlapping training curriculum of exactly {count} distinct subtopics "
        f"for the following topic:\n"
        f"Topic: {topic}\n"
        f"Goal / Target Quality: {goal or 'High-quality, current, practical expert knowledge and well-structured domain answers.'}\n"
        f"Language: {lang_desc}\n\n"
        f"{context_blocks}\n\n"
        f"Reply ONLY as a valid JSON array with no markdown fences and no extra prose:\n"
        f'[{{"title": "Short subtopic title", "focus": "Specific concepts, facts, standards, questions or document areas to cover"}}]'
    )

    in_tok = max(1, len(prompt) // 4)
    raw, in_tok, out_tok, cost_usd = _dispatch_provider(
        mode, prompt, external_api_key, external_model, cli_path, ollama_url, in_tok
    )
    usage_tracker.record_usage(mode, in_tok, out_tok, cost_usd)

    parsed = _extract_json_array(raw)
    subtopics: List[Dict[str, str]] = []
    for item in parsed:
        t = str(item.get("title") or item.get("topic") or "").strip()
        f = str(item.get("focus") or item.get("description") or "").strip()
        if t:
            subtopics.append({"title": t, "focus": f})

    if not subtopics:
        raise RuntimeError("Das Modell konnte keinen gültigen JSON-Lehrplan erzeugen. Bitte erneut versuchen oder anderes Modell wählen.")

    return {"subtopics": subtopics[:count], "web_sources": len(web_hits), "doc_sources": len(doc_hits)}


class TopicResearchGeneratorService:
    """Generiert Trainingsdaten (.jsonl) aus einem Thema + Unterthemen-Lehrplan per KI + optionaler Web-Recherche."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._override: Optional[Dict[str, Any]] = None
        self.state: Dict[str, Any] = {
            "status": "idle",
            "mode": "ollama",
            "provider_label": "",
            "topic": "",
            "total_subtopics": 0,
            "processed_subtopics": 0,
            "generated_pairs": 0,
            "current_subtopic": "",
            "dataset_name": "",
            "message": "",
            "error": None,
            "paused_reason": "",
            "switch_pending": False,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(
                self.state,
                logs=list(self.state["logs"][-50:]),
                checkpoint=load_topic_checkpoint(),
            )

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop(self) -> None:
        self._stop_event.set()
        self._log("Abbruch angefordert – stoppe nach aktuellem Unterthema...")

    def start_generation(
        self,
        topic: str,
        goal: str,
        subtopics: List[Dict[str, str]],
        dataset_name: str,
        mode: str = "ollama",
        pairs_per_subtopic: int = 8,
        append: bool = True,
        target_language: str = "de_en_code",
        task_types: Optional[List[str]] = None,
        use_web_research: bool = True,
        use_local_docs: bool = False,
        docs_path: str = "",
        custom_mix_instructions: str = "",
        system_prompt: str = "",
        external_api_key: str = "",
        external_model: str = "",
        cli_path: str = "",
        ollama_url: str = "",
    ) -> Dict[str, Any]:
        if mode not in EXTERNAL_MODES:
            raise ValueError(f"Unbekannter KI-Modus: {mode}")
        clean_subs = [
            {"title": str(s.get("title", "")).strip(), "focus": str(s.get("focus", "")).strip()}
            for s in subtopics
            if str(s.get("title", "")).strip()
        ]
        if not clean_subs:
            raise ValueError("Bitte mindestens ein Unterthema angeben oder zuerst den Lehrplan generieren.")

        cfg = {
            "mode": mode,
            "external_api_key": external_api_key,
            "external_model": external_model,
            "cli_path": cli_path,
            "ollama_url": ollama_url,
        }
        selected_tasks = task_types or ["fachantwort", "fach_recherche", "fallstudie_praxis", "best_practice"]

        with self._lock:
            if self.state["status"] == "running":
                raise RuntimeError("Es läuft bereits eine KI-Themen-Generierung.")
            self._stop_event.clear()
            self._override = None
            self.state = {
                "status": "running",
                "mode": mode,
                "provider_label": _provider_label(cfg),
                "topic": topic,
                "total_subtopics": len(clean_subs),
                "processed_subtopics": 0,
                "generated_pairs": 0,
                "current_subtopic": "",
                "dataset_name": dataset_name,
                "message": "Starte KI-Themen-Generierung...",
                "error": None,
                "paused_reason": "",
                "switch_pending": False,
                "logs": [],
            }

        self._thread = threading.Thread(
            target=self._run,
            args=(
                topic,
                goal,
                clean_subs,
                dataset_name,
                max(1, min(25, int(pairs_per_subtopic or 8))),
                append,
                target_language,
                selected_tasks,
                use_web_research,
                bool(use_local_docs and docs_path.strip()),
                docs_path.strip(),
                custom_mix_instructions.strip(),
                system_prompt,
                cfg,
            ),
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def switch_provider(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        ov = {k: v for k, v in overrides.items() if k in SWITCHABLE_KEYS and v is not None}
        if ov.get("mode") not in EXTERNAL_MODES:
            raise ValueError(f"Unbekannter KI-Modus: {ov.get('mode')}")
        with self._lock:
            if self.state["status"] != "running":
                raise RuntimeError("Es läuft aktuell keine KI-Themen-Generierung. Nutze stattdessen 'Fortsetzen'.")
            self._override = ov
            self.state["switch_pending"] = True
        self._log(f"🔄 Anbieterwechsel vorgemerkt → {_provider_label(ov)} (ab nächstem Unterthema).")
        return self.get_status()

    def resume_from_checkpoint(self, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cp = load_topic_checkpoint()
        if not cp or not cp.get("remaining_subtopics"):
            raise ValueError("Kein gespeicherter Themen-Checkpoint vorhanden.")

        ov = {k: v for k, v in (overrides or {}).items() if k in SWITCHABLE_KEYS and v is not None}
        mode = ov.get("mode") or cp.get("mode") or "ollama"
        mode_changed = mode != cp.get("mode")

        def pick(key: str, default: str = "") -> str:
            if key in ov:
                return ov[key]
            if mode_changed and key in {"external_model", "cli_path", "ollama_url"}:
                return ""
            return str(cp.get(key, default))

        return self.start_generation(
            topic=cp["topic"],
            goal=cp.get("goal", ""),
            subtopics=cp["remaining_subtopics"],
            dataset_name=cp["dataset_name"],
            mode=mode,
            pairs_per_subtopic=int(cp.get("pairs_per_subtopic", 8)),
            append=True,
            target_language=cp.get("target_language", "de_en_code"),
            task_types=cp.get("task_types"),
            use_web_research=bool(cp.get("use_web_research", True)),
            use_local_docs=bool(cp.get("use_local_docs", False)),
            docs_path=str(cp.get("docs_path", "")),
            custom_mix_instructions=str(cp.get("custom_mix_instructions", "")),
            system_prompt=cp.get("system_prompt", ""),
            external_api_key=ov.get("external_api_key", ""),
            external_model=pick("external_model"),
            cli_path=pick("cli_path"),
            ollama_url=pick("ollama_url"),
        )

    def _run(
        self,
        topic: str,
        goal: str,
        subtopics: List[Dict[str, str]],
        dataset_name: str,
        pairs_per_subtopic: int,
        append: bool,
        target_language: str,
        task_types: List[str],
        use_web_research: bool,
        use_local_docs: bool,
        docs_path: str,
        custom_mix_instructions: str,
        system_prompt: str,
        cfg: Dict[str, Any],
    ) -> None:
        lang_desc = LANG_NAMES.get(target_language, "German")
        task_desc = _resolve_task_descriptions(task_types)
        has_code_focus = any(t in SOFTWARE_TASK_IDS for t in task_types)
        total_pairs = 0
        processed_idx = 0
        first_write_done = False
        paused_kind = ""
        paused_reason = ""

        def save_cp(remaining: List[Dict[str, str]], done: int, reason: str) -> None:
            _save_topic_checkpoint(
                {
                    "topic": topic,
                    "goal": goal,
                    "dataset_name": dataset_name,
                    "mode": cfg["mode"],
                    "pairs_per_subtopic": pairs_per_subtopic,
                    "target_language": target_language,
                    "task_types": task_types,
                    "use_web_research": use_web_research,
                    "use_local_docs": use_local_docs,
                    "docs_path": docs_path,
                    "custom_mix_instructions": custom_mix_instructions,
                    "system_prompt": system_prompt,
                    "external_model": cfg["external_model"],
                    "cli_path": cfg["cli_path"],
                    "ollama_url": cfg["ollama_url"],
                    "processed_count": done,
                    "total_count": len(subtopics),
                    "remaining_subtopics": remaining,
                    "reason": reason,
                }
            )

        try:
            self._log(
                f"Starte KI-Themen-Generierung via {_provider_label(cfg)} für '{topic}' ({len(subtopics)} Unterthemen × {pairs_per_subtopic} Paare)..."
            )
            save_cp(list(subtopics), 0, "Lauf unterbrochen / Neustart")

            for idx, sub in enumerate(subtopics, start=1):
                if self._stop_event.is_set():
                    break

                with self._lock:
                    ov, self._override = self._override, None
                    if ov:
                        self.state["switch_pending"] = False
                if ov:
                    if cfg["mode"] != ov["mode"]:
                        for k in ("external_model", "cli_path", "ollama_url"):
                            if k not in ov:
                                ov[k] = ""
                        ov["external_api_key"] = ov.get("external_api_key", "")
                    elif not ov.get("external_api_key"):
                        ov["external_api_key"] = cfg["external_api_key"]
                    cfg.update(ov)
                    with self._lock:
                        self.state["mode"] = cfg["mode"]
                        self.state["provider_label"] = _provider_label(cfg)
                    self._log(f"✅ Anbieter gewechselt → {_provider_label(cfg)}")

                sub_title = sub["title"]
                sub_focus = sub.get("focus", "")
                with self._lock:
                    self.state["current_subtopic"] = sub_title

                web_ctx = ""
                if use_web_research:
                    hits = search_web_snippets(f"{topic} {sub_title} {sub_focus[:60]}", max_results=4)
                    web_ctx = _format_web_context(hits)
                    if hits:
                        self._log(f"🌐 ({idx}/{len(subtopics)}) {len(hits)} Web-Quellen für '{sub_title}' gefunden")

                doc_ctx = ""
                doc_hits: List[Dict[str, str]] = []
                if use_local_docs and docs_path:
                    doc_hits = search_local_documents(docs_path, f"{topic} {sub_title} {sub_focus}", max_results=5)
                    doc_ctx = _format_doc_context(doc_hits)
                    if doc_hits:
                        files_used = ", ".join(dict.fromkeys(h["file"] for h in doc_hits))
                        self._log(f"📄 ({idx}/{len(subtopics)}) {len(doc_hits)} Dokumenten-Auszüge gefunden ({files_used})")

                context_blocks = "\n\n".join(b for b in (doc_ctx, web_ctx) if b)
                extra_instr = f"Additional Custom Mix Instructions: {custom_mix_instructions}\n" if custom_mix_instructions else ""
                style_rule = (
                    "Each answer must be thorough, structured with markdown headings/code blocks where appropriate, "
                    "and follow current industry best practices. Never invent non-existent APIs or syntax."
                    if has_code_focus
                    else "Each answer must be a thorough, well-structured expert domain answer (using clear markdown headings, "
                    "bullet points, tables or checklists where helpful — do NOT force programming code unless the topic explicitly asks for it). "
                    "Stay strictly factual and cite provided user document names when answering from documents."
                )

                prompt = (
                    f"You are a senior domain expert creating high-quality Q&A fine-tuning data for an AI model.\n"
                    f"Main Topic: {topic}\n"
                    f"Overall Goal: {goal or 'Accurate, well-structured, practical expert knowledge.'}\n"
                    f"Subtopic ({idx}/{len(subtopics)}): {sub_title}\n"
                    f"Specific Focus: {sub_focus or sub_title}\n"
                    f"Task Types to mix: {task_desc}\n"
                    f"{extra_instr}"
                    f"Language: {lang_desc}\n\n"
                    f"{context_blocks}\n\n"
                    f"Create exactly {pairs_per_subtopic} diverse, deeply practical, non-redundant question-answer pairs.\n"
                    f"{style_rule}\n"
                    f"Reply ONLY as a valid JSON array with no markdown fences and no extra prose:\n"
                    f'[{{"user": "Realistic user question/task...", "assistant": "Detailed expert answer..."}}]'
                )

                try:
                    in_tok = max(1, len(prompt) // 4)
                    raw, in_tok, out_tok, cost_usd = _dispatch_provider(
                        cfg["mode"],
                        prompt,
                        cfg["external_api_key"],
                        cfg["external_model"],
                        cfg["cli_path"],
                        cfg["ollama_url"],
                        in_tok,
                    )
                    usage_tracker.record_usage(cfg["mode"], in_tok, out_tok, cost_usd)
                except Exception as ext_err:
                    low = str(ext_err).lower()
                    quota_hit = any(k in low for k in QUOTA_KEYWORDS)
                    paused_kind = "paused_budget" if quota_hit else "paused_error"
                    what = "Anbieter-Limit erreicht" if quota_hit else "Anbieter-Fehler"
                    paused_reason = (
                        f"{what} bei {_provider_label(cfg)}: {str(ext_err)[:280]} "
                        f"(Unterthema {idx}/{len(subtopics)}). Anbieter wechseln & exakt hier fortsetzen!"
                    )
                    self._log(f"⏸️ {paused_reason}")
                    break

                parsed = _extract_json_array(raw)
                sub_rows: List[Dict[str, Any]] = []
                for item in parsed[:pairs_per_subtopic]:
                    u = str(item.get("user") or "").strip()
                    a = str(item.get("assistant") or "").strip()
                    if not u or not a:
                        continue
                    row: Dict[str, Any] = {
                        "user": u,
                        "assistant": a,
                        "meta": {
                            "source": "topic_research",
                            "topic": topic,
                            "subtopic": sub_title,
                            "mode": cfg["mode"],
                            "model": cfg["external_model"],
                            "web_research": use_web_research,
                            "local_docs": use_local_docs,
                            "doc_sources": [h["file"] for h in doc_hits] if doc_hits else [],
                        },
                    }
                    if system_prompt.strip():
                        row["system"] = system_prompt.strip()
                    sub_rows.append(row)

                if sub_rows:
                    write_dataset(dataset_name, sub_rows, append=(append or first_write_done))
                    first_write_done = True
                    total_pairs += len(sub_rows)

                processed_idx = idx
                remaining_now = subtopics[processed_idx:]
                if remaining_now:
                    save_cp(remaining_now, processed_idx, "Zwischenstand automatisch gesichert")
                else:
                    clear_topic_checkpoint()

                with self._lock:
                    self.state["processed_subtopics"] = idx
                    self.state["generated_pairs"] = total_pairs
                self._log(f"({idx}/{len(subtopics)}) '{sub_title}' → {len(sub_rows)} Paare gespeichert")

            remaining = subtopics[processed_idx:]
            if remaining and (paused_kind or self._stop_event.is_set()):
                save_cp(remaining, processed_idx, paused_reason or "Manuell gestoppt")
                self._log(f"Checkpoint gespeichert: {len(remaining)} offene Unterthemen.")
            elif not remaining:
                clear_topic_checkpoint()
                self._log(f"Fertig! {total_pairs} Paare in {dataset_name} gespeichert.")

            with self._lock:
                if paused_kind:
                    self.state["status"] = paused_kind
                    self.state["paused_reason"] = paused_reason
                elif self._stop_event.is_set():
                    self.state["status"] = "stopped"
                else:
                    self.state["status"] = "completed"
                self.state["current_subtopic"] = ""
        except Exception as exc:
            self._log(f"Fehler: {exc}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = str(exc)


topic_research_generator = TopicResearchGeneratorService()
