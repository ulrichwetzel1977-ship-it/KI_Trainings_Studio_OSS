import json
import re
from datetime import datetime
from typing import Any, Dict, List

from .config import USE_CASES_FILE

TRAINING_TYPES: List[Dict[str, Any]] = [
    {
        "id": "vlm_multimodal",
        "label": "Multimodal VLM (Bild → Gutachten / Analyse)",
        "short": "VLM Bild→Text",
        "tab": "vlm",
        "description": "Kombiniert Fotos mit Fachwissen (z. B. Schadensanalyse, Ursache, Reparaturplan, Kostenschätzung).",
    },
    {
        "id": "text_qlora",
        "label": "Text-LLM QLoRA (Dokumente / Q&A → Experten-Chat)",
        "short": "Text-LLM QLoRA",
        "tab": "obsidian",
        "description": "Trainiert Sprachmodelle auf Textwissen, Obsidian-OKF-Notizen, Regeln und Fachsprache.",
    },
    {
        "id": "vision_classify",
        "label": "Bild-Klassifikation (Foto → Feste Kategorie)",
        "short": "Bild-Klassifikation",
        "tab": "vision",
        "description": "Ordnet Bilder blitzschnell festen Klassen zu (z. B. OK vs. Defekt, Bauteil-Typen) inkl. ONNX-Export.",
    },
]

DEFAULT_USE_CASES: List[Dict[str, Any]] = [
    {
        "id": "bootsschaden_gutachter",
        "name": "Bootsschaden-Analyse & Kostenschätzung",
        "icon": "⛵",
        "training_type": "vlm_multimodal",
        "description": "Analysiert Fotos von Schäden an Rumpf, Aufbauten, Rigg & Technik – leitet wahrscheinliche Ursache, Reparatur-Arbeitsschritte und eine realistische Kostenspanne ab.",
        "recommended_model": "google/gemma-4-E2B-it",
        "system_prompt": (
            "Du bist ein erfahrener Bootsbau- und Yacht-Sachverständiger (GFK, Holz, Aluminium, Rigg & Technik).\n"
            "Analysiere das gezeigte Schadensfoto strukturiert, sachlich und praxisnah.\n"
            "Gib Kosten immer als realistische Von-Bis-Spanne (netto + geschätzte Arbeitsstunden) an und weise auf mögliche verdeckte Strukturschäden hin."
        ),
        "default_prompt": (
            "Analysiere diesen Bootsschaden vollständig: Betroffenes Bauteil & Material, Schadensbild, "
            "wahrscheinliche Ursache/Hergang, erforderliche Reparatur-Arbeitsschritte sowie geschätzte Kosten (Von-Bis) und Arbeitsstunden."
        ),
        "response_template": (
            "## 1. Bauteil & Material\n"
            "- Bereich: (z. B. Rumpf Unterwasserschiff / Freibord / Aufbau / Rigg)\n"
            "- Material: (z. B. GFK, Gelcoat, Teak, Aluminium)\n\n"
            "## 2. Schadensbild & Schweregrad\n"
            "- Beschreibung:\n"
            "- Schweregrad: (Leicht / Mittel / Schwer / Strukturell)\n\n"
            "## 3. Vermutliche Ursache / Hergang\n"
            "- (z. B. Grundberührung, Steg-/Dalbenkontakt, Überlast am Rigg, Osmose)\n\n"
            "## 4. Erforderliche Arbeitsschritte\n"
            "1. \n"
            "2. \n"
            "3. \n\n"
            "## 5. Kostenschätzung & Aufwand\n"
            "- Geschätzte Arbeitszeit: ca. XX – XX Std.\n"
            "- Materialkosten: ca. XXX € – XXX €\n"
            "- Gesamtkosten (netto): ca. X.XXX € – X.XXX €\n"
            "- Hinweis zu verdeckten Schäden: (z. B. Feuchtigkeitsmessung / Laminatprüfung vor Ort nötig)"
        ),
        "builtin": True,
        "created": "2026-12-05",
    },
    {
        "id": "obsidian_okf_experte",
        "name": "Obsidian OKF Wissens-Experte",
        "icon": "📚",
        "training_type": "text_qlora",
        "description": "Trainiert ein lokales Fach-LLM auf deine strukturierte Obsidian-OKF-Bibliothek (SAP, Architektur, Regeln) inkl. Mehrsprachigkeit und Ollama-Export.",
        "recommended_model": "google/gemma-4-E2B-it",
        "system_prompt": (
            "Du bist ein präziser SAP-S/4HANA- und OKF-Wissensassistent. "
            "Antworte klar, strukturiert und nenne Transaktionen sowie SAP Notes exakt."
        ),
        "default_prompt": "Beantworte Fachfragen präzise auf Basis der OKF-Wissensdatenbank.",
        "response_template": "",
        "builtin": True,
        "created": "2026-12-05",
    },
    {
        "id": "bauteil_bild_klassifikation",
        "name": "Schnelle Bild-Klassifikation (Kategorien)",
        "icon": "🖼️",
        "training_type": "vision_classify",
        "description": "Sortiert Fotos automatisiert in feste Kategorien (z. B. Schadenstyp, Bauteil, OK/Defekt) mit ResNet/MobileNet/ConvNeXt und 1-Klick ONNX-Export.",
        "recommended_model": "resnet18",
        "system_prompt": "",
        "default_prompt": "",
        "response_template": "",
        "builtin": True,
        "created": "2026-12-05",
    },
]


def _safe_id(name: str) -> str:
    clean = re.sub(r"[^a-z0-9_]", "_", name.strip().lower())
    clean = re.sub(r"_+", "_", clean).strip("_")
    return clean or f"use_case_{datetime.now().strftime('%Y%m%d_%H%M')}"


def _load_all() -> List[Dict[str, Any]]:
    if not USE_CASES_FILE.exists():
        USE_CASES_FILE.write_text(
            json.dumps(DEFAULT_USE_CASES, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return list(DEFAULT_USE_CASES)
    try:
        data = json.loads(USE_CASES_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data
    except Exception:
        pass
    return list(DEFAULT_USE_CASES)


def _save_all(items: List[Dict[str, Any]]) -> None:
    USE_CASES_FILE.write_text(
        json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def list_use_cases() -> List[Dict[str, Any]]:
    return _load_all()


def get_use_case(use_case_id: str) -> Dict[str, Any]:
    for uc in _load_all():
        if uc["id"] == use_case_id:
            return uc
    raise KeyError(f"Anwendungsfall '{use_case_id}' nicht gefunden.")


def create_use_case(payload: Dict[str, Any]) -> Dict[str, Any]:
    items = _load_all()
    name = (payload.get("name") or "").strip()
    if not name:
        raise ValueError("Name des Anwendungsfalls darf nicht leer sein.")
    base_id = _safe_id(payload.get("id") or name)
    existing_ids = {x["id"] for x in items}
    uid = base_id
    suffix = 2
    while uid in existing_ids:
        uid = f"{base_id}_{suffix}"
        suffix += 1

    t_type = payload.get("training_type", "vlm_multimodal")
    if t_type not in {t["id"] for t in TRAINING_TYPES}:
        raise ValueError(f"Unbekannte Trainingsart: {t_type}")

    new_uc = {
        "id": uid,
        "name": name,
        "icon": (payload.get("icon") or "🎯").strip()[:4],
        "training_type": t_type,
        "description": (payload.get("description") or "").strip(),
        "recommended_model": (payload.get("recommended_model") or "google/gemma-4-E2B-it").strip(),
        "system_prompt": (payload.get("system_prompt") or "").strip(),
        "default_prompt": (payload.get("default_prompt") or "").strip(),
        "response_template": (payload.get("response_template") or "").strip(),
        "builtin": False,
        "created": datetime.now().strftime("%Y-%m-%d"),
    }
    items.append(new_uc)
    _save_all(items)
    return new_uc


def delete_use_case(use_case_id: str) -> Dict[str, Any]:
    items = _load_all()
    kept = []
    found = False
    for uc in items:
        if uc["id"] == use_case_id:
            if uc.get("builtin"):
                raise ValueError("Standard-Anwendungsfälle können nicht gelöscht werden.")
            found = True
        else:
            kept.append(uc)
    if not found:
        raise KeyError(f"Anwendungsfall '{use_case_id}' nicht gefunden.")
    _save_all(kept)
    return {"ok": True, "deleted": use_case_id}
