"""
Bulk Damage Report & Multi-Photo Case Importer (supports 100–500+ page PDF / DOCX / TXT / MD).

Features:
- Streams large PDFs page-by-page (via pypdf / PyMuPDF) or DOCX via stdlib zipfile+XML
- Automatically extracts embedded photos from PDF / DOCX into a case folder (if enabled)
- Pairs 30–40+ case photos with matching report sections (by photo/figure reference like
  "Foto 12", "Bild 4", "Abb. 3", filename match, or sequential section distribution)
- Parses structured damage indicators (location, damage description, parts, work done, cost)
- Optionally runs an LLM refinement pass (Ollama / LM Studio / OpenAI-compatible) per chunk
- Writes:
  1. VLM multimodal training examples into VLM_DATASETS_DIR/<use_case_id>.jsonl
  2. Optionally also full text-report Q&A pairs into DATASETS_DIR/<case_id>_gutachten.jsonl
     so both Vision (VLM) and Text-LLM models benefit from 100+ page expert reports!
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from PIL import Image

from .config import DATASETS_DIR, VLM_DATASETS_DIR
from .vlm_service import IMAGE_EXTS, _safe_name, list_vlm_annotations, save_vlm_annotation

_PHOTO_REF_RE = re.compile(
    r"(?:foto|bild|abb\.?|abbildung|photo|image|fig\.?)\s*[#:\-]?\s*0*(\d{1,3})\b",
    re.IGNORECASE,
)
_COST_RE = re.compile(
    r"(?:\d{1,3}(?:[.\s]\d{3})+|\d+)(?:,\d{2})?\s*(?:€|eur|euro)\b",
    re.IGNORECASE,
)


def _extract_pdf_pages_and_images(
    pdf_path: Path, extract_images_dir: Optional[Path] = None, min_img_px: int = 120
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """Extract text page-by-page and optionally embedded images from a (100+ page) PDF."""
    pages: List[Dict[str, Any]] = []
    extracted_imgs: List[Path] = []

    try:
        import pypdf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "PDF-Import benötigt das Paket 'pypdf'. Bitte in Einstellungen → Basis-Setup oder per 'pip install pypdf' installieren."
        ) from exc

    reader = pypdf.PdfReader(str(pdf_path))
    if extract_images_dir is not None:
        extract_images_dir.mkdir(parents=True, exist_ok=True)

    img_counter = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        page_imgs: List[str] = []
        if extract_images_dir is not None:
            try:
                for img_obj in getattr(page, "images", []):
                    raw = getattr(img_obj, "data", None)
                    if not raw:
                        continue
                    try:
                        import io
                        im = Image.open(io.BytesIO(raw))
                        if min(im.size) < min_img_px:
                            continue
                        img_counter += 1
                        out_name = f"page_{page_idx:03d}_img_{img_counter:03d}.jpg"
                        out_path = extract_images_dir / out_name
                        im.convert("RGB").save(out_path, format="JPEG", quality=90)
                        extracted_imgs.append(out_path)
                        page_imgs.append(str(out_path.resolve()))
                    except Exception:
                        continue
            except Exception:
                pass
        pages.append({"page": page_idx, "text": text, "images": page_imgs})

    return pages, extracted_imgs


def _extract_docx_pages_and_images(
    docx_path: Path, extract_images_dir: Optional[Path] = None, min_img_px: int = 120
) -> Tuple[List[Dict[str, Any]], List[Path]]:
    """Extract paragraphs/tables & embedded images from a .docx report using Python stdlib only."""
    pages: List[Dict[str, Any]] = []
    extracted_imgs: List[Path] = []

    with zipfile.ZipFile(docx_path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        paragraphs: List[str] = []
        for elem in root.iter():
            tag = elem.tag.split("}")[-1]
            if tag == "p":
                texts = [t.text for t in elem.iter() if t.tag.split("}")[-1] == "t" and t.text]
                line = "".join(texts).strip()
                if line:
                    paragraphs.append(line)

        # Group paragraphs into ~2500-char virtual pages/sections
        buf: List[str] = []
        buf_len = 0
        sec_idx = 1
        for p in paragraphs:
            buf.append(p)
            buf_len += len(p)
            if buf_len >= 2500:
                pages.append({"page": sec_idx, "text": "\n".join(buf), "images": []})
                sec_idx += 1
                buf = []
                buf_len = 0
        if buf:
            pages.append({"page": sec_idx, "text": "\n".join(buf), "images": []})

        if extract_images_dir is not None:
            extract_images_dir.mkdir(parents=True, exist_ok=True)
            img_counter = 0
            for name in sorted(zf.namelist()):
                if not name.startswith("word/media/"):
                    continue
                ext = Path(name).suffix.lower()
                if ext not in IMAGE_EXTS:
                    continue
                try:
                    import io
                    raw = zf.read(name)
                    im = Image.open(io.BytesIO(raw))
                    if min(im.size) < min_img_px:
                        continue
                    img_counter += 1
                    out_path = extract_images_dir / f"docx_img_{img_counter:03d}.jpg"
                    im.convert("RGB").save(out_path, format="JPEG", quality=90)
                    extracted_imgs.append(out_path)
                except Exception:
                    continue

    return pages, extracted_imgs


def _extract_text_sections(text_path: Path) -> List[Dict[str, Any]]:
    raw = text_path.read_text(encoding="utf-8", errors="replace")
    # Split on markdown headings or blank-line blocks into ~2500-char sections
    blocks = re.split(r"\n(?=#{1,3}\s)|\n{2,}", raw)
    pages: List[Dict[str, Any]] = []
    buf: List[str] = []
    buf_len = 0
    sec_idx = 1
    for blk in blocks:
        b = blk.strip()
        if not b:
            continue
        buf.append(b)
        buf_len += len(b)
        if buf_len >= 2400:
            pages.append({"page": sec_idx, "text": "\n\n".join(buf), "images": []})
            sec_idx += 1
            buf = []
            buf_len = 0
    if buf:
        pages.append({"page": sec_idx, "text": "\n\n".join(buf), "images": []})
    return pages


def _extract_structured_fields(text: str) -> Dict[str, str]:
    """Heuristic parser for German/English damage report sections (location, indicators, parts, work, cost)."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    location_hits: List[str] = []
    indicator_hits: List[str] = []
    parts_hits: List[str] = []
    work_hits: List[str] = []

    for ln in lines:
        low = ln.lower()
        if any(k in low for k in ("bauteil", "bereich", "position", "ort", "rumpf", "steuerbord", "backbord", "bug", "heck", "dach", "wand", "motor", "deck", "location", "area")):
            location_hits.append(ln)
        if any(k in low for k in ("schaden", "riss", "bruch", "delamin", "feucht", "korros", "verform", "kratzer", "delle", "undicht", "indikator", "befund", "mangel", "damage", "crack")):
            indicator_hits.append(ln)
        if any(k in low for k in ("ersatzteil", "teile", "material", "komponente", "dichtung", "laminat", "gelcoat", "schraube", "ventil", "sensor", "parts", "material")):
            parts_hits.append(ln)
        if any(k in low for k in ("arbeit", "reparatur", "instandsetz", "erneuer", "ausbau", "einbau", "schleif", "spachtel", "lackier", "laminier", "prüf", "demontage", "montage", "work", "repair")):
            work_hits.append(ln)

    costs = _COST_RE.findall(text)
    cost_str = ", ".join(dict.fromkeys(c.strip() for c in costs[:5]))

    return {
        "location": " | ".join(location_hits[:3])[:260],
        "damage_indicators": " | ".join(indicator_hits[:4])[:380],
        "parts": " | ".join(parts_hits[:4])[:320],
        "work_done": " | ".join(work_hits[:4])[:380],
        "cost_estimate": cost_str[:120],
    }


def _refine_with_llm(
    text_chunk: str,
    case_title: str,
    photo_name: str,
    endpoint: str,
    model: str,
    api_key: str = "",
) -> Optional[str]:
    """Optional LLM pass (Ollama / LM Studio / OpenAI-compatible) to turn a raw report excerpt into a crisp structured report."""
    url = endpoint.strip().rstrip("/")
    if not url:
        return None
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        elif ":11434" in url and "/v1" not in url:
            url = f"{url}/v1/chat/completions"
        else:
            url = f"{url}/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    sys_msg = (
        "Du bist ein erfahrener Sachverständiger. Extrahiere aus dem folgenden Gutachten-Ausschnitt "
        "eine präzise, strukturierte Trainingsantwort mit exakt diesen Abschnitten:\n"
        "### 1. Betroffenes Bauteil & Position\n"
        "### 2. Schadensbild & Indikatoren\n"
        "### 3. Betroffene / ersetzte Teile\n"
        "### 4. Durchgeführte / erforderliche Arbeiten\n"
        "### 5. Kosten & Bewertung\n"
        "Nutze ausschließlich Fakten aus dem Ausschnitt."
    )
    user_msg = f"Fall: {case_title}\nFoto-Bezug: {photo_name}\n\nGutachten-Ausschnitt:\n{text_chunk[:5500]}"
    payload = {
        "model": model.strip() or "qwen3:8b",
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ],
        "temperature": 0.2,
        "max_tokens": 700,
    }
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=90)
        if r.status_code == 200:
            data = r.json()
            return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        pass
    return None


def _format_structured_answer(fields: Dict[str, str], excerpt: str, case_title: str, page_info: str) -> str:
    parts = [
        f"### 1. Betroffenes Bauteil & Position\n{fields.get('location') or f'Siehe Befund ({case_title}, {page_info})'}",
        f"### 2. Schadensbild & Indikatoren\n{fields.get('damage_indicators') or excerpt[:650]}",
        f"### 3. Betroffene / ersetzte Teile\n{fields.get('parts') or 'Gemäß Gutachten-Position (siehe Details unten)'}",
        f"### 4. Durchgeführte / erforderliche Arbeiten\n{fields.get('work_done') or 'Fachgerechte Instandsetzung gemäß Gutachten'}",
    ]
    if fields.get("cost_estimate"):
        parts.append(f"### 5. Kosten & Bewertung\nErfasste Beträge im Abschnitt: {fields['cost_estimate']}")
    parts.append(f"### Gutachten-Auszug ({page_info})\n{excerpt[:1200]}")
    return "\n\n".join(parts)


class ReportImportService:
    """Background worker for importing 100–500+ page damage reports + 30–40 case photos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state: Dict[str, Any] = {
            "status": "idle",  # idle | running | completed | stopped | error
            "case_id": "",
            "report_file": "",
            "total_pages": 0,
            "processed_items": 0,
            "total_items": 0,
            "vlm_examples_created": 0,
            "text_examples_created": 0,
            "extracted_photos": 0,
            "output_text_dataset": "",
            "message": "Bereit für Gutachten-Import (PDF / DOCX / TXT / MD).",
            "error": None,
            "logs": [],
        }

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self.state, logs=list(self.state["logs"][-80:]))

    def _log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self.state["logs"].append(f"[{ts}] {msg}")
            self.state["message"] = msg

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        self._log("Stopp-Signal gesendet – breche Import sauber ab...")
        return self.get_status()

    def start_import(self, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self.state["status"] == "running":
                raise RuntimeError("Es läuft bereits ein Gutachten-Import.")
            self._stop_event.clear()
            case_id = _safe_name(params.get("case_id") or f"fall_{datetime.now().strftime('%Y%m%d_%H%M')}")
            self.state = {
                "status": "running",
                "case_id": case_id,
                "report_file": str(params.get("report_path") or ""),
                "total_pages": 0,
                "processed_items": 0,
                "total_items": 0,
                "vlm_examples_created": 0,
                "text_examples_created": 0,
                "extracted_photos": 0,
                "output_text_dataset": "",
                "message": "Starte Gutachten-Import...",
                "error": None,
                "logs": [],
            }
        params = dict(params, case_id=case_id)
        self._thread = threading.Thread(target=self._run, args=(params,), daemon=True)
        self._thread.start()
        return self.get_status()

    def _run(self, params: Dict[str, Any]) -> None:
        try:
            use_case_id = params.get("use_case_id") or "bootsschaden_gutachter"
            case_id = params["case_id"]
            case_title = (params.get("case_title") or case_id).strip()
            report_path = Path(params["report_path"])
            photo_folder = (params.get("photo_folder") or "").strip()
            extract_embedded = bool(params.get("extract_embedded_images", True))
            also_create_text_dataset = bool(params.get("also_create_text_dataset", True))
            use_llm_refine = bool(params.get("use_llm_refine", False))
            llm_endpoint = (params.get("llm_endpoint") or "http://127.0.0.1:11434/v1").strip()
            llm_model = (params.get("llm_model") or "qwen3:8b").strip()
            llm_api_key = (params.get("llm_api_key") or "").strip()
            system_prompt = (params.get("system_prompt") or "").strip()
            default_user_prompt = (
                params.get("user_prompt")
                or f"Analysiere dieses Schadensfoto zum Fall '{case_title}' detailliert: Bauteil & Position, Schadensbild & Indikatoren, betroffene Teile, erforderliche Arbeiten und Bewertung."
            ).strip()

            if not report_path.exists() or not report_path.is_file():
                raise FileNotFoundError(f"Gutachten-Datei nicht gefunden: {report_path}")

            ext = report_path.suffix.lower()
            extract_dir = (
                VLM_DATASETS_DIR / "cases" / case_id / "extracted_photos"
                if extract_embedded
                else None
            )

            self._log(f"Lese Gutachten '{report_path.name}' ({round(report_path.stat().st_size / 1024, 1)} KB)...")
            extracted_imgs: List[Path] = []
            if ext == ".pdf":
                pages, extracted_imgs = _extract_pdf_pages_and_images(report_path, extract_dir)
            elif ext == ".docx":
                pages, extracted_imgs = _extract_docx_pages_and_images(report_path, extract_dir)
            elif ext in {".txt", ".md", ".markdown"}:
                pages = _extract_text_sections(report_path)
            else:
                raise ValueError(f"Nicht unterstütztes Gutachten-Format '{ext}'. Unterstützt: .pdf, .docx, .txt, .md")

            non_empty_pages = [p for p in pages if p["text"].strip()]
            with self._lock:
                self.state["total_pages"] = len(pages)
                self.state["extracted_photos"] = len(extracted_imgs)
            self._log(
                f"Gutachten analysiert: {len(pages)} Seiten/Abschnitte ({len(non_empty_pages)} mit Text), "
                f"{len(extracted_imgs)} eingebettete Fotos extrahiert."
            )

            # Collect all case photos (external folder + extracted from PDF/DOCX)
            case_photos: List[Path] = []
            if photo_folder:
                pf = Path(photo_folder)
                if pf.exists() and pf.is_dir():
                    for p in sorted(pf.rglob("*")):
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                            case_photos.append(p.resolve())
                    self._log(f"{len(case_photos)} Fotos aus Ordner '{pf}' geladen.")
            for ep in extracted_imgs:
                rp = ep.resolve()
                if rp not in case_photos:
                    case_photos.append(rp)

            # Build reference index: photo number -> matching report pages
            ref_to_pages: Dict[int, List[Dict[str, Any]]] = {}
            for p in non_empty_pages:
                for m in _PHOTO_REF_RE.findall(p["text"]):
                    try:
                        num = int(m)
                        ref_to_pages.setdefault(num, []).append(p)
                    except ValueError:
                        pass

            total_work = len(case_photos) + (len(non_empty_pages) if also_create_text_dataset else 0)
            with self._lock:
                self.state["total_items"] = max(1, total_work)

            # 1. Pair each case photo with matching report sections & save VLM annotations
            vlm_created = 0
            for idx, photo_path in enumerate(case_photos, start=1):
                if self._stop_event.is_set():
                    break
                # Find best matching report text for this photo
                matched_pages: List[Dict[str, Any]] = []
                # a) Direct page match if photo was extracted from a PDF page
                m_page = re.search(r"page_0*(\d+)_img", photo_path.name, re.IGNORECASE)
                if m_page:
                    pno = int(m_page.group(1))
                    matched_pages = [p for p in non_empty_pages if abs(p["page"] - pno) <= 1]
                # b) Photo number in filename (e.g. Foto_12.jpg, IMG_04.jpg, 07_rumpf.jpg)
                if not matched_pages:
                    nums = re.findall(r"\d+", photo_path.stem)
                    for n_str in nums:
                        n_val = int(n_str)
                        if n_val in ref_to_pages:
                            matched_pages = ref_to_pages[n_val][:2]
                            break
                # c) Fallback: map sequential photo index proportionally across report pages
                if not matched_pages and non_empty_pages:
                    ratio_idx = min(
                        len(non_empty_pages) - 1,
                        int(((idx - 1) / max(1, len(case_photos))) * len(non_empty_pages)),
                    )
                    matched_pages = non_empty_pages[ratio_idx : ratio_idx + 2]

                excerpt = "\n\n".join(p["text"] for p in matched_pages).strip()
                page_info = (
                    f"S. {matched_pages[0]['page']}"
                    if len(matched_pages) == 1
                    else f"S. {matched_pages[0]['page']}–{matched_pages[-1]['page']}"
                    if matched_pages
                    else "Gesamtgutachten"
                )
                fields = _extract_structured_fields(excerpt)

                assistant_answer = None
                if use_llm_refine and excerpt:
                    self._log(f"[KI-Aufbereitung] Foto {idx}/{len(case_photos)}: {photo_path.name} ({page_info})...")
                    assistant_answer = _refine_with_llm(
                        excerpt, case_title, photo_path.name, llm_endpoint, llm_model, llm_api_key
                    )
                if not assistant_answer:
                    assistant_answer = _format_structured_answer(fields, excerpt, case_title, page_info)

                save_vlm_annotation(
                    use_case_id=use_case_id,
                    image_path=str(photo_path),
                    user_prompt=default_user_prompt,
                    assistant=assistant_answer,
                    system_prompt=system_prompt,
                    case_id=case_id,
                    case_title=case_title,
                    structured_fields=fields,
                    source_report=report_path.name,
                )
                vlm_created += 1
                with self._lock:
                    self.state["vlm_examples_created"] = vlm_created
                    self.state["processed_items"] += 1
                if idx % 5 == 0 or idx == len(case_photos):
                    self._log(f"VLM-Paare gespeichert: {vlm_created}/{len(case_photos)} Fotos ({case_id}).")

            # 2. Optionally write full-report Q&A dataset for Text-LLM training (handles 100–500+ pages!)
            text_created = 0
            out_jsonl_name = ""
            if also_create_text_dataset and non_empty_pages and not self._stop_event.is_set():
                DATASETS_DIR.mkdir(parents=True, exist_ok=True)
                out_jsonl_name = f"gutachten_{case_id}.jsonl"
                out_jsonl_path = DATASETS_DIR / out_jsonl_name
                # Group pages into ~2-page chunks (clean context window for 768–1024 token QLoRA)
                chunk_size = 2
                with out_jsonl_path.open("w", encoding="utf-8") as fout:
                    for c_start in range(0, len(non_empty_pages), chunk_size):
                        if self._stop_event.is_set():
                            break
                        grp = non_empty_pages[c_start : c_start + chunk_size]
                        p_range = (
                            f"Seite {grp[0]['page']}"
                            if len(grp) == 1
                            else f"Seiten {grp[0]['page']}–{grp[-1]['page']}"
                        )
                        chunk_txt = "\n\n".join(g["text"] for g in grp).strip()
                        fields = _extract_structured_fields(chunk_txt)
                        ans = None
                        if use_llm_refine:
                            ans = _refine_with_llm(
                                chunk_txt, case_title, p_range, llm_endpoint, llm_model, llm_api_key
                            )
                        if not ans:
                            ans = _format_structured_answer(fields, chunk_txt, case_title, p_range)
                        record = {
                            "messages": [
                                {
                                    "role": "system",
                                    "content": system_prompt
                                    or "Du bist ein erfahrener Sachverständiger für Schadensgutachten. Antworte präzise mit Bauteil, Schadensindikatoren, Teilen, Arbeiten und Bewertung.",
                                },
                                {
                                    "role": "user",
                                    "content": f"Fasse Befund, Schadensindikatoren, betroffene Teile und erforderliche Arbeiten aus Gutachten '{case_title}' ({p_range}) strukturiert zusammen.",
                                },
                                {"role": "assistant", "content": ans},
                            ],
                            "metadata": {
                                "category": f"gutachten_{case_id}",
                                "subtag": p_range,
                                "source": report_path.name,
                            },
                        }
                        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                        text_created += 1
                        with self._lock:
                            self.state["text_examples_created"] = text_created
                            self.state["processed_items"] += len(grp)

                with self._lock:
                    self.state["output_text_dataset"] = out_jsonl_name
                self._log(
                    f"Text-LLM Gutachten-Datensatz erstellt: {out_jsonl_name} ({text_created} Abschnitte aus {len(non_empty_pages)} Seiten)."
                )

            with self._lock:
                self.state["status"] = "stopped" if self._stop_event.is_set() else "completed"
            self._log(
                f"Fertig! Fall '{case_title}': {vlm_created} VLM-Foto-Trainingsbeispiele"
                + (f" + {text_created} Text-Gutachten-Abschnitte ({out_jsonl_name})" if text_created else "")
                + "."
            )
        except Exception as e:
            self._log(f"Import-Fehler: {type(e).__name__}: {e}")
            with self._lock:
                self.state["status"] = "error"
                self.state["error"] = f"{type(e).__name__}: {e}"


report_importer = ReportImportService()
