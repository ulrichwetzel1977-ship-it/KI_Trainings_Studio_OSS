import json
import math
import random
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .config import DATASETS_DIR

_CACHE_LOCK = threading.Lock()
# path_str -> (mtime_ns, size, index_dict)
_DATASET_CACHE: Dict[str, Tuple[int, int, Dict[str, Any]]] = {}


def _extract_category(meta: Dict[str, Any]) -> str:
    if not isinstance(meta, dict):
        return "Allgemein"
    for key in ("module", "phase", "category", "topic"):
        val = str(meta.get(key) or "").strip()
        if val:
            return val
    src = str(meta.get("source") or meta.get("source_file") or "").strip().replace("\\", "/")
    if src:
        return src.split("/")[0] if "/" in src else src
    return "Allgemein"


def _extract_subtag(meta: Dict[str, Any]) -> str:
    if not isinstance(meta, dict):
        return ""
    for key in ("task_type", "difficulty", "mode"):
        val = str(meta.get(key) or "").strip()
        if val:
            return val
    lang = str(meta.get("lang") or "").strip()
    return lang.upper() if lang else ""


def invalidate_dataset_cache(name: str) -> None:
    try:
        key = str(_dataset_path(name))
    except Exception:
        return
    with _CACHE_LOCK:
        _DATASET_CACHE.pop(key, None)


def _get_indexed_dataset(name: str) -> Dict[str, Any]:
    path = _dataset_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Datensatz '{name}' nicht gefunden.")

    stat = path.stat()
    key = str(path)
    sig = (stat.st_mtime_ns, stat.st_size)

    with _CACHE_LOCK:
        cached = _DATASET_CACHE.get(key)
        if cached and cached[0] == sig[0] and cached[1] == sig[1]:
            return cached[2]

    rows = read_dataset(name)
    indexed_rows: List[Dict[str, Any]] = []
    cat_counts: Counter[str] = Counter()
    sub_counts: Counter[str] = Counter()
    total_chars = 0

    for r in rows:
        meta = r.get("meta") if isinstance(r.get("meta"), dict) else {}
        cat = _extract_category(meta)
        sub = _extract_subtag(meta)
        u_txt = r.get("user") or ""
        a_txt = r.get("assistant") or ""
        u_len = len(u_txt)
        a_len = len(a_txt)
        total_chars += u_len + a_len
        cat_counts[cat] += 1
        if sub:
            sub_counts[sub] += 1
        meta_blob = " ".join(f"{k} {v}" for k, v in meta.items() if v is not None).lower()
        indexed_rows.append(
            {
                "id": r["id"],
                "system": r.get("system") or "",
                "user": u_txt,
                "assistant": a_txt,
                "meta": meta,
                "category": cat,
                "subtag": sub,
                "user_len": u_len,
                "assistant_len": a_len,
                "_u": u_txt.lower(),
                "_a": a_txt.lower(),
                "_m": f"{cat.lower()} {sub.lower()} {meta_blob}",
            }
        )

    index_obj = {
        "rows": indexed_rows,
        "total": len(indexed_rows),
        "avg_chars": round(total_chars / len(indexed_rows)) if indexed_rows else 0,
        "categories": [{"name": k, "count": v} for k, v in cat_counts.most_common()],
        "subtags": [{"name": k, "count": v} for k, v in sub_counts.most_common()],
    }

    with _CACHE_LOCK:
        # Keep cache bounded to 4 large datasets in memory
        if len(_DATASET_CACHE) >= 4 and key not in _DATASET_CACHE:
            _DATASET_CACHE.pop(next(iter(_DATASET_CACHE)))
        _DATASET_CACHE[key] = (sig[0], sig[1], index_obj)

    return index_obj


def query_dataset(
    name: str,
    q: str = "",
    field: str = "all",
    category: str = "",
    subtag: str = "",
    sort: str = "id_asc",
    page: int = 1,
    page_size: int = 25,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    idx = _get_indexed_dataset(name)
    all_rows: List[Dict[str, Any]] = idx["rows"]

    q_clean = (q or "").strip()
    cat_clean = (category or "").strip()
    sub_clean = (subtag or "").strip()
    field_clean = (field or "all").strip().lower()

    # Exact #number jump (e.g. "#1234")
    exact_id: Optional[int] = None
    if q_clean.startswith("#") and q_clean[1:].isdigit():
        exact_id = int(q_clean[1:]) - 1
    elif q_clean.isdigit() and len(q_clean) <= 6 and field_clean == "all" and not cat_clean and not sub_clean:
        # Still allow normal text search if user typed a number like "2025", so only #N is exact jump
        exact_id = None

    tokens = [tok for tok in q_clean.lower().split() if tok] if (q_clean and exact_id is None) else []

    filtered: List[Dict[str, Any]] = []
    if exact_id is not None:
        if 0 <= exact_id < len(all_rows):
            filtered = [all_rows[exact_id]]
    else:
        for r in all_rows:
            if cat_clean and r["category"] != cat_clean:
                continue
            if sub_clean and r["subtag"] != sub_clean:
                continue
            if tokens:
                if field_clean == "user":
                    hay = r["_u"]
                    if not all(t in hay for t in tokens):
                        continue
                elif field_clean == "assistant":
                    hay = r["_a"]
                    if not all(t in hay for t in tokens):
                        continue
                elif field_clean == "meta":
                    hay = r["_m"]
                    if not all(t in hay for t in tokens):
                        continue
                else:
                    u_h, a_h, m_h = r["_u"], r["_a"], r["_m"]
                    if not all((t in u_h or t in a_h or t in m_h) for t in tokens):
                        continue
            filtered.append(r)

    if sort == "id_desc":
        filtered.sort(key=lambda r: r["id"], reverse=True)
    elif sort == "longest":
        filtered.sort(key=lambda r: r["assistant_len"] + r["user_len"], reverse=True)
    elif sort == "shortest":
        filtered.sort(key=lambda r: r["assistant_len"] + r["user_len"])
    # default id_asc is already in order

    page_size = max(10, min(100, int(page_size or 25)))
    total_filtered = len(filtered)
    total_pages = max(1, math.ceil(total_filtered / page_size))
    page = max(1, min(total_pages, int(page or 1)))
    start = (page - 1) * page_size
    page_rows = [
        {
            "id": r["id"],
            "system": r["system"],
            "user": r["user"],
            "assistant": r["assistant"],
            "meta": r["meta"],
            "category": r["category"],
            "subtag": r["subtag"],
            "user_len": r["user_len"],
            "assistant_len": r["assistant_len"],
        }
        for r in filtered[start : start + page_size]
    ]

    return {
        "name": name,
        "total": idx["total"],
        "filtered": total_filtered,
        "avg_chars": idx["avg_chars"],
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "facets": {
            "categories": idx["categories"],
            "subtags": idx["subtags"],
        },
        "rows": page_rows,
        "query_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def _safe_filename(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", stem).strip("._")
    if not stem:
        stem = "dataset"
    return f"{stem}.jsonl"


def _dataset_path(name: str) -> Path:
    safe = _safe_filename(name)
    path = (DATASETS_DIR / safe).resolve()
    if path.parent != DATASETS_DIR.resolve():
        raise ValueError("Ungültiger Dateiname")
    return path


def list_datasets() -> List[Dict[str, Any]]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    result: List[Dict[str, Any]] = []
    for p in sorted(DATASETS_DIR.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        count = 0
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
        except Exception:
            count = 0
        stat = p.stat()
        result.append(
            {
                "name": p.name,
                "path": str(p),
                "count": count,
                "size_kb": round(stat.st_size / 1024, 1),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        )
    return result


def read_dataset(name: str) -> List[Dict[str, Any]]:
    path = _dataset_path(name)
    if not path.exists():
        raise FileNotFoundError(f"Datensatz '{name}' nicht gefunden.")
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                msgs = obj.get("messages", [])
                system = ""
                user = ""
                assistant = ""
                for m in msgs:
                    role = m.get("role")
                    if role == "system":
                        system = m.get("content", "")
                    elif role == "user":
                        user = m.get("content", "")
                    elif role == "assistant":
                        assistant = m.get("content", "")
                rows.append(
                    {
                        "id": idx,
                        "system": system,
                        "user": user,
                        "assistant": assistant,
                        "meta": obj.get("meta", {}),
                    }
                )
            except json.JSONDecodeError:
                continue
    return rows


def _row_to_jsonl_obj(row: Dict[str, Any]) -> Dict[str, Any]:
    messages = []
    system = (row.get("system") or "").strip()
    user = (row.get("user") or "").strip()
    assistant = (row.get("assistant") or "").strip()
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    messages.append({"role": "assistant", "content": assistant})
    obj: Dict[str, Any] = {"messages": messages}
    if row.get("meta"):
        obj["meta"] = row["meta"]
    return obj


def write_dataset(name: str, rows: List[Dict[str, Any]], append: bool = False) -> Dict[str, Any]:
    path = _dataset_path(name)
    mode = "a" if append else "w"
    written = 0
    with path.open(mode, encoding="utf-8") as f:
        for row in rows:
            if not (row.get("user") or "").strip() or not (row.get("assistant") or "").strip():
                continue
            f.write(json.dumps(_row_to_jsonl_obj(row), ensure_ascii=False) + "\n")
            written += 1
    invalidate_dataset_cache(name)
    return {"name": path.name, "path": str(path), "written": written}


def add_entry(name: str, user: str, assistant: str, system: str = "") -> List[Dict[str, Any]]:
    rows = read_dataset(name) if _dataset_path(name).exists() else []
    rows.append({"system": system, "user": user, "assistant": assistant})
    write_dataset(name, rows, append=False)
    return rows


def update_entry(
    name: str, entry_id: int, user: str, assistant: str, system: Optional[str] = None
) -> List[Dict[str, Any]]:
    rows = read_dataset(name)
    if entry_id < 0 or entry_id >= len(rows):
        raise IndexError("Eintrag nicht gefunden.")
    rows[entry_id]["user"] = user
    rows[entry_id]["assistant"] = assistant
    if system is not None:
        rows[entry_id]["system"] = system
    write_dataset(name, rows, append=False)
    return rows


def delete_entry(name: str, entry_id: int) -> List[Dict[str, Any]]:
    rows = read_dataset(name)
    if entry_id < 0 or entry_id >= len(rows):
        raise IndexError("Eintrag nicht gefunden.")
    rows.pop(entry_id)
    write_dataset(name, rows, append=False)
    return rows


def delete_dataset(name: str) -> None:
    path = _dataset_path(name)
    invalidate_dataset_cache(name)
    if path.exists():
        path.unlink()


def merge_datasets(
    source_names: List[str],
    target_name: str,
    deduplicate: bool = True,
    shuffle: bool = True,
    overwrite: bool = True,
    keep_source_meta: bool = True,
) -> Dict[str, Any]:
    """Kombiniert mehrere .jsonl-Dateien in eine gemeinsame Lerndatei (optional dedupliziert & gemischt)."""
    clean_sources = [str(s).strip() for s in (source_names or []) if str(s).strip()]
    if not clean_sources:
        raise ValueError("Bitte mindestens eine Quell-Datei auswählen.")
    clean_target = (target_name or "").strip()
    if not clean_target:
        raise ValueError("Bitte einen Ziel-Dateinamen angeben.")
    if not clean_target.endswith(".jsonl"):
        clean_target += ".jsonl"

    target_path = _dataset_path(clean_target)
    if target_path.exists() and not overwrite:
        raise ValueError(f"Ziel-Datei '{target_path.name}' existiert bereits (Überschreiben aktivieren oder anderen Namen wählen).")

    combined: List[Dict[str, Any]] = []
    source_stats: List[Dict[str, Any]] = []
    seen_keys: set[Tuple[str, str]] = set()
    total_input = 0
    duplicates_removed = 0

    for src in clean_sources:
        src_path = _dataset_path(src)
        if not src_path.exists():
            raise FileNotFoundError(f"Quelldatei '{src}' nicht gefunden.")
        rows = read_dataset(src_path.name)
        src_kept = 0
        for r in rows:
            u = (r.get("user") or "").strip()
            a = (r.get("assistant") or "").strip()
            if not u or not a:
                continue
            total_input += 1
            if deduplicate:
                key = (re.sub(r"\s+", " ", u.lower()), re.sub(r"\s+", " ", a.lower()))
                if key in seen_keys:
                    duplicates_removed += 1
                    continue
                seen_keys.add(key)
            meta = dict(r.get("meta") or {}) if isinstance(r.get("meta"), dict) else {}
            if keep_source_meta and not meta.get("merged_from"):
                meta["merged_from"] = src_path.name
            combined.append(
                {
                    "system": r.get("system") or "",
                    "user": u,
                    "assistant": a,
                    "meta": meta,
                }
            )
            src_kept += 1
        source_stats.append({"name": src_path.name, "total": len(rows), "kept": src_kept})

    if not combined:
        raise ValueError("Die ausgewählten Dateien enthalten keine gültigen Trainingspaare.")

    if shuffle and len(combined) > 1:
        rng = random.Random(42)
        rng.shuffle(combined)

    res = write_dataset(target_path.name, combined, append=False)
    return {
        "name": res["name"],
        "path": res["path"],
        "written": res["written"],
        "total_input": total_input,
        "duplicates_removed": duplicates_removed,
        "shuffled": shuffle,
        "sources": source_stats,
    }
