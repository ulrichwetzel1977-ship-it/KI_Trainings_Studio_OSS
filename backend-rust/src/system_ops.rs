use axum::{http::StatusCode, response::IntoResponse, Json};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use walkdir::WalkDir;

const SUPPORTED_EXTS: &[&str] = &[
    ".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".xml", ".html", ".htm", ".docx", ".pdf",
];

#[derive(Deserialize)]
pub struct OpenFolderRequest {
    pub path: String,
}

#[derive(Deserialize)]
pub struct ScanDocsRequest {
    pub docs_path: String,
}

pub async fn api_open_folder(Json(req): Json<OpenFolderRequest>) -> impl IntoResponse {
    let mut target = PathBuf::from(req.path.trim());
    if target.is_file() {
        if let Some(parent) = target.parent() {
            target = parent.to_path_buf();
        }
    }
    if !target.exists() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": format!("Ordner nicht gefunden: {}", target.display())})),
        )
            .into_response();
    }

    #[cfg(target_os = "windows")]
    let res = Command::new("explorer").arg(&target).spawn();
    #[cfg(target_os = "macos")]
    let res = Command::new("open").arg(&target).spawn();
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    let res = Command::new("xdg-open").arg(&target).spawn();

    match res {
        Ok(_) => Json(json!({"ok": true, "engine": "rust-control-plane"})).into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"detail": format!("Explorer konnte nicht geöffnet werden: {}", e)})),
        )
            .into_response(),
    }
}

fn is_supported_ext(p: &Path) -> Option<String> {
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| format!(".{}", s.to_lowercase()))?;
    if SUPPORTED_EXTS.contains(&ext.as_str()) {
        Some(ext)
    } else {
        None
    }
}

fn strip_xml_or_html(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().min(64 * 1024));
    let mut in_tag = false;
    for ch in raw.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => {
                in_tag = false;
                out.push(' ');
            }
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn read_docx_text(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| e.to_string())?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| e.to_string())?;
    let mut doc_xml = archive.by_name("word/document.xml").map_err(|e| e.to_string())?;
    let mut xml = String::new();
    doc_xml.read_to_string(&mut xml).map_err(|e| e.to_string())?;
    Ok(strip_xml_or_html(&xml)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" "))
}

pub async fn api_scan_docs(Json(req): Json<ScanDocsRequest>) -> impl IntoResponse {
    let p = PathBuf::from(req.docs_path.trim());
    if req.docs_path.trim().is_empty() || !p.exists() {
        return Json(json!({
            "exists": false,
            "count": 0,
            "by_ext": {},
            "sample_files": [],
            "files": [],
            "pdf_supported": false,
            "engine": "rust-control-plane",
        }));
    }

    let mut by_ext: HashMap<String, usize> = HashMap::new();
    let mut files = Vec::new();
    let mut sample_files = Vec::new();
    let mut total = 0usize;

    let iter_paths: Vec<PathBuf> = if p.is_file() {
        vec![p]
    } else {
        WalkDir::new(&p)
            .max_depth(8)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                if e.depth() > 0 && (name.starts_with('.') || name == "node_modules" || name == "__pycache__" || name == "target") {
                    return false;
                }
                true
            })
            .flatten()
            .filter(|e| e.file_type().is_file())
            .map(|e| e.into_path())
            .take(500)
            .collect()
    };

    for f in iter_paths {
        let Some(ext) = is_supported_ext(&f) else {
            continue;
        };
        total += 1;
        *by_ext.entry(ext.clone()).or_insert(0) += 1;
        let name = f.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
        if sample_files.len() < 8 {
            sample_files.push(name.clone());
        }
        if files.len() < 100 {
            let kb = fs::metadata(&f)
                .map(|m| ((m.len() as f64 / 1024.0) * 10.0).round() / 10.0)
                .unwrap_or(0.0);
            files.push(json!({
                "name": name,
                "path": f.to_string_lossy(),
                "ext": ext,
                "size_kb": kb,
            }));
        }
    }

    Json(json!({
        "exists": true,
        "count": total,
        "by_ext": by_ext,
        "sample_files": sample_files,
        "files": files,
        "pdf_supported": true,
        "engine": "rust-control-plane",
    }))
}

pub async fn api_read_doc(Json(req): Json<ScanDocsRequest>) -> impl IntoResponse {
    let p = PathBuf::from(req.docs_path.trim());
    if !p.exists() || !p.is_file() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": format!("Dokument nicht gefunden: {}", req.docs_path)})),
        )
            .into_response();
    }
    let Some(ext) = is_supported_ext(&p) else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Dateityp wird für die Vorschau nicht unterstützt."})),
        )
            .into_response();
    };

    let max_chars = 30_000usize;
    let content = if ext == ".docx" {
        match read_docx_text(&p) {
            Ok(t) => t,
            Err(e) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({"detail": format!("DOCX-Lesefehler: {}", e)})),
                )
                    .into_response()
            }
        }
    } else if ext == ".pdf" {
        "(PDF-Vorschau benötigt PDF-Textextraktor – Text wird beim Training über den ML-Worker extrahiert.)".to_string()
    } else {
        let raw = fs::read_to_string(&p).unwrap_or_default();
        if ext == ".html" || ext == ".htm" {
            strip_xml_or_html(&raw)
        } else {
            raw
        }
    };

    let char_count = content.chars().count();
    let truncated = char_count > max_chars;
    let preview: String = content.chars().take(max_chars).collect();

    Json(json!({
        "name": p.file_name().and_then(|s| s.to_str()).unwrap_or(""),
        "path": p.to_string_lossy(),
        "ext": ext,
        "chars": char_count,
        "truncated": truncated,
        "content": preview,
        "engine": "rust-control-plane",
    }))
    .into_response()
}
