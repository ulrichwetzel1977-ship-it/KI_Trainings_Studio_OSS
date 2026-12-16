use axum::{extract::State, http::StatusCode, response::IntoResponse, Json};
use chrono::Local;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use walkdir::WalkDir;

use crate::AppState;

#[derive(Deserialize)]
pub struct ObsidianScanRequest {
    pub vault_path: String,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct ObsidianNote {
    pub rel_path: String,
    pub folder: String,
    pub top_folder: String,
    pub title: String,
    #[serde(rename = "type")]
    pub note_type: String,
    pub status: String,
    pub obsidian_status: String,
    pub language: String,
    pub tags: Vec<String>,
    pub aliases: Vec<String>,
    pub parent: String,
    pub word_count: usize,
}

fn parse_frontmatter(content: &str) -> (HashMap<String, String>, Vec<String>, Vec<String>, &str) {
    let mut scalars = HashMap::new();
    let mut tags = Vec::new();
    let mut aliases = Vec::new();

    let trimmed = content.trim_start_matches('\u{feff}');
    if !trimmed.starts_with("---") {
        return (scalars, tags, aliases, content);
    }
    let rest = &trimmed[3..];
    let Some(end_idx) = rest.find("\n---") else {
        return (scalars, tags, aliases, content);
    };
    let fm = &rest[..end_idx];
    let body = &rest[end_idx + 4..];

    let mut current_list: Option<&str> = None;
    for raw_line in fm.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(item) = line.strip_prefix("- ") {
            let val = item.trim().trim_matches(&['"', '\''][..]).trim_start_matches('#').to_string();
            if !val.is_empty() {
                match current_list {
                    Some("tags") => tags.push(val),
                    Some("aliases") => aliases.push(val),
                    _ => {}
                }
            }
            continue;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_lowercase();
            let val = v.trim();
            if val.is_empty() {
                current_list = match key.as_str() {
                    "tags" | "tag" => Some("tags"),
                    "aliases" | "alias" => Some("aliases"),
                    _ => None,
                };
            } else {
                current_list = None;
                if (key == "tags" || key == "aliases") && val.starts_with('[') && val.ends_with(']') {
                    let inner = &val[1..val.len() - 1];
                    for part in inner.split(',') {
                        let clean = part.trim().trim_matches(&['"', '\''][..]).trim_start_matches('#').to_string();
                        if !clean.is_empty() {
                            if key == "tags" {
                                tags.push(clean);
                            } else {
                                aliases.push(clean);
                            }
                        }
                    }
                } else {
                    scalars.insert(key, val.trim_matches(&['"', '\''][..]).to_string());
                }
            }
        }
    }

    (scalars, tags, aliases, body)
}

fn cache_file(state: &AppState) -> PathBuf {
    state.config.training_root.join("obsidian_last_scan_rust.json")
}

pub async fn api_obsidian_scan(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ObsidianScanRequest>,
) -> impl IntoResponse {
    let t0 = Instant::now();
    let root = PathBuf::from(req.vault_path.trim());
    if !root.exists() || !root.is_dir() {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": format!("Obsidian Vault nicht gefunden: {}", req.vault_path)})),
        )
            .into_response();
    }

    let mut notes = Vec::new();
    let mut folders = BTreeSet::new();
    let mut types = BTreeSet::new();
    let mut statuses = BTreeSet::new();
    let mut languages = BTreeSet::new();
    let mut tag_counts: HashMap<String, usize> = HashMap::new();

    for entry in WalkDir::new(&root)
        .into_iter()
        .filter_entry(|e| {
            let name = e.file_name().to_string_lossy();
            !(e.depth() > 0 && (name.starts_with('.') || name == "node_modules" || name == ".obsidian" || name == ".trash"))
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()).map(|s| s.to_lowercase()).as_deref() != Some("md") {
            continue;
        }
        let rel = match path.strip_prefix(&root) {
            Ok(r) => r.to_string_lossy().replace('\\', "/"),
            Err(_) => continue,
        };
        let content = match fs::read_to_string(path) {
            Ok(c) => c,
            Err(_) => continue,
        };
        let (fm, tags, aliases, body) = parse_frontmatter(&content);
        let folder = path
            .parent()
            .and_then(|p| p.strip_prefix(&root).ok())
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_default();
        let top_folder = folder.split('/').next().unwrap_or("").to_string();
        let default_title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_string();
        let title = fm.get("title").cloned().filter(|s| !s.is_empty()).unwrap_or(default_title);
        let note_type = fm.get("type").cloned().unwrap_or_default();
        let status = fm.get("status").cloned().unwrap_or_default();
        let obsidian_status = fm.get("obsidian_status").cloned().unwrap_or_default();
        let language = fm.get("language").or_else(|| fm.get("lang")).cloned().unwrap_or_default();
        let parent = fm.get("parent").cloned().unwrap_or_default();
        let word_count = body.split_whitespace().count();

        if !top_folder.is_empty() {
            folders.insert(top_folder.clone());
        }
        if !note_type.is_empty() {
            types.insert(note_type.clone());
        }
        if !status.is_empty() {
            statuses.insert(status.clone());
        }
        if !language.is_empty() {
            languages.insert(language.clone());
        }
        for tg in &tags {
            *tag_counts.entry(tg.to_lowercase()).or_insert(0) += 1;
        }

        notes.push(ObsidianNote {
            rel_path: rel,
            folder,
            top_folder,
            title,
            note_type,
            status,
            obsidian_status,
            language,
            tags,
            aliases,
            parent,
            word_count,
        });
    }

    notes.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    let mut top_tags: Vec<(String, usize)> = tag_counts.into_iter().collect();
    top_tags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_tags.truncate(40);

    let payload = json!({
        "vault_path": root.to_string_lossy(),
        "total_notes": notes.len(),
        "folders": folders.into_iter().collect::<Vec<_>>(),
        "types": types.into_iter().collect::<Vec<_>>(),
        "statuses": statuses.into_iter().collect::<Vec<_>>(),
        "languages": languages.into_iter().collect::<Vec<_>>(),
        "top_tags": top_tags,
        "notes": notes,
        "scanned_at": Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        "scan_ms": (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0,
        "engine": "rust-control-plane",
    });

    if let Ok(text) = serde_json::to_string(&payload) {
        let _ = fs::write(cache_file(&state), text);
    }

    Json(payload).into_response()
}

pub async fn api_obsidian_last_scan(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    if let Ok(text) = fs::read_to_string(cache_file(&state)) {
        if let Ok(val) = serde_json::from_str::<Value>(&text) {
            return Json(json!({"has_scan": true, "scan": val, "engine": "rust-control-plane"}));
        }
    }
    Json(json!({"has_scan": false, "scan": null, "engine": "rust-control-plane"}))
}
