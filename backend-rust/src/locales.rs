use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde_json::{json, Value};
use std::fs;
use std::sync::Arc;

use crate::AppState;

pub async fn api_list_locales(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut items = Vec::new();
    if let Ok(entries) = fs::read_dir(&state.config.locales_dir) {
        let mut files: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
            .collect();
        files.sort();
        for p in files {
            let code = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_lowercase();
            if code.is_empty() || code.starts_with('_') {
                continue;
            }
            let mut name = code.to_uppercase();
            if let Ok(text) = fs::read_to_string(&p) {
                if let Ok(val) = serde_json::from_str::<Value>(&text) {
                    if let Some(n) = val.get("langName").and_then(|v| v.as_str()) {
                        name = n.to_string();
                    }
                }
            }
            items.push(json!({"code": code, "name": name}));
        }
    }
    Json(json!({"locales": items, "engine": "rust-control-plane"}))
}

pub async fn api_get_locale(
    State(state): State<Arc<AppState>>,
    AxumPath(code): AxumPath<String>,
) -> impl IntoResponse {
    let safe: String = code
        .to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let path = state.config.locales_dir.join(format!("{}.json", safe));
    match fs::read_to_string(&path) {
        Ok(text) => match serde_json::from_str::<Value>(&text) {
            Ok(val) => Json(val).into_response(),
            Err(e) => (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"detail": format!("Ungültige JSON-Sprachdatei: {}", e)})),
            )
                .into_response(),
        },
        Err(_) => (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": format!("Sprachdatei '{}.json' nicht gefunden.", safe)})),
        )
            .into_response(),
    }
}
