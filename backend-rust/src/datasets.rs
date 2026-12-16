use axum::{
    extract::{Path as AxumPath, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use chrono::{DateTime, Local};
use parking_lot::RwLock;
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

use crate::AppState;

#[derive(Clone, Debug, Serialize)]
pub struct DatasetInfo {
    pub name: String,
    pub path: String,
    pub count: usize,
    pub size_kb: f64,
    pub modified: String,
}

#[derive(Clone, Debug)]
struct IndexedRow {
    id: usize,
    system: String,
    user: String,
    assistant: String,
    meta: Value,
    category: String,
    subtag: String,
    user_len: usize,
    assistant_len: usize,
    u_low: String,
    a_low: String,
    m_low: String,
}

#[derive(Clone, Debug)]
struct DatasetIndex {
    mtime_ms: u128,
    size: u64,
    rows: Vec<IndexedRow>,
    avg_chars: usize,
    categories: Vec<(String, usize)>,
    subtags: Vec<(String, usize)>,
}

pub struct DatasetEngine {
    datasets_dir: PathBuf,
    cache: RwLock<HashMap<String, Arc<DatasetIndex>>>,
}

impl DatasetEngine {
    pub fn new(datasets_dir: PathBuf) -> Self {
        Self {
            datasets_dir,
            cache: RwLock::new(HashMap::new()),
        }
    }

    pub fn cached_count(&self) -> usize {
        self.cache.read().len()
    }

    fn safe_filename(name: &str) -> String {
        let base = Path::new(name)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("dataset.jsonl");
        let stem = Path::new(base)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dataset");
        let clean: String = stem
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let trimmed = clean.trim_matches(|c| c == '.' || c == '_');
        let final_stem = if trimmed.is_empty() { "dataset" } else { trimmed };
        format!("{}.jsonl", final_stem)
    }

    fn dataset_path(&self, name: &str) -> PathBuf {
        self.datasets_dir.join(Self::safe_filename(name))
    }

    fn invalidate(&self, path: &Path) {
        self.cache.write().remove(&path.to_string_lossy().to_string());
    }

    fn extract_category(meta: &Value) -> String {
        if let Some(obj) = meta.as_object() {
            for key in ["module", "phase", "category", "topic"] {
                if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                    let t = v.trim();
                    if !t.is_empty() {
                        return t.to_string();
                    }
                }
            }
            for key in ["source", "source_file", "merged_from"] {
                if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                    let t = v.trim().replace('\\', "/");
                    if !t.is_empty() {
                        return t.split('/').next().unwrap_or(&t).to_string();
                    }
                }
            }
        }
        "Allgemein".to_string()
    }

    fn extract_subtag(meta: &Value) -> String {
        if let Some(obj) = meta.as_object() {
            for key in ["task_type", "difficulty", "mode"] {
                if let Some(v) = obj.get(key).and_then(|v| v.as_str()) {
                    let t = v.trim();
                    if !t.is_empty() {
                        return t.to_string();
                    }
                }
            }
            if let Some(v) = obj.get("lang").and_then(|v| v.as_str()) {
                let t = v.trim();
                if !t.is_empty() {
                    return t.to_uppercase();
                }
            }
        }
        String::new()
    }

    fn load_or_get_index(&self, name: &str) -> Result<Arc<DatasetIndex>, (StatusCode, String)> {
        let path = self.dataset_path(name);
        let md = fs::metadata(&path)
            .map_err(|_| (StatusCode::NOT_FOUND, format!("Datensatz '{}' nicht gefunden.", name)))?;
        let mtime_ms = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let size = md.len();
        let key = path.to_string_lossy().to_string();

        if let Some(existing) = self.cache.read().get(&key) {
            if existing.mtime_ms == mtime_ms && existing.size == size {
                return Ok(Arc::clone(existing));
            }
        }

        let file = File::open(&path)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Lesefehler: {}", e)))?;
        let reader = BufReader::with_capacity(256 * 1024, file);

        let mut rows = Vec::new();
        let mut cat_counts: HashMap<String, usize> = HashMap::new();
        let mut sub_counts: HashMap<String, usize> = HashMap::new();
        let mut total_chars: usize = 0;

        for (idx, line_res) in reader.lines().enumerate() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => continue,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let mut system = String::new();
            let mut user = String::new();
            let mut assistant = String::new();
            if let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) {
                for m in msgs {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
                    match role {
                        "system" => system = content.to_string(),
                        "user" => user = content.to_string(),
                        "assistant" => assistant = content.to_string(),
                        _ => {}
                    }
                }
            }
            let meta = val.get("meta").cloned().unwrap_or_else(|| json!({}));
            let category = Self::extract_category(&meta);
            let subtag = Self::extract_subtag(&meta);
            let user_len = user.chars().count();
            let assistant_len = assistant.chars().count();
            total_chars += user_len + assistant_len;
            *cat_counts.entry(category.clone()).or_insert(0) += 1;
            if !subtag.is_empty() {
                *sub_counts.entry(subtag.clone()).or_insert(0) += 1;
            }

            let mut meta_blob = format!("{} {} ", category.to_lowercase(), subtag.to_lowercase());
            if let Some(obj) = meta.as_object() {
                for (k, v) in obj {
                    meta_blob.push_str(&k.to_lowercase());
                    meta_blob.push(' ');
                    if let Some(s) = v.as_str() {
                        meta_blob.push_str(&s.to_lowercase());
                    } else {
                        meta_blob.push_str(&v.to_string().to_lowercase());
                    }
                    meta_blob.push(' ');
                }
            }

            let u_low = user.to_lowercase();
            let a_low = assistant.to_lowercase();
            rows.push(IndexedRow {
                id: idx,
                system,
                user,
                assistant,
                meta,
                category,
                subtag,
                user_len,
                assistant_len,
                u_low,
                a_low,
                m_low: meta_blob,
            });
        }

        let avg_chars = if rows.is_empty() {
            0
        } else {
            total_chars / rows.len()
        };
        let mut categories: Vec<(String, usize)> = cat_counts.into_iter().collect();
        categories.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut subtags: Vec<(String, usize)> = sub_counts.into_iter().collect();
        subtags.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let index = Arc::new(DatasetIndex {
            mtime_ms,
            size,
            rows,
            avg_chars,
            categories,
            subtags,
        });

        let mut w = self.cache.write();
        if w.len() >= 6 && !w.contains_key(&key) {
            if let Some(first_key) = w.keys().next().cloned() {
                w.remove(&first_key);
            }
        }
        w.insert(key, Arc::clone(&index));
        Ok(index)
    }

    pub fn list(&self) -> Vec<DatasetInfo> {
        let mut out = Vec::new();
        let entries = match fs::read_dir(&self.datasets_dir) {
            Ok(e) => e,
            Err(_) => return out,
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
                continue;
            }
            let md = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let count = File::open(&path)
                .map(|f| {
                    BufReader::with_capacity(64 * 1024, f)
                        .lines()
                        .filter_map(|l| l.ok())
                        .filter(|l| !l.trim().is_empty())
                        .count()
                })
                .unwrap_or(0);
            let modified = md
                .modified()
                .ok()
                .map(|st| {
                    let dt: DateTime<Local> = st.into();
                    dt.format("%Y-%m-%d %H:%M").to_string()
                })
                .unwrap_or_default();
            let name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_string();
            out.push(DatasetInfo {
                name,
                path: path.to_string_lossy().to_string(),
                count,
                size_kb: ((md.len() as f64 / 1024.0) * 10.0).round() / 10.0,
                modified,
            });
        }
        out.sort_by(|a, b| b.modified.cmp(&a.modified).then_with(|| a.name.cmp(&b.name)));
        out
    }

    fn write_rows(&self, path: &Path, rows: &[(String, String, String, Value)]) -> Result<usize, (StatusCode, String)> {
        let file = File::create(path)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("Schreibfehler: {}", e)))?;
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let mut written = 0usize;
        for (system, user, assistant, meta) in rows {
            let u = user.trim();
            let a = assistant.trim();
            if u.is_empty() || a.is_empty() {
                continue;
            }
            let mut msgs = Vec::with_capacity(3);
            if !system.trim().is_empty() {
                msgs.push(json!({"role": "system", "content": system.trim()}));
            }
            msgs.push(json!({"role": "user", "content": u}));
            msgs.push(json!({"role": "assistant", "content": a}));
            let mut obj = serde_json::Map::new();
            obj.insert("messages".to_string(), Value::Array(msgs));
            if meta.as_object().map(|m| !m.is_empty()).unwrap_or(false) {
                obj.insert("meta".to_string(), meta.clone());
            }
            let line = serde_json::to_string(&Value::Object(obj))
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            writer
                .write_all(line.as_bytes())
                .and_then(|_| writer.write_all(b"\n"))
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            written += 1;
        }
        writer
            .flush()
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        self.invalidate(path);
        Ok(written)
    }
}

#[derive(Deserialize)]
pub struct QueryParams {
    #[serde(default)]
    pub q: String,
    #[serde(default = "default_field")]
    pub field: String,
    #[serde(default)]
    pub category: String,
    #[serde(default)]
    pub subtag: String,
    #[serde(default = "default_sort")]
    pub sort: String,
    #[serde(default = "default_page")]
    pub page: usize,
    #[serde(default = "default_page_size")]
    pub page_size: usize,
}

fn default_field() -> String { "all".to_string() }
fn default_sort() -> String { "id_asc".to_string() }
fn default_page() -> usize { 1 }
fn default_page_size() -> usize { 25 }

#[derive(Deserialize)]
pub struct MergeRequest {
    pub source_names: Vec<String>,
    pub target_name: String,
    #[serde(default = "default_true")]
    pub deduplicate: bool,
    #[serde(default = "default_true")]
    pub shuffle: bool,
    #[serde(default = "default_true")]
    pub overwrite: bool,
    #[serde(default = "default_true")]
    pub keep_source_meta: bool,
}

fn default_true() -> bool { true }

#[derive(Deserialize)]
pub struct EntryRequest {
    pub user: String,
    pub assistant: String,
    #[serde(default)]
    pub system: String,
}

pub async fn api_list_datasets(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.datasets.list())
}

pub async fn api_query_dataset(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    Query(params): Query<QueryParams>,
) -> impl IntoResponse {
    let t0 = Instant::now();
    let idx = match state.datasets.load_or_get_index(&name) {
        Ok(i) => i,
        Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
    };

    let q_clean = params.q.trim();
    let cat_clean = params.category.trim();
    let sub_clean = params.subtag.trim();
    let field_clean = params.field.trim().to_lowercase();

    let exact_id: Option<usize> = if let Some(rest) = q_clean.strip_prefix('#') {
        rest.parse::<usize>().ok().and_then(|n| n.checked_sub(1))
    } else {
        None
    };

    let tokens: Vec<String> = if exact_id.is_none() && !q_clean.is_empty() {
        q_clean
            .to_lowercase()
            .split_whitespace()
            .map(|s| s.to_string())
            .collect()
    } else {
        Vec::new()
    };

    let mut filtered: Vec<&IndexedRow> = if let Some(eid) = exact_id {
        idx.rows.get(eid).into_iter().collect()
    } else {
        idx.rows
            .iter()
            .filter(|r| {
                if !cat_clean.is_empty() && r.category != cat_clean {
                    return false;
                }
                if !sub_clean.is_empty() && r.subtag != sub_clean {
                    return false;
                }
                if !tokens.is_empty() {
                    match field_clean.as_str() {
                        "user" => {
                            if !tokens.iter().all(|t| r.u_low.contains(t.as_str())) {
                                return false;
                            }
                        }
                        "assistant" => {
                            if !tokens.iter().all(|t| r.a_low.contains(t.as_str())) {
                                return false;
                            }
                        }
                        "meta" => {
                            if !tokens.iter().all(|t| r.m_low.contains(t.as_str())) {
                                return false;
                            }
                        }
                        _ => {
                            if !tokens.iter().all(|t| {
                                r.u_low.contains(t.as_str())
                                    || r.a_low.contains(t.as_str())
                                    || r.m_low.contains(t.as_str())
                            }) {
                                return false;
                            }
                        }
                    }
                }
                true
            })
            .collect()
    };

    match params.sort.as_str() {
        "id_desc" => filtered.sort_by(|a, b| b.id.cmp(&a.id)),
        "longest" => filtered.sort_by(|a, b| (b.user_len + b.assistant_len).cmp(&(a.user_len + a.assistant_len))),
        "shortest" => filtered.sort_by(|a, b| (a.user_len + a.assistant_len).cmp(&(b.user_len + b.assistant_len))),
        _ => {}
    }

    let page_size = params.page_size.clamp(10, 100);
    let total_filtered = filtered.len();
    let total_pages = (total_filtered + page_size - 1).div_ceil(page_size).max(1);
    let page = params.page.clamp(1, total_pages);
    let start = (page - 1) * page_size;
    let end = (start + page_size).min(total_filtered);

    let page_rows: Vec<Value> = filtered[start..end]
        .iter()
        .map(|r| {
            json!({
                "id": r.id,
                "system": r.system,
                "user": r.user,
                "assistant": r.assistant,
                "meta": r.meta,
                "category": r.category,
                "subtag": r.subtag,
                "user_len": r.user_len,
                "assistant_len": r.assistant_len,
            })
        })
        .collect();

    let cats: Vec<Value> = idx
        .categories
        .iter()
        .map(|(n, c)| json!({"name": n, "count": c}))
        .collect();
    let subs: Vec<Value> = idx
        .subtags
        .iter()
        .map(|(n, c)| json!({"name": n, "count": c}))
        .collect();

    let query_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;

    Json(json!({
        "name": name,
        "total": idx.rows.len(),
        "filtered": total_filtered,
        "avg_chars": idx.avg_chars,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "facets": {
            "categories": cats,
            "subtags": subs,
        },
        "rows": page_rows,
        "query_ms": query_ms,
        "engine": "rust-control-plane",
    }))
    .into_response()
}

pub async fn api_merge_datasets(
    State(state): State<Arc<AppState>>,
    Json(req): Json<MergeRequest>,
) -> impl IntoResponse {
    let sources: Vec<String> = req
        .source_names
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if sources.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"detail": "Bitte mindestens eine Quell-Datei auswählen."}))).into_response();
    }
    let target_name = DatasetEngine::safe_filename(&req.target_name);
    let target_path = state.datasets.dataset_path(&target_name);
    if target_path.exists() && !req.overwrite {
        return (StatusCode::BAD_REQUEST, Json(json!({"detail": format!("Ziel-Datei '{}' existiert bereits.", target_name)}))).into_response();
    }

    let mut combined: Vec<(String, String, String, Value)> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();
    let mut source_stats = Vec::new();
    let mut total_input = 0usize;
    let mut duplicates_removed = 0usize;

    for src in &sources {
        let idx = match state.datasets.load_or_get_index(src) {
            Ok(i) => i,
            Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
        };
        let mut kept = 0usize;
        for r in &idx.rows {
            let u = r.user.trim();
            let a = r.assistant.trim();
            if u.is_empty() || a.is_empty() {
                continue;
            }
            total_input += 1;
            if req.deduplicate {
                let norm_u = u.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
                let norm_a = a.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
                if !seen.insert((norm_u, norm_a)) {
                    duplicates_removed += 1;
                    continue;
                }
            }
            let mut meta = r.meta.clone();
            if req.keep_source_meta {
                if let Some(obj) = meta.as_object_mut() {
                    obj.entry("merged_from".to_string())
                        .or_insert_with(|| Value::String(DatasetEngine::safe_filename(src)));
                } else {
                    meta = json!({"merged_from": DatasetEngine::safe_filename(src)});
                }
            }
            combined.push((r.system.clone(), u.to_string(), a.to_string(), meta));
            kept += 1;
        }
        source_stats.push(json!({"name": DatasetEngine::safe_filename(src), "total": idx.rows.len(), "kept": kept}));
    }

    if combined.is_empty() {
        return (StatusCode::BAD_REQUEST, Json(json!({"detail": "Keine gültigen Trainingspaare gefunden."}))).into_response();
    }

    if req.shuffle && combined.len() > 1 {
        let mut rng = StdRng::seed_from_u64(42);
        combined.shuffle(&mut rng);
    }

    match state.datasets.write_rows(&target_path, &combined) {
        Ok(written) => Json(json!({
            "name": target_name,
            "path": target_path.to_string_lossy(),
            "written": written,
            "total_input": total_input,
            "duplicates_removed": duplicates_removed,
            "shuffled": req.shuffle,
            "sources": source_stats,
            "engine": "rust-control-plane",
        }))
        .into_response(),
        Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
    }
}

pub async fn api_add_entry(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<EntryRequest>,
) -> impl IntoResponse {
    let path = state.datasets.dataset_path(&name);
    let mut rows: Vec<(String, String, String, Value)> = if path.exists() {
        match state.datasets.load_or_get_index(&name) {
            Ok(idx) => idx
                .rows
                .iter()
                .map(|r| (r.system.clone(), r.user.clone(), r.assistant.clone(), r.meta.clone()))
                .collect(),
            Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
        }
    } else {
        Vec::new()
    };
    rows.push((req.system, req.user, req.assistant, json!({})));
    match state.datasets.write_rows(&path, &rows) {
        Ok(count) => Json(json!({"ok": true, "name": name, "count": count})).into_response(),
        Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
    }
}

pub async fn api_update_entry(
    State(state): State<Arc<AppState>>,
    AxumPath((name, entry_id)): AxumPath<(String, usize)>,
    Json(req): Json<EntryRequest>,
) -> impl IntoResponse {
    let idx = match state.datasets.load_or_get_index(&name) {
        Ok(i) => i,
        Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
    };
    if entry_id >= idx.rows.len() {
        return (StatusCode::NOT_FOUND, Json(json!({"detail": "Eintrag nicht gefunden."}))).into_response();
    }
    let mut rows: Vec<(String, String, String, Value)> = idx
        .rows
        .iter()
        .map(|r| (r.system.clone(), r.user.clone(), r.assistant.clone(), r.meta.clone()))
        .collect();
    rows[entry_id].0 = req.system;
    rows[entry_id].1 = req.user;
    rows[entry_id].2 = req.assistant;
    let path = state.datasets.dataset_path(&name);
    match state.datasets.write_rows(&path, &rows) {
        Ok(count) => Json(json!({"ok": true, "name": name, "count": count})).into_response(),
        Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
    }
}

pub async fn api_delete_entry(
    State(state): State<Arc<AppState>>,
    AxumPath((name, entry_id)): AxumPath<(String, usize)>,
) -> impl IntoResponse {
    let idx = match state.datasets.load_or_get_index(&name) {
        Ok(i) => i,
        Err((code, msg)) => return (code, Json(json!({"detail": msg}))).into_response(),
    };
    if entry_id >= idx.rows.len() {
        return (StatusCode::NOT_FOUND, Json(json!({"detail": "Eintrag nicht gefunden."}))).into_response();
    }
    let mut rows: Vec<(String, String, String, Value)> = idx
        .rows
        .iter()
        .map(|r| (r.system.clone(), r.user.clone(), r.assistant.clone(), r.meta.clone()))
        .collect();
    rows.remove(entry_id);
    let path = state.datasets.dataset_path(&name);
    match state.datasets.write_rows(&path, &rows) {
        Ok(count) => Json(json!({"ok": true, "name": name, "count": count})).into_response(),
        Err((code, msg)) => (code, Json(json!({"detail": msg}))).into_response(),
    }
}

pub async fn api_delete_dataset(
    State(state): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
) -> impl IntoResponse {
    let path = state.datasets.dataset_path(&name);
    state.datasets.invalidate(&path);
    if path.exists() {
        let _ = fs::remove_file(&path);
    }
    Json(json!({"ok": true}))
}
