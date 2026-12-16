mod config;
mod datasets;
mod hardware;
mod locales;
mod mixes;
mod obsidian;
mod proxy;
mod security;
mod system_ops;

use axum::{
    extract::{Query, State},
    http::StatusCode,
    middleware,
    response::{Html, IntoResponse, Redirect},
    routing::{delete, get, post, put},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tracing_subscriber::EnvFilter;

use crate::config::AppConfig;
use crate::datasets::DatasetEngine;
use crate::hardware::HardwareMonitor;

pub struct AppState {
    pub config: AppConfig,
    pub datasets: DatasetEngine,
    pub hardware: HardwareMonitor,
    pub http: reqwest::Client,
    pub started_at: Instant,
}

#[derive(Deserialize, Default)]
struct HealthQuery {
    fast: Option<u8>,
}

async fn api_health(
    State(state): State<Arc<AppState>>,
    Query(q): Query<HealthQuery>,
) -> impl IntoResponse {
    let worker_ok = if q.fast.unwrap_or(0) == 1 {
        false
    } else {
        state
            .http
            .get(format!("{}/", state.config.ml_worker_url))
            .timeout(Duration::from_millis(500))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
    };

    Json(json!({
        "status": "ok",
        "engine": "rust-axum-control-plane",
        "version": env!("CARGO_PKG_VERSION"),
        "uptime_sec": state.started_at.elapsed().as_secs(),
        "datasets_cached": state.datasets.cached_count(),
        "ml_worker_url": state.config.ml_worker_url,
        "ml_worker_online": worker_ok,
        "enterprise_auth_enabled": !state.config.enterprise_api_key.is_empty(),
    }))
}

async fn api_gpu_native(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.hardware.snapshot())
}

async fn serve_ts_spa(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let index_path = state.config.frontend_ts_dist.join("index.html");
    match tokio::fs::read_to_string(&index_path).await {
        Ok(html) => Html(html).into_response(),
        Err(_) => (
            StatusCode::NOT_FOUND,
            "TypeScript UI Build nicht gefunden (frontend-ts/dist/index.html).",
        )
            .into_response(),
    }
}

async fn serve_status(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let status_path = state.config.frontend_ts_dist.join("status.html");
    match tokio::fs::read_to_string(&status_path).await {
        Ok(html) => Html(html).into_response(),
        Err(_) => (StatusCode::NOT_FOUND, "Statusseite nicht gefunden.").into_response(),
    }
}

async fn redirect_to_root() -> impl IntoResponse {
    Redirect::permanent("/")
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cfg = AppConfig::from_env();
    let http = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(600))
        .build()
        .expect("HTTP client build failed");

    let state = Arc::new(AppState {
        datasets: DatasetEngine::new(cfg.datasets_dir.clone()),
        hardware: HardwareMonitor::new(),
        config: cfg.clone(),
        http,
        started_at: Instant::now(),
    });

    let ts_dist_dir = cfg.frontend_ts_dist.clone();
    let ts_assets_dir = ts_dist_dir.join("assets");

    let app = Router::new()
        // Control-Plane Health & Native Rust Hardware Telemetry
        .route("/api/control-plane/health", get(api_health))
        .route("/api/gpu", get(api_gpu_native))
        // Native Rust Locales (DE / EN / custom locales/*.json)
        .route("/api/locales", get(locales::api_list_locales))
        .route("/api/locales/:code", get(locales::api_get_locale))
        // Native Rust System & Local Document Scanner / Preview (.md, .txt, .docx, ...)
        .route("/api/system/open-folder", post(system_ops::api_open_folder))
        .route("/api/topic-research/scan-docs", post(system_ops::api_scan_docs))
        .route("/api/topic-research/read-doc", post(system_ops::api_read_doc))
        // Native Rust Task Mixes & Custom Task Types
        .route("/api/topic-research/mixes", get(mixes::api_get_mixes))
        .route("/api/topic-research/mixes", post(mixes::api_save_mix))
        .route("/api/topic-research/mixes/:mix_id", delete(mixes::api_delete_mix))
        .route("/api/topic-research/task-types", post(mixes::api_save_task_type))
        .route("/api/topic-research/task-types/:type_id", delete(mixes::api_delete_task_type))
        // Native High-Speed Rust Obsidian OKF Vault Scanner
        .route("/api/obsidian/scan", post(obsidian::api_obsidian_scan))
        .route("/api/obsidian/last-scan", get(obsidian::api_obsidian_last_scan))
        // Native High-Speed Rust JSONL Dataset Engine
        .route("/api/datasets", get(datasets::api_list_datasets))
        .route("/api/datasets/merge", post(datasets::api_merge_datasets))
        .route("/api/datasets/:name/query", get(datasets::api_query_dataset))
        .route("/api/datasets/:name/entries", post(datasets::api_add_entry))
        .route("/api/datasets/:name/entries/:entry_id", put(datasets::api_update_entry))
        .route("/api/datasets/:name/entries/:entry_id", delete(datasets::api_delete_entry))
        .route("/api/datasets/:name", delete(datasets::api_delete_dataset))
        // All other /api/* routes seamlessly proxied to internal Python ML-Worker (PyTorch/QLoRA/Hub/Chat/Vision)
        .route("/api/*rest", axum::routing::any(proxy::proxy_to_ml_worker))
        // Primary TypeScript SPA & Static Assets
        .nest_service("/assets", ServeDir::new(ts_assets_dir))
        .route("/status", get(serve_status))
        .route("/v2", get(redirect_to_root))
        .route("/v2/*rest", get(redirect_to_root))
        .route("/", get(serve_ts_spa))
        .fallback_service(ServeDir::new(ts_dist_dir))
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            security::security_and_audit_middleware,
        ))
        .layer(CorsLayer::permissive())
        .with_state(state);

    let addr: SocketAddr = cfg
        .bind_addr
        .parse()
        .expect("Ungültige Bind-Adresse (KI_RUST_BIND)");

    println!("============================================================");
    println!("  ⚡ KI Trainings-Studio · Rust + TypeScript Platform");
    println!("============================================================");
    println!("  Studio UI (TS)    : http://127.0.0.1:{}", cfg.port);
    println!("  Mobile LAN Status : http://127.0.0.1:{}/status", cfg.port);
    println!("  Control-Plane API : http://127.0.0.1:{}/api/control-plane/health", cfg.port);
    println!("  Python ML-Worker  : {}", cfg.ml_worker_url);
    println!("  Datensätze (Rust) : {}", cfg.datasets_dir.display());
    println!("============================================================");

    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("Konnte TCP-Port nicht binden");
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await
    .expect("Server-Fehler");
}
