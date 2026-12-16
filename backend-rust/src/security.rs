use axum::{
    extract::{ConnectInfo, Request, State},
    http::{Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Redirect, Response},
    Json,
};
use chrono::Local;
use serde_json::json;
use std::fs::OpenOptions;
use std::io::Write;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use crate::AppState;

fn is_loopback(ip: IpAddr) -> bool {
    ip.is_loopback()
}

fn is_lan_readonly_allowed(method: &Method, path: &str) -> bool {
    if method == Method::GET {
        return path == "/status"
            || path == "/api/monitor/status"
            || path == "/api/control-plane/health"
            || path == "/icon_256.png"
            || path == "/icon.png"
            || path == "/icon.ico";
    }
    if method == Method::POST && path == "/api/monitor/sleep-control" {
        return true;
    }
    false
}

pub fn append_audit_log(state: &AppState, ip: &str, method: &str, path: &str, status: u16) {
    let audit_path = state.config.training_root.join("audit_log.jsonl");
    if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(audit_path) {
        let entry = json!({
            "ts": Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
            "ip": ip,
            "method": method,
            "path": path,
            "status": status,
            "engine": "rust-control-plane"
        });
        let _ = writeln!(f, "{}", entry);
    }
}

pub async fn security_and_audit_middleware(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    req: Request,
    next: Next,
) -> Response {
    let ip = addr.ip();
    let method = req.method().clone();
    let path = req.uri().path().to_string();

    // Optional Enterprise API-Key enforcement on /api/* (when KI_ENTERPRISE_API_KEY is configured)
    if !state.config.enterprise_api_key.is_empty()
        && path.starts_with("/api/")
        && !is_lan_readonly_allowed(&method, &path)
    {
        let provided = req
            .headers()
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .or_else(|| {
                req.headers()
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.strip_prefix("Bearer "))
            })
            .unwrap_or("");
        if provided != state.config.enterprise_api_key {
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({"detail": "Enterprise API-Key fehlt oder ist ungültig."})),
            )
                .into_response();
        }
    }

    // LAN Read-Only Guard: redirect LAN root requests directly to /status
    if !is_loopback(ip) && !is_lan_readonly_allowed(&method, &path) {
        if method == Method::GET && (path == "/" || path.is_empty()) {
            return Redirect::temporary("/status").into_response();
        }
        let provided_token = req
            .headers()
            .get("x-worker-token")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("");
        let token_ok =
            !state.config.worker_token.is_empty() && provided_token == state.config.worker_token;
        if !token_ok {
            return (
                StatusCode::FORBIDDEN,
                Json(json!({
                    "detail": "LAN-Zugriff ist auf die Nur-Lese-Statusseite (/status) beschränkt."
                })),
            )
                .into_response();
        }
    }

    let resp = next.run(req).await;

    // Audit-Log for all mutating API calls
    if path.starts_with("/api/")
        && matches!(method, Method::POST | Method::PUT | Method::DELETE)
    {
        append_audit_log(
            &state,
            &ip.to_string(),
            method.as_str(),
            &path,
            resp.status().as_u16(),
        );
    }

    resp
}
