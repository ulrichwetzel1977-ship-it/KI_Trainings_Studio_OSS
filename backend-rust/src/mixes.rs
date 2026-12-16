use axum::{
    extract::{Path as AxumPath, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::AppState;

#[derive(Serialize, Deserialize, Clone)]
pub struct TaskTypeItem {
    pub id: String,
    pub label: String,
    pub category: String,
    pub prompt: String,
    #[serde(default)]
    pub builtin: bool,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct TaskMixItem {
    pub id: String,
    pub name: String,
    pub description: String,
    pub task_types: Vec<String>,
    #[serde(default)]
    pub default_system_prompt: String,
    #[serde(default)]
    pub custom_instructions: String,
    #[serde(default)]
    pub builtin: bool,
}

#[derive(Serialize, Deserialize, Default)]
struct CustomMixStore {
    #[serde(default)]
    mixes: Vec<TaskMixItem>,
    #[serde(default)]
    task_types: Vec<TaskTypeItem>,
}

fn builtin_task_types() -> Vec<TaskTypeItem> {
    let raw = vec![
        ("fachantwort", "Fachantwort & Erklärung", "fach", "Fundierte, strukturierte Fachantworten mit klaren Definitionen, Zusammenhängen, Beispielen und Praxisbezug"),
        ("fach_recherche", "Tiefenrecherche & Fakten", "fach", "Tiefenrecherche und Faktenanalyse mit Hintergrundwissen, aktuellem Stand, Vor-/Nachteilen und Quellenbezug"),
        ("vergleich_bewertung", "Vergleich & Bewertung", "fach", "Systematischer Vergleich von Optionen/Methoden mit Entscheidungsmatrix, Kriterien und klarer Empfehlung"),
        ("fallstudie_praxis", "Fallstudien & Praxis", "fach", "Konkrete Praxisfälle und Szenarien mit realistischer Problemstellung und schrittweiser Expertenlösung"),
        ("prozess_anleitung", "Prozesse & Checklisten", "fach", "Klare Prozessabläufe, Schritt-für-Schritt-Leitfäden, Verantwortlichkeiten und sofort nutzbare Checklisten"),
        ("recht_compliance", "Richtlinien & Compliance", "fach", "Regelwerke, Normen, gesetzliche/interne Anforderungen, Risiken und konkrete Prüf- & Umsetzungspunkte"),
        ("kommunikation_beratung", "Beratung & Kommunikation", "fach", "Verständliche Beratung, Management-Summary, Einwandbehandlung und adressatengerechte Kommunikation"),
        ("doc_qa", "Dokumenten-Q&A", "docs", "Präzise Beantwortung konkreter Fragen direkt auf Basis der eigenen Dokumente inkl. Quellen-/Dokumentenangabe"),
        ("doc_summary", "Zusammenfassung", "docs", "Kompakte Zusammenfassungen, Executive Summaries, Kernaussagen und offene Punkte aus Dokumenten"),
        ("doc_extraction", "Fakten- & Risiko-Extraktion", "docs", "Strukturierte Extraktion von Kennzahlen, Fristen, Pflichten, Anforderungen und Risiken aus Dokumenten"),
        ("doc_cross_check", "Abgleich & Prüfung", "docs", "Abgleich mehrerer Dokumente, Aufdecken von Lücken, Widersprüchen und Handlungsbedarf"),
        ("code_generation", "Code-Generierung", "software", "Code-Generierung & produktionsreife Praxisbeispiele"),
        ("code_review_refactoring", "Review & Refactoring", "software", "Code-Review & Refactoring (Anti-Pattern → Best Practice)"),
        ("debugging_performance", "Debugging & Performance", "software", "Fehleranalyse, Debugging & Performance-Optimierung"),
        ("architecture", "Architektur & Design", "software", "Architektur- & Design-Entscheidungen"),
        ("customizing", "Customizing / Konfig", "software", "Customizing, Konfiguration & Prozess-Einstellungen"),
        ("best_practice", "Best Practices", "software", "Konzepte, Standards & Best Practices"),
    ];
    raw.into_iter()
        .map(|(id, label, cat, prompt)| TaskTypeItem {
            id: id.into(),
            label: label.into(),
            category: cat.into(),
            prompt: prompt.into(),
            builtin: true,
        })
        .collect()
}

fn builtin_mixes() -> Vec<TaskMixItem> {
    vec![
        TaskMixItem {
            id: "fachthemen_experte".into(),
            name: "📚 Fachthemen & Experten-Recherche".into(),
            description: "Fundierte Fachantworten, Tiefenrecherche, Vergleiche, Fallstudien & Checklisten (ohne Code-Fokus).".into(),
            task_types: vec!["fachantwort".into(), "fach_recherche".into(), "vergleich_bewertung".into(), "fallstudie_praxis".into(), "prozess_anleitung".into()],
            default_system_prompt: "Du bist ein erfahrener Fachexperte. Antworte präzise, strukturiert, faktenbasiert und praxisnah mit klaren Überschriften und konkreten Handlungsempfehlungen.".into(),
            custom_instructions: String::new(),
            builtin: true,
        },
        TaskMixItem {
            id: "dokumente_wissen".into(),
            name: "📄 Eigene Dokumente & Wissensbasis".into(),
            description: "Durchsucht deine eigenen Dateien für präzise Dokumenten-Q&A, Zusammenfassungen, Extraktion & Abgleich.".into(),
            task_types: vec!["doc_qa".into(), "doc_summary".into(), "doc_extraction".into(), "doc_cross_check".into(), "fachantwort".into()],
            default_system_prompt: "Du bist ein präziser Dokumenten- und Wissensanalyst. Stütze deine Antworten strikt auf die vorliegenden Dokumente, nenne Quellen/Dokumentnamen und erfinde keine nicht belegten Fakten.".into(),
            custom_instructions: "Beziehe dich konkret auf die Inhalte der bereitgestellten Dokumente und kennzeichne Annahmen klar.".into(),
            builtin: true,
        },
        TaskMixItem {
            id: "business_beratung".into(),
            name: "💼 Business, Prozesse & Compliance".into(),
            description: "Ideal für Fachabteilungen, Richtlinien, Risikoanalyse, Entscheidungsmatrizen & Beratung.".into(),
            task_types: vec!["fachantwort".into(), "prozess_anleitung".into(), "recht_compliance".into(), "vergleich_bewertung".into(), "kommunikation_beratung".into()],
            default_system_prompt: "Du bist ein Senior Fach- und Prozessberater. Liefere klare, prüfsichere Antworten mit strukturierten Abläufen, Risiken und konkreten Empfehlungen.".into(),
            custom_instructions: String::new(),
            builtin: true,
        },
        TaskMixItem {
            id: "software_sap".into(),
            name: "💻 Software, Code & SAP".into(),
            description: "Klassischer Entwickler-Mix: Code-Generierung, Review, Debugging, Architektur & Best Practices.".into(),
            task_types: vec!["code_generation".into(), "code_review_refactoring".into(), "debugging_performance".into(), "architecture".into(), "best_practice".into()],
            default_system_prompt: "Du bist ein erfahrener Software- und SAP-Experte und schreibst präzise, produktionsreife Lösungen nach aktuellen Standards.".into(),
            custom_instructions: String::new(),
            builtin: true,
        },
        TaskMixItem {
            id: "allrounder".into(),
            name: "🌟 Allrounder (Fach + Dokumente + Praxis)".into(),
            description: "Ausgewogener Mix aus Fachantworten, Recherche, eigenen Dokumenten, Fallstudien & Best Practices.".into(),
            task_types: vec!["fachantwort".into(), "fach_recherche".into(), "doc_qa".into(), "doc_summary".into(), "fallstudie_praxis".into(), "best_practice".into()],
            default_system_prompt: "Du bist ein vielseitiger Fachexperte und Berater. Kombiniere fundiertes Fachwissen, Quellenanalyse und praxisnahe Beispiele zu klaren, hilfreichen Antworten.".into(),
            custom_instructions: String::new(),
            builtin: true,
        },
    ]
}

fn store_path(state: &AppState) -> PathBuf {
    state.config.training_root.join("topic_task_mixes.json")
}

fn load_store(state: &AppState) -> CustomMixStore {
    fs::read_to_string(store_path(state))
        .ok()
        .and_then(|s| serde_json::from_str::<CustomMixStore>(&s).ok())
        .unwrap_or_default()
}

fn save_store(state: &AppState, store: &CustomMixStore) -> Result<(), String> {
    let p = store_path(state);
    if let Some(parent) = p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let text = serde_json::to_string_pretty(store).map_err(|e| e.to_string())?;
    fs::write(p, text).map_err(|e| e.to_string())
}

fn slugify(name: &str, prefix: &str) -> String {
    let s: String = name
        .to_lowercase()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let trimmed = s.trim_matches('_');
    let short: String = trimmed.chars().take(36).collect();
    if short.is_empty() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        format!("{}_{}", prefix, ts)
    } else {
        format!("{}_{}", prefix, short)
    }
}

fn combined_payload(state: &AppState) -> Value {
    let store = load_store(state);
    let mut all_types = builtin_task_types();
    for mut t in store.task_types {
        t.builtin = false;
        all_types.push(t);
    }
    let mut all_mixes = builtin_mixes();
    for mut m in store.mixes {
        m.builtin = false;
        all_mixes.push(m);
    }
    json!({
        "task_types": all_types,
        "mixes": all_mixes,
        "engine": "rust-control-plane",
    })
}

#[derive(Deserialize)]
pub struct CustomMixRequest {
    pub name: String,
    pub task_types: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub default_system_prompt: String,
    #[serde(default)]
    pub custom_instructions: String,
    #[serde(default)]
    pub mix_id: String,
}

#[derive(Deserialize)]
pub struct CustomTaskTypeRequest {
    pub label: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default = "default_custom_cat")]
    pub category: String,
    #[serde(default)]
    pub type_id: String,
}

fn default_custom_cat() -> String {
    "custom".to_string()
}

pub async fn api_get_mixes(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(combined_payload(&state))
}

pub async fn api_save_mix(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CustomMixRequest>,
) -> impl IntoResponse {
    let clean_name = req.name.trim().to_string();
    if clean_name.is_empty() || req.task_types.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Bitte Namen und mindestens einen Aufgabentyp angeben."})),
        )
            .into_response();
    }
    let mut store = load_store(&state);
    let id = if !req.mix_id.trim().is_empty() {
        req.mix_id.trim().to_string()
    } else {
        slugify(&clean_name, "mix")
    };
    let entry = TaskMixItem {
        id: id.clone(),
        name: clean_name,
        description: if req.description.trim().is_empty() {
            format!("Eigener Mix mit {} Aufgabentypen", req.task_types.len())
        } else {
            req.description.trim().to_string()
        },
        task_types: req.task_types,
        default_system_prompt: req.default_system_prompt.trim().to_string(),
        custom_instructions: req.custom_instructions.trim().to_string(),
        builtin: false,
    };
    store.mixes.retain(|m| m.id != id);
    store.mixes.push(entry.clone());
    if let Err(e) = save_store(&state, &store) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e}))).into_response();
    }
    let mut payload = combined_payload(&state);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("ok".into(), Value::Bool(true));
        obj.insert("mix".into(), serde_json::to_value(entry).unwrap_or(Value::Null));
    }
    Json(payload).into_response()
}

pub async fn api_delete_mix(
    State(state): State<Arc<AppState>>,
    AxumPath(mix_id): AxumPath<String>,
) -> impl IntoResponse {
    let mut store = load_store(&state);
    let before = store.mixes.len();
    store.mixes.retain(|m| m.id != mix_id);
    if store.mixes.len() == before {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Eigener Aufgabenmix nicht gefunden oder eingebaut."})),
        )
            .into_response();
    }
    let _ = save_store(&state, &store);
    let mut payload = combined_payload(&state);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("ok".into(), Value::Bool(true));
    }
    Json(payload).into_response()
}

pub async fn api_save_task_type(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CustomTaskTypeRequest>,
) -> impl IntoResponse {
    let clean_label = req.label.trim().to_string();
    if clean_label.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"detail": "Bitte einen Namen für den Aufgabentyp angeben."})),
        )
            .into_response();
    }
    let mut store = load_store(&state);
    let id = if !req.type_id.trim().is_empty() {
        req.type_id.trim().to_string()
    } else {
        slugify(&clean_label, "task")
    };
    let entry = TaskTypeItem {
        id: id.clone(),
        label: clean_label.clone(),
        category: if matches!(req.category.as_str(), "fach" | "docs" | "software" | "custom") {
            req.category
        } else {
            "custom".into()
        },
        prompt: if req.prompt.trim().is_empty() {
            clean_label
        } else {
            req.prompt.trim().to_string()
        },
        builtin: false,
    };
    store.task_types.retain(|t| t.id != id);
    store.task_types.push(entry.clone());
    if let Err(e) = save_store(&state, &store) {
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({"detail": e}))).into_response();
    }
    let mut payload = combined_payload(&state);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("ok".into(), Value::Bool(true));
        obj.insert("task_type".into(), serde_json::to_value(entry).unwrap_or(Value::Null));
    }
    Json(payload).into_response()
}

pub async fn api_delete_task_type(
    State(state): State<Arc<AppState>>,
    AxumPath(type_id): AxumPath<String>,
) -> impl IntoResponse {
    let mut store = load_store(&state);
    let before = store.task_types.len();
    store.task_types.retain(|t| t.id != type_id);
    if store.task_types.len() == before {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"detail": "Eigener Aufgabentyp nicht gefunden oder eingebaut."})),
        )
            .into_response();
    }
    let _ = save_store(&state, &store);
    let mut payload = combined_payload(&state);
    if let Some(obj) = payload.as_object_mut() {
        obj.insert("ok".into(), Value::Bool(true));
    }
    Json(payload).into_response()
}
