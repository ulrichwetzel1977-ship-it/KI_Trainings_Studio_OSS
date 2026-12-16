use std::env;
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct AppConfig {
    pub bind_addr: String,
    pub port: u16,
    pub ml_worker_url: String,
    pub training_root: PathBuf,
    pub datasets_dir: PathBuf,
    pub frontend_ts_dist: PathBuf,
    pub locales_dir: PathBuf,
    pub worker_token: String,
    pub enterprise_api_key: String,
}

impl AppConfig {
    pub fn from_env() -> Self {
        let project_root = env::var("KI_PROJECT_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                if cwd.ends_with("backend-rust") {
                    cwd.parent().unwrap_or(&cwd).to_path_buf()
                } else {
                    cwd
                }
            });

        let training_root = env::var("KI_TRAINING_ROOT")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                if let Ok(local_app) = env::var("LOCALAPPDATA") {
                    PathBuf::from(local_app).join("KI_Trainings_Studio").join("training")
                } else if let Ok(home) = env::var("HOME") {
                    PathBuf::from(home).join("KI_Trainings_Studio").join("training")
                } else {
                    project_root.join("training")
                }
            });

        let datasets_dir = training_root.join("trainingsdaten");
        let _ = std::fs::create_dir_all(&datasets_dir);

        let port = env::var("KI_RUST_PORT")
            .ok()
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(8000);

        let bind_addr = env::var("KI_RUST_BIND").unwrap_or_else(|_| format!("0.0.0.0:{}", port));

        let ml_worker_url = env::var("KI_ML_WORKER_URL")
            .unwrap_or_else(|_| "http://127.0.0.1:8001".to_string())
            .trim_end_matches('/')
            .to_string();

        let worker_token = env::var("KI_WORKER_TOKEN").unwrap_or_default();
        let enterprise_api_key = env::var("KI_ENTERPRISE_API_KEY").unwrap_or_default();

        Self {
            bind_addr,
            port,
            ml_worker_url,
            frontend_ts_dist: project_root.join("frontend-ts").join("dist"),
            locales_dir: project_root.join("locales"),
            training_root,
            datasets_dir,
            worker_token,
            enterprise_api_key,
        }
    }
}
