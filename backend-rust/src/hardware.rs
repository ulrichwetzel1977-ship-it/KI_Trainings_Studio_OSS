use parking_lot::Mutex;
use serde::Serialize;
use std::process::Command;
use sysinfo::{Disks, System};

#[derive(Serialize, Clone)]
pub struct CpuMetrics {
    pub percent: f32,
    pub cores: usize,
    pub ram_used_gb: f64,
    pub ram_total_gb: f64,
    pub ram_percent: f64,
}

#[derive(Serialize, Clone)]
pub struct DiskMetrics {
    pub drive: String,
    pub used_gb: f64,
    pub free_gb: f64,
    pub total_gb: f64,
    pub percent: f64,
}

#[derive(Serialize, Clone)]
pub struct PowerMetrics {
    pub gpu_w: f64,
    pub gpu_limit_w: f64,
    pub cpu_est_w: f64,
    pub base_sys_w: f64,
    pub system_w: f64,
    pub price_eur_kwh: f64,
}

#[derive(Serialize, Clone)]
pub struct GpuStatus {
    pub available: bool,
    pub backend: String,
    pub vendor: String,
    pub name: String,
    pub vram_used_mb: u64,
    pub vram_total_mb: u64,
    pub vram_percent: f64,
    pub gpu_util_percent: u64,
    pub temperature_c: u64,
    pub cpu: CpuMetrics,
    pub disks: Vec<DiskMetrics>,
    pub power: PowerMetrics,
    pub engine: String,
}

pub struct HardwareMonitor {
    sys: Mutex<System>,
}

impl HardwareMonitor {
    pub fn new() -> Self {
        let mut sys = System::new_all();
        sys.refresh_cpu_usage();
        sys.refresh_memory();
        Self {
            sys: Mutex::new(sys),
        }
    }

    pub fn snapshot(&self) -> GpuStatus {
        let (cpu_pct, cores, ram_used_gb, ram_total_gb, ram_pct) = {
            let mut sys = self.sys.lock();
            sys.refresh_cpu_usage();
            sys.refresh_memory();
            let pct = (sys.global_cpu_usage() * 10.0).round() / 10.0;
            let cores = sys.cpus().len();
            let total_b = sys.total_memory() as f64;
            let used_b = sys.used_memory() as f64;
            let gb = 1024.0 * 1024.0 * 1024.0;
            let ram_total = ((total_b / gb) * 10.0).round() / 10.0;
            let ram_used = ((used_b / gb) * 10.0).round() / 10.0;
            let ram_p = if total_b > 0.0 {
                ((used_b / total_b) * 1000.0).round() / 10.0
            } else {
                0.0
            };
            (pct, cores, ram_used, ram_total, ram_p)
        };

        let mut disks_out = Vec::new();
        let disks = Disks::new_with_refreshed_list();
        let mut seen = std::collections::HashSet::new();
        for d in disks.list() {
            let mount = d.mount_point().to_string_lossy().to_string();
            let label = mount.trim_end_matches(&['\\', '/'][..]).to_string();
            let key = if label.is_empty() { mount.clone() } else { label };
            if !seen.insert(key.clone()) {
                continue;
            }
            let total = d.total_space() as f64;
            if total <= 0.0 {
                continue;
            }
            let free = d.available_space() as f64;
            let used = (total - free).max(0.0);
            let gb = 1024.0 * 1024.0 * 1024.0;
            disks_out.push(DiskMetrics {
                drive: key,
                used_gb: ((used / gb) * 10.0).round() / 10.0,
                free_gb: ((free / gb) * 10.0).round() / 10.0,
                total_gb: ((total / gb) * 10.0).round() / 10.0,
                percent: ((used / total) * 1000.0).round() / 10.0,
            });
        }

        // Fast nvidia-smi probe
        let mut available = false;
        let mut backend = "cpu".to_string();
        let mut vendor = "CPU".to_string();
        let mut name = "Keine lokale GPU".to_string();
        let mut vram_used_mb = 0u64;
        let mut vram_total_mb = 0u64;
        let mut gpu_util_percent = 0u64;
        let mut temperature_c = 0u64;
        let mut gpu_w = 0.0f64;
        let mut gpu_limit_w = 0.0f64;

        let mut cmd = Command::new("nvidia-smi");
        cmd.args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
            "--format=csv,noheader,nounits",
        ]);
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }

        if let Ok(out) = cmd.output() {
            if out.status.success() {
                let text = String::from_utf8_lossy(&out.stdout);
                if let Some(line) = text.lines().next() {
                    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if parts.len() >= 7 {
                        available = true;
                        backend = "cuda".to_string();
                        vendor = "NVIDIA CUDA".to_string();
                        name = parts[0].to_string();
                        vram_used_mb = parts[1].parse::<f64>().unwrap_or(0.0) as u64;
                        vram_total_mb = parts[2].parse::<f64>().unwrap_or(0.0) as u64;
                        gpu_util_percent = parts[3].parse::<f64>().unwrap_or(0.0) as u64;
                        temperature_c = parts[4].parse::<f64>().unwrap_or(0.0) as u64;
                        gpu_w = parts[5].parse::<f64>().unwrap_or(0.0);
                        gpu_limit_w = parts[6].parse::<f64>().unwrap_or(0.0);
                    }
                }
            }
        }

        let vram_percent = if vram_total_mb > 0 {
            (((vram_used_mb as f64) / (vram_total_mb as f64)) * 1000.0).round() / 10.0
        } else {
            0.0
        };

        let cpu_est_w = ((22.0 + (cpu_pct.clamp(0.0, 100.0) as f64 / 100.0) * 73.0) * 10.0).round() / 10.0;
        let base_sys_w = 35.0;
        let system_w = (((gpu_w.max(0.0) + cpu_est_w + base_sys_w) * 1.10) * 10.0).round() / 10.0;

        GpuStatus {
            available,
            backend,
            vendor,
            name,
            vram_used_mb,
            vram_total_mb,
            vram_percent,
            gpu_util_percent,
            temperature_c,
            cpu: CpuMetrics {
                percent: cpu_pct,
                cores,
                ram_used_gb,
                ram_total_gb,
                ram_percent: ram_pct,
            },
            disks: disks_out,
            power: PowerMetrics {
                gpu_w: (gpu_w * 10.0).round() / 10.0,
                gpu_limit_w: (gpu_limit_w * 10.0).round() / 10.0,
                cpu_est_w,
                base_sys_w,
                system_w,
                price_eur_kwh: 0.32,
            },
            engine: "rust-control-plane".to_string(),
        }
    }
}
