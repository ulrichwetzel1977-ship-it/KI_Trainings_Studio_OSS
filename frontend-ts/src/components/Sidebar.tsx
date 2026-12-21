import React from "react";
import {
  BookOpen,
  Cpu,
  Database,
  ExternalLink,
  Flame,
  Globe,
  HardDrive,
  Image as ImageIcon,
  Layers,
  MessageSquare,
  Settings,
  Zap,
} from "lucide-react";
import type { GpuStatus, TabId } from "../api/types";
import { useI18n } from "../i18n/I18nProvider";

interface SidebarProps {
  activeTab: TabId;
  onSelect: (tab: TabId) => void;
  gpu?: GpuStatus;
  trainingActive: boolean;
  counts: {
    datasets: number;
    models: number;
    adapters: number;
  };
  version: string;
}

const NAV_ITEMS: { id: TabId; icon: React.ReactNode }[] = [
  { id: "sources", icon: <BookOpen size={17} /> },
  { id: "datasets", icon: <Database size={17} /> },
  { id: "hub", icon: <Layers size={17} /> },
  { id: "training", icon: <Flame size={17} /> },
  { id: "chat", icon: <MessageSquare size={17} /> },
  { id: "vision", icon: <ImageIcon size={17} /> },
  { id: "settings", icon: <Settings size={17} /> },
];

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelect,
  gpu,
  trainingActive,
  counts,
  version,
}) => {
  const { lang, available, setLang, t, tr } = useI18n();
  const vramUsedGb = gpu?.vram_used_mb ? gpu.vram_used_mb / 1024 : 0;
  const vramTotalGb = gpu?.vram_total_mb ? gpu.vram_total_mb / 1024 : 0;
  const vramPct = Math.round(gpu?.vram_percent || 0);
  const cpuPct = Math.round(gpu?.cpu?.percent || 0);
  const ramPct = Math.round(gpu?.cpu?.ram_percent || 0);

  return (
    <aside className="sidebar">
      <div className="brand">
        <img
          src="/icon_256.png"
          alt={tr("KI Trainings-Studio", "AI Training Studio")}
          style={{
            width: 36,
            height: 36,
            borderRadius: 10,
            flexShrink: 0,
            objectFit: "cover",
            border: "1px solid rgba(99,102,241,0.35)",
          }}
        />
        <div>
          <div className="brand-title">{tr("KI Trainings-Studio", "AI Training Studio")}</div>
          <div className="brand-sub">Rust + TS · v{version || "2.0"}</div>
        </div>
      </div>

      <nav className="nav-list">
        {NAV_ITEMS.map((item) => {
          let badge: React.ReactNode = null;
          if (item.id === "datasets" && counts.datasets > 0) {
            badge = <span className="badge">{counts.datasets}</span>;
          } else if (item.id === "hub" && counts.models > 0) {
            badge = <span className="badge">{counts.models}</span>;
          } else if (item.id === "chat" && counts.adapters > 0) {
            badge = <span className="badge">{counts.adapters}</span>;
          } else if (item.id === "training" && trainingActive) {
            badge = <span className="badge green">LIVE</span>;
          }

          return (
            <React.Fragment key={item.id}>
              {item.id === "vision" || item.id === "settings" ? (
                <div className="nav-divider" />
              ) : null}
              <button
                type="button"
                className={`nav-item ${activeTab === item.id ? "active" : ""}`}
                onClick={() => onSelect(item.id)}
              >
                <span className="nav-item-left">
                  {item.icon}
                  <span>{t(`nav.${item.id}`)}</span>
                </span>
                {badge}
              </button>
            </React.Fragment>
          );
        })}
      </nav>

      {/* Complete Live Hardware Telemetry (GPU, VRAM, CPU, RAM, Disks, Power) */}
      <div className="gpu-widget">
        <div className="gpu-widget-row">
          <span style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 600 }}>
            <span className={`dot ${gpu?.available ? "" : "off"}`} />
            <Cpu size={13} />
            {gpu?.available
              ? (gpu.name || "GPU").replace("NVIDIA GeForce ", "").slice(0, 20)
              : tr("Controller-Modus", "Controller Mode")}
          </span>
          {gpu?.temperature_c ? (
            <span className="muted">{gpu.temperature_c}°C</span>
          ) : null}
        </div>

        {gpu?.available && vramTotalGb > 0 ? (
          <>
            <div className="gpu-widget-row muted" style={{ fontSize: 11.5 }}>
              <span>
                VRAM {vramUsedGb.toFixed(1)}/{vramTotalGb.toFixed(1)} GB
              </span>
              <span>
                GPU {gpu.gpu_util_percent ?? 0}% · {vramPct}%
              </span>
            </div>
            <div className="progress-track" style={{ height: 6 }}>
              <div className="progress-fill" style={{ width: `${Math.min(100, vramPct)}%` }} />
            </div>
          </>
        ) : null}

        {gpu?.cpu ? (
          <>
            <div className="gpu-widget-row muted" style={{ fontSize: 11.5, marginTop: 2 }}>
              <span>CPU ({gpu.cpu.cores} Threads)</span>
              <span>{cpuPct}%</span>
            </div>
            <div className="progress-track" style={{ height: 5 }}>
              <div
                className="progress-fill"
                style={{
                  width: `${Math.min(100, cpuPct)}%`,
                  background: "linear-gradient(90deg, #38bdf8, #6366f1)",
                }}
              />
            </div>

            <div className="gpu-widget-row muted" style={{ fontSize: 11.5, marginTop: 2 }}>
              <span>
                RAM {gpu.cpu.ram_used_gb.toFixed(1)}/{gpu.cpu.ram_total_gb.toFixed(1)} GB
              </span>
              <span>{ramPct}%</span>
            </div>
            <div className="progress-track" style={{ height: 5 }}>
              <div
                className="progress-fill"
                style={{
                  width: `${Math.min(100, ramPct)}%`,
                  background: ramPct > 85 ? "#f59e0b" : "#10b981",
                }}
              />
            </div>
          </>
        ) : null}

        {gpu?.power ? (
          <div
            className="gpu-widget-row muted"
            style={{ fontSize: 11.5, marginTop: 3, paddingTop: 4, borderTop: "1px solid var(--border)" }}
          >
            <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
              <Zap size={11} color="#fbbf24" />
              GPU {gpu.power.gpu_w.toFixed(0)} W
            </span>
            <span>PC ~{gpu.power.system_w.toFixed(0)} W</span>
          </div>
        ) : null}

        {gpu?.disks && gpu.disks.length > 0 ? (
          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 4,
              marginTop: 2,
              paddingTop: 4,
              borderTop: "1px solid var(--border)",
            }}
          >
            {gpu.disks.slice(0, 4).map((d) => (
              <div key={d.drive}>
                <div className="gpu-widget-row muted" style={{ fontSize: 11 }}>
                  <span style={{ display: "flex", alignItems: "center", gap: 4 }}>
                    <HardDrive size={10} /> {d.drive}
                  </span>
                  <span>
                    {d.free_gb.toFixed(0)} GB {tr("frei", "free")} ({Math.round(d.percent)}%)
                  </span>
                </div>
                <div className="progress-track" style={{ height: 4 }}>
                  <div
                    className="progress-fill"
                    style={{
                      width: `${Math.min(100, d.percent)}%`,
                      background: d.percent > 88 ? "#ef4444" : "#64748b",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        ) : null}
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {/* Language Switcher (DE / EN / any custom locales/*.json) */}
        <div className="row" style={{ gap: 5, justifyContent: "space-between", padding: "2px 2px 4px" }}>
          <span className="muted" style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11.5 }}>
            <Globe size={12} /> {t("common.language")}
          </span>
          {available.length <= 3 ? (
            <div className="row" style={{ gap: 4 }}>
              {available.map((loc) => (
                <button
                  key={loc.code}
                  type="button"
                  className={`btn btn-sm ${lang === loc.code ? "btn-primary" : ""}`}
                  style={{ padding: "2px 8px", fontSize: 11 }}
                  onClick={() => setLang(loc.code)}
                  title={loc.name}
                >
                  {loc.code.toUpperCase()}
                </button>
              ))}
            </div>
          ) : (
            <select
              value={lang}
              onChange={(e) => setLang(e.target.value)}
              style={{ width: "auto", minWidth: 96, padding: "2px 6px", fontSize: 11.5 }}
              aria-label={t("common.language")}
            >
              {available.map((loc) => (
                <option key={loc.code} value={loc.code}>
                  {loc.code.toUpperCase()} · {loc.name}
                </option>
              ))}
            </select>
          )}
        </div>
        <a
          href="/status"
          target="_blank"
          rel="noreferrer"
          className="btn btn-sm"
          style={{ textDecoration: "none", justifyContent: "space-between" }}
          title={t("nav.mobileStatus")}
        >
          <span>📱 {t("nav.mobileStatus")}</span>
          <ExternalLink size={13} />
        </a>
      </div>
    </aside>
  );
};
