import React from "react";
import { Activity, ArrowRight } from "lucide-react";
import type { TabId, TrainingStatus } from "../api/types";
import { useI18n } from "../i18n/I18nProvider";

interface LiveBannerProps {
  training?: TrainingStatus;
  activeTab: TabId;
  onGoTraining: () => void;
}

export const LiveBanner: React.FC<LiveBannerProps> = ({
  training,
  activeTab,
  onGoTraining,
}) => {
  const { tr } = useI18n();
  const active =
    training && ["loading", "training", "saving"].includes(training.status || "");
  if (!active || activeTab === "training") return null;

  const pct =
    training.total_steps && training.total_steps > 0
      ? Math.round(((training.current_step || 0) / training.total_steps) * 100)
      : 0;
  const etaSec =
    (training.current_step || 0) > 0 &&
    (training.total_steps || 0) > (training.current_step || 0) &&
    (training.elapsed_sec || 0) > 0
      ? Math.round(
          ((training.elapsed_sec || 0) / (training.current_step || 1)) *
            ((training.total_steps || 0) - (training.current_step || 0))
        )
      : null;
  const etaText =
    etaSec !== null
      ? etaSec >= 3600
        ? `${Math.floor(etaSec / 3600)}h ${Math.floor((etaSec % 3600) / 60)}m`
        : etaSec >= 60
          ? `${Math.floor(etaSec / 60)}m ${etaSec % 60}s`
          : `${etaSec}s`
      : null;

  return (
    <div className="live-banner">
      <div className="row" style={{ gap: 10 }}>
        <Activity size={16} color="#34d399" />
        <strong>{tr("Training läuft:", "Training running:")}</strong>
        <span>{training.adapter_name || training.model_id || tr("Aktiver Lauf", "Active run")}</span>
        <span className="badge accent">
          Step {training.current_step || 0}/{training.total_steps || "?"} · {pct}%
        </span>
        {etaText ? <span className="badge">⏳ {tr("Rest", "ETA")} ~{etaText}</span> : null}
        {training.latest_loss != null ? (
          <span className="badge green">
            Loss {Number(training.latest_loss).toFixed(4)}
          </span>
        ) : null}
        {training.energy?.system_kwh ? (
          <span className="badge">
            ⚡ {training.energy.system_kwh.toFixed(3)} kWh (
            {(training.energy.cost_eur || 0).toFixed(2)} €)
          </span>
        ) : null}
      </div>
      <button type="button" className="btn btn-sm btn-primary" onClick={onGoTraining}>
        {tr("Live-Monitor", "Live Monitor")} <ArrowRight size={13} />
      </button>
    </div>
  );
};
