import React, { useEffect, useState } from "react";
import {
  BookOpen,
  FolderOpen,
  KeyRound,
  Moon,
  Package,
  Pause,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  Zap,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  AdapterItem,
  CompatibilityCheckItem,
  DatasetInfo,
  ExportItem,
  GpuStatus,
  LocalModelItem,
  ResumableCheckpoint,
  SystemInfoResponse,
  TrainingStatus,
  WorkerNode,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { HelpTip, PageHelpButton } from "../components/HelpSystem";
import { useI18n } from "../i18n/I18nProvider";

interface TrainingPageProps {
  datasets: DatasetInfo[];
  localModels: LocalModelItem[];
  adapters: AdapterItem[];
  gpu?: GpuStatus;
  training?: TrainingStatus;
  systemInfo?: SystemInfoResponse;
  preselectedModel?: string;
  onRefreshAdapters: () => Promise<void>;
}

const LossChart: React.FC<{ points: { step: number; loss: number }[] }> = ({
  points,
}) => {
  const { tr } = useI18n();
  if (!points || points.length < 2) {
    return (
      <div
        style={{
          height: 190,
          width: "100%",
          borderRadius: 10,
          border: "1px solid var(--border)",
          background: "#070c18",
          display: "grid",
          placeItems: "center",
          color: "var(--text-muted)",
          fontSize: 13,
        }}
      >
        {tr(
          "Loss-Kurve erscheint automatisch sobald das Training läuft",
          "Loss curve appears automatically once training starts"
        )}
      </div>
    );
  }
  const w = 1000;
  const h = 180;
  const padY = 14;
  const minLoss = Math.min(...points.map((p) => p.loss));
  const maxLoss = Math.max(...points.map((p) => p.loss));
  const lastLoss = points[points.length - 1].loss;
  const span = Math.max(0.0001, maxLoss - minLoss);
  const minStep = points[0].step;
  const maxStep = Math.max(minStep + 1, points[points.length - 1].step);
  const stepSpan = Math.max(1, maxStep - minStep);

  const coordsList = points.map((p) => {
    const x = ((p.step - minStep) / stepSpan) * w;
    const y = h - padY - ((p.loss - minLoss) / span) * (h - padY * 2);
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });
  const linePoints = coordsList.join(" ");
  const areaPoints = `0,${h} ${linePoints} ${w},${h}`;

  return (
    <div
      style={{
        width: "100%",
        borderRadius: 10,
        border: "1px solid var(--border)",
        background: "#070c18",
        padding: "10px 12px 8px",
        display: "flex",
        flexDirection: "column",
        gap: 6,
      }}
    >
      <div className="row" style={{ justifyContent: "space-between", fontSize: 11.5 }}>
        <span className="muted">Max Loss: <strong>{maxLoss.toFixed(4)}</strong></span>
        <span style={{ color: "#a5b4fc", fontWeight: 600 }}>{tr("Aktuell", "Current")}: {lastLoss.toFixed(4)}</span>
        <span style={{ color: "#34d399", fontWeight: 600 }}>Min Loss: {minLoss.toFixed(4)}</span>
      </div>
      <svg
        viewBox={`0 0 ${w} ${h}`}
        preserveAspectRatio="none"
        style={{ width: "100%", height: 175, display: "block" }}
      >
        <defs>
          <linearGradient id="lossGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#6366f1" stopOpacity="0.34" />
            <stop offset="100%" stopColor="#6366f1" stopOpacity="0.02" />
          </linearGradient>
        </defs>
        {[0.2, 0.5, 0.8].map((f) => (
          <line
            key={f}
            x1={0}
            x2={w}
            y1={padY + f * (h - padY * 2)}
            y2={padY + f * (h - padY * 2)}
            stroke="rgba(148,163,184,0.16)"
            strokeDasharray="6 6"
            vectorEffect="non-scaling-stroke"
          />
        ))}
        <polygon fill="url(#lossGrad)" points={areaPoints} />
        <polyline
          fill="none"
          stroke="#818cf8"
          strokeWidth="2.5"
          vectorEffect="non-scaling-stroke"
          points={linePoints}
        />
      </svg>
      <div className="row muted" style={{ justifyContent: "space-between", fontSize: 11 }}>
        <span>Step {minStep}</span>
        <span>{points.length} {tr("Messpunkte", "data points")}</span>
        <span>Step {maxStep}</span>
      </div>
    </div>
  );
};

function formatDuration(sec?: number): string {
  const s = Math.max(0, Math.floor(sec || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

export const TrainingPage: React.FC<TrainingPageProps> = ({
  datasets,
  localModels,
  adapters,
  gpu,
  training,
  systemInfo,
  preselectedModel,
  onRefreshAdapters,
}) => {
  const { notify } = useToast();
  const { t, tr, lang } = useI18n();
  const localeTag = lang.toLowerCase().startsWith("en") ? "en-US" : "de-DE";
  const [target, setTarget] = useState<string>("local");
  const [workers, setWorkers] = useState<WorkerNode[]>([]);
  const [clusterIds, setClusterIds] = useState<string[]>([]);
  const [compatResults, setCompatResults] = useState<CompatibilityCheckItem[]>([]);

  const presetModels = systemInfo?.available_models || systemInfo?.models || [];
  const localIdSet = React.useMemo(
    () => new Set(localModels.map((lm) => lm.id)),
    [localModels]
  );
  const groupedModels = React.useMemo(() => {
    const groups: Record<string, typeof presetModels> = {};
    for (const m of presetModels) {
      if (localIdSet.has(m.id)) continue;
      const fam = m.family || tr("Weitere Modelle", "Other Models");
      if (!groups[fam]) groups[fam] = [];
      groups[fam].push(m);
    }
    return Object.entries(groups);
  }, [presetModels, localIdSet, tr]);
  const [selectedPreset, setSelectedPreset] = useState("");
  const [customModelId, setCustomModelId] = useState("");
  const [hfTokenInput, setHfTokenInput] = useState("");
  const [hfTokenActive, setHfTokenActive] = useState(Boolean(systemInfo?.hf_token_set));
  const [forwardHfToken, setForwardHfToken] = useState(false);

  const [datasetName, setDatasetName] = useState("");
  const [quant, setQuant] = useState("4bit_nf4");
  const [adapterName, setAdapterName] = useState("gemma4_okf_v1");
  const [epochs, setEpochs] = useState(2);
  const [lr, setLr] = useState(0.0002);
  const [batchSize, setBatchSize] = useState(1);
  const [gradAccum, setGradAccum] = useState(8);
  const [loraR, setLoraR] = useState(16);
  const [loraAlpha, setLoraAlpha] = useState(32);
  const [maxLength, setMaxLength] = useState(768);
  const [gradCkpt, setGradCkpt] = useState(true);
  const [sleepAfter, setSleepAfter] = useState(false);

  const [exportsList, setExportsList] = useState<ExportItem[]>([]);
  const [checkpoints, setCheckpoints] = useState<ResumableCheckpoint[]>([]);
  const [exportModalAdapter, setExportModalAdapter] = useState<AdapterItem | null>(null);
  const [exportFormat, setExportFormat] = useState("gguf");
  const [exportQuant, setExportQuant] = useState("q8_0");
  const [ollamaQuant, setOllamaQuant] = useState("q4_K_M");
  const [ovPrecision, setOvPrecision] = useState("int4_sym");
  const [mlxBits, setMlxBits] = useState(4);
  const [exportStatus, setExportStatus] = useState<{
    status?: string;
    message?: string;
    export_name?: string;
    logs?: string[];
  } | null>(null);

  useEffect(() => {
    setHfTokenActive(Boolean(systemInfo?.hf_token_set));
    if (!selectedPreset) {
      if (localModels.length > 0) {
        setSelectedPreset(localModels[0].id);
      } else if (presetModels.length > 0) {
        setSelectedPreset(presetModels[0].id);
      }
    }
  }, [systemInfo, localModels, presetModels, selectedPreset]);

  useEffect(() => {
    if (!preselectedModel) return;
    const inDropdown =
      localModels.some((lm) => lm.id === preselectedModel) ||
      presetModels.some((pm) => pm.id === preselectedModel);
    if (inDropdown) {
      setSelectedPreset(preselectedModel);
      setCustomModelId("");
    } else {
      setCustomModelId(preselectedModel);
    }
  }, [preselectedModel, localModels, presetModels]);

  useEffect(() => {
    if (!datasetName && datasets.length) setDatasetName(datasets[0].name);
  }, [datasets, datasetName]);

  const loadExtras = async () => {
    try {
      const [wRes, eRes, cpRes] = await Promise.all([
        apiFetch<WorkerNode[] | { workers: WorkerNode[] }>("/api/workers"),
        apiFetch<ExportItem[]>("/api/exports"),
        apiFetch<ResumableCheckpoint[]>("/api/training/resumable"),
      ]);
      const allWorkers = Array.isArray(wRes) ? wRes : (wRes?.workers || []);
      setWorkers(allWorkers.filter((w) => w.server_type === "studio_gpu"));
      setExportsList(Array.isArray(eRes) ? eRes : []);
      setCheckpoints(Array.isArray(cpRes) ? cpRes : []);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadExtras();
    const pollExp = async () => {
      try {
        const st = await apiFetch<{
          status?: string;
          message?: string;
          export_name?: string;
          logs?: string[];
        }>("/api/exports/status");
        setExportStatus(st);
        if (st.status === "completed") loadExtras();
      } catch {
        // ignore
      }
    };
    pollExp();
    const t = window.setInterval(pollExp, 2500);
    return () => window.clearInterval(t);
  }, []);

  const effectiveModelId = customModelId.trim() || selectedPreset || localModels[0]?.id || "";

  const applyBestPractice = () => {
    const m = effectiveModelId.toLowerCase();
    const ds = datasets.find((d) => d.name === datasetName);
    const dsCount = ds?.count || 0;
    const recEpochs = dsCount > 0 && dsCount < 400 ? 3 : dsCount > 5000 ? 1 : 2;

    setQuant("4bit_nf4");
    setGradCkpt(true);
    setEpochs(recEpochs);

    if (/35b|32b|27b|70b|14b|12b|nemo/.test(m)) {
      setLr(0.0001);
      setBatchSize(1);
      setGradAccum(16);
      setLoraR(8);
      setLoraAlpha(16);
      setMaxLength(512);
      notify(
        tr(
          `Best Practice für großes Modell (${effectiveModelId}): 4-Bit, r=8, Batch=1, GradAccum=16, 512 Tokens.`,
          `Best practice for large model (${effectiveModelId}): 4-bit, r=8, Batch=1, GradAccum=16, 512 tokens.`
        ),
        "success"
      );
    } else if (/8b|9b|7b/.test(m)) {
      setLr(0.00015);
      setBatchSize(1);
      setGradAccum(8);
      setLoraR(16);
      setLoraAlpha(32);
      setMaxLength(768);
      notify(
        tr(
          `Best Practice für 8B–9B Modell (${effectiveModelId}): 4-Bit, r=16, LR=1.5e-4, 768 Tokens.`,
          `Best practice for 8B–9B model (${effectiveModelId}): 4-bit, r=16, LR=1.5e-4, 768 tokens.`
        ),
        "success"
      );
    } else if (/0\.6b|1b|1\.5b|2b|e2b|3b/.test(m)) {
      setLr(0.00025);
      setBatchSize(2);
      setGradAccum(4);
      setLoraR(16);
      setLoraAlpha(32);
      setMaxLength(1024);
      notify(
        tr(
          `Best Practice für kompaktes Modell (${effectiveModelId}): 4-Bit, Batch=2, 1024 Tokens, LR=2.5e-4.`,
          `Best practice for compact model (${effectiveModelId}): 4-bit, Batch=2, 1024 tokens, LR=2.5e-4.`
        ),
        "success"
      );
    } else {
      setLr(0.0002);
      setBatchSize(1);
      setGradAccum(8);
      setLoraR(16);
      setLoraAlpha(32);
      setMaxLength(768);
      notify(
        tr(
          `Best Practice für ${effectiveModelId || "4B–5B Modell"}: 4-Bit QLoRA, r=16, Batch=1, GradAccum=8, 768 Tokens.`,
          `Best practice for ${effectiveModelId || "4B–5B model"}: 4-bit QLoRA, r=16, Batch=1, GradAccum=8, 768 tokens.`
        ),
        "success"
      );
    }
  };

  const handleSaveHfToken = async () => {
    if (!hfTokenInput.trim()) return;
    try {
      await apiFetch("/api/system/hf-token", {
        method: "POST",
        body: JSON.stringify({ token: hfTokenInput.trim() }),
      });
      setHfTokenActive(true);
      setHfTokenInput("");
      notify(tr("Hugging Face Token lokal gespeichert!", "Hugging Face token saved locally!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleCheckCompat = async () => {
    if (!effectiveModelId) return notify(tr("Bitte zuerst ein Modell wählen.", "Please select a model first."), "error");
    try {
      const ids = target === "cluster" ? clusterIds : target !== "local" ? [target] : [];
      const res = await apiFetch<{ nodes: CompatibilityCheckItem[] }>(
        "/api/workers/check-compatibility",
        {
          method: "POST",
          body: JSON.stringify({
            model_id: effectiveModelId,
            quantization: quant,
            max_length: maxLength,
            worker_ids: ids,
          }),
        }
      );
      setCompatResults(res.nodes || []);
      notify(tr("Hardware-/VRAM-Kompatibilität geprüft.", "Hardware/VRAM compatibility checked."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleStart = async () => {
    if (!effectiveModelId || !datasetName) {
      notify(tr("Bitte Basismodell und Trainingsdatensatz auswählen.", "Please select a base model and training dataset."), "error");
      return;
    }
    const payload = {
      model_id: effectiveModelId,
      dataset: datasetName,
      adapter_name: adapterName.trim() || "adapter_v1",
      quantization: quant,
      epochs,
      learning_rate: lr,
      batch_size: batchSize,
      grad_accum: gradAccum,
      lora_r: loraR,
      lora_alpha: loraAlpha,
      max_length: maxLength,
      gradient_checkpointing: gradCkpt,
    };
    try {
      if (target === "local") {
        if (sleepAfter) {
          await apiFetch("/api/monitor/sleep-control", {
            method: "POST",
            body: JSON.stringify({ action: "arm" }),
          }).catch(() => {});
        }
        await apiFetch("/api/training/start", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        notify(
          tr(
            `Lokales Training gestartet: ${effectiveModelId} auf ${datasetName}!`,
            `Local training started: ${effectiveModelId} on ${datasetName}!`
          ),
          "success"
        );
      } else if (target === "cluster") {
        if (!clusterIds.length) {
          return notify(
            tr("Bitte mindestens einen GPU-Server für den Cluster wählen.", "Please select at least one GPU server for the cluster."),
            "error"
          );
        }
        await apiFetch("/api/workers/cluster-train", {
          method: "POST",
          body: JSON.stringify({
            ...payload,
            worker_ids: clusterIds,
            forward_hf_token: forwardHfToken,
          }),
        });
        notify(tr("Cluster-Training gestartet!", "Cluster training started!"), "success");
      } else {
        await apiFetch(`/api/workers/${encodeURIComponent(target)}/train`, {
          method: "POST",
          body: JSON.stringify({ ...payload, forward_hf_token: forwardHfToken }),
        });
        notify(tr("Remote-Training gestartet!", "Remote training started!"), "success");
      }
      onRefreshAdapters();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleExportColab = async () => {
    try {
      const res = await apiFetch<{ path?: string; filename?: string }>(
        "/api/training/export-colab",
        {
          method: "POST",
          body: JSON.stringify({
            model_id: effectiveModelId,
            dataset: datasetName,
            adapter_name: adapterName,
            quantization: quant,
            epochs,
            learning_rate: lr,
            lora_r: loraR,
            lora_alpha: loraAlpha,
            max_length: maxLength,
          }),
        }
      );
      notify(
        tr(`Colab-Notebook erstellt: ${res.filename || res.path}`, `Colab notebook created: ${res.filename || res.path}`),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleStartExport = async () => {
    if (!exportModalAdapter) return;
    if (active) {
      notify(
        tr(
          "Während eines laufenden Trainings ist der Export gesperrt (RAM/VRAM-Schutz). Bitte Training erst abschließen oder pausieren.",
          "Export is locked during active training (RAM/VRAM protection). Please finish or pause training first."
        ),
        "error"
      );
      return;
    }
    try {
      const base = exportModalAdapter.base_model || effectiveModelId;
      if (!base) {
        notify(
          tr(
            "Kein Basismodell für diesen Adapter bekannt – bitte links ein Basismodell auswählen.",
            "No base model known for this adapter – please select a base model on the left."
          ),
          "error"
        );
        return;
      }
      await apiFetch("/api/exports/start", {
        method: "POST",
        body: JSON.stringify({
          adapter_path: exportModalAdapter.path,
          adapter_name: exportModalAdapter.name,
          base_model: base,
          export_name: `${exportModalAdapter.name}_${exportFormat}`,
          export_format: exportFormat,
          gguf_outtype: exportQuant,
          ollama_quantize: ollamaQuant,
          openvino_weight_format: ovPrecision,
          mlx_bits: mlxBits,
          auto_ollama_import: exportFormat === "gguf" || exportFormat === "both" || exportFormat === "all",
          cleanup_merged: true,
        }),
      });
      notify(
        tr(
          `Export gestartet (${exportFormat.toUpperCase()}) für „${exportModalAdapter.name}“!`,
          `Export started (${exportFormat.toUpperCase()}) for "${exportModalAdapter.name}"!`
        ),
        "success"
      );
      setExportModalAdapter(null);
      window.setTimeout(loadExtras, 2000);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleDeleteAdapter = async (name: string) => {
    if (!window.confirm(tr(`LoRA-Adapter „${name}“ wirklich löschen?`, `Really delete LoRA adapter "${name}"?`))) return;
    try {
      await apiFetch(`/api/adapters/${encodeURIComponent(name)}`, { method: "DELETE" });
      notify(tr(`Adapter „${name}“ gelöscht.`, `Adapter "${name}" deleted.`), "info");
      onRefreshAdapters();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleDeleteExport = async (name: string) => {
    if (!window.confirm(tr(`Export „${name}“ wirklich löschen?`, `Really delete export "${name}"?`))) return;
    try {
      await apiFetch(`/api/exports/${encodeURIComponent(name)}`, { method: "DELETE" });
      notify(tr(`Export „${name}“ gelöscht.`, `Export "${name}" deleted.`), "info");
      loadExtras();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleToggleSleep = async () => {
    const next = !sleepAfter;
    setSleepAfter(next);
    try {
      await apiFetch("/api/monitor/sleep-control", {
        method: "POST",
        body: JSON.stringify({ action: next ? "arm" : "disarm" }),
      });
    } catch {
      // ignore
    }
  };

  const active = Boolean(
    training && ["loading", "training", "saving"].includes(training.status || "")
  );

  const etaSec =
    active &&
    training &&
    (training.current_step || 0) > 0 &&
    (training.total_steps || 0) > (training.current_step || 0) &&
    (training.elapsed_sec || 0) > 0
      ? Math.round(
          ((training.elapsed_sec || 0) / (training.current_step || 1)) *
            ((training.total_steps || 0) - (training.current_step || 0))
        )
      : null;
  const finishClock =
    etaSec !== null
      ? new Date(Date.now() + etaSec * 1000).toLocaleTimeString(localeTag, {
          hour: "2-digit",
          minute: "2-digit",
        })
      : null;

  const kpiStyle: React.CSSProperties = {
    background: "var(--bg-input)",
    border: "1px solid var(--border)",
    borderRadius: 10,
    padding: "10px 12px",
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>
            {t("training.title")} ({quant.startsWith("4bit") ? "4-Bit" : quant.toUpperCase()}
            {gpu?.name ? ` · ${gpu.name.replace("NVIDIA GeForce ", "")}` : ""})
          </h1>
          <p className="subtitle">{t("training.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="training" />
          <button type="button" className="btn" onClick={handleExportColab}>
            <BookOpen size={14} /> {t("training.colab")}
          </button>
          <button type="button" className="btn btn-primary" disabled={active} onClick={handleStart}>
            <Play size={14} /> {t("training.start")}
          </button>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "375px minmax(0, 1fr)", gap: 16, alignItems: "start" }}>
        {/* Left: Configuration Column (matching Classic layout) */}
        <div className="card">
          <div className="card-header">
            <h3>{tr("Konfiguration", "Configuration")}</h3>
            <div className="row" style={{ gap: 6 }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => window.dispatchEvent(new CustomEvent("kichat:open"))}
                title={tr(
                  "KI-Assistent zu Modellen, QLoRA-Einstellungen & Exporten befragen",
                  "Ask AI Assistant about models, QLoRA settings & exports"
                )}
              >
                🤖 {tr("KI-Hilfe", "AI Help")}
              </button>
              <button type="button" className="btn btn-sm" onClick={applyBestPractice}>
                <Sparkles size={12} /> {tr("Best Practice setzen", "Apply Best Practice")}
              </button>
            </div>
          </div>

          <div className="field">
            <label>
              {tr("Ziel-GPU / Server (für parallele Jobs & Cluster)", "Target GPU / Server (for parallel jobs & cluster)")}
              <HelpTip text={t("training.tips.target")} />
            </label>
            <select value={target} onChange={(e) => setTarget(e.target.value)}>
              <option value="local">{tr("💻 Lokal (Dieser PC)", "💻 Local (This PC)")}</option>
              {workers.map((w) => (
                <option key={w.id} value={w.id}>
                  🖥️ {w.name} {w.gpu_name ? `(${w.gpu_name})` : ""}
                </option>
              ))}
              {workers.length > 0 ? (
                <option value="cluster">🌐 Multi-GPU Cluster ({workers.length} Nodes)</option>
              ) : null}
            </select>
          </div>

          {target === "cluster" ? (
            <div className="chip-grid">
              {workers.map((w) => {
                const sel = clusterIds.includes(w.id);
                return (
                  <label key={w.id} className={`chip-check ${sel ? "selected" : ""}`}>
                    <input
                      type="checkbox"
                      checked={sel}
                      onChange={() =>
                        setClusterIds((prev) =>
                          prev.includes(w.id) ? prev.filter((x) => x !== w.id) : [...prev, w.id]
                        )
                      }
                    />
                    {w.name}
                  </label>
                );
              })}
            </div>
          ) : null}

          {target !== "local" ? (
            <button type="button" className="btn btn-sm" onClick={handleCheckCompat}>
              <ShieldCheck size={13} /> {tr("Hardware-/VRAM-Kompatibilität prüfen", "Check Hardware / VRAM Compatibility")}
            </button>
          ) : null}

          {compatResults.length > 0 ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
              {compatResults.map((c) => (
                <div key={c.id} className="entry-card" style={{ padding: 7, fontSize: 12 }}>
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <strong>{c.name}</strong>
                    <span className={`badge ${c.compatible ? "green" : "red"}`}>
                      {c.compatible ? "OK" : tr("Zu wenig VRAM", "Insufficient VRAM")}
                    </span>
                  </div>
                  <div className="muted">{c.reason}</div>
                </div>
              ))}
            </div>
          ) : null}

          <div className="field">
            <label>
              {tr("Basismodell (Lokal geladen & Empfehlungen)", "Base Model (Loaded Locally & Recommendations)")}
              <HelpTip text={t("training.tips.baseModel")} />
            </label>
            <select value={selectedPreset} onChange={(e) => setSelectedPreset(e.target.value)}>
              {localModels.length > 0 ? (
                <optgroup label={tr(`💾 Lokal geladen – sofort bereit (${localModels.length})`, `💾 Loaded locally – ready to use (${localModels.length})`)}>
                  {localModels.map((lm) => (
                    <option key={`local-${lm.id}`} value={lm.id}>
                      💾 {lm.id} ({lm.size_gb} GB · {tr("lokal", "local")})
                    </option>
                  ))}
                </optgroup>
              ) : null}
              {groupedModels.map(([family, items]) => (
                <optgroup key={family} label={tr(`☁️ ${family} (Download bei Start)`, `☁️ ${family} (Download on start)`)}>
                  {items.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>

          <div className="field">
            <label>{tr("Oder beliebige Hugging-Face Modell-ID (optional)", "Or any Hugging Face Model ID (optional)")}</label>
            <input
              type="text"
              value={customModelId}
              onChange={(e) => setCustomModelId(e.target.value)}
              placeholder={tr("z. B. google/gemma-4-E4B-it oder Qwen/Qwen4-35B-A3B", "e.g. google/gemma-4-E4B-it or Qwen/Qwen4-35B-A3B")}
            />
          </div>

          <div className="field">
            <label>
              Hugging Face Token{" "}
              {hfTokenActive ? <span className="badge green">{tr("aktiv", "active")}</span> : <span className="badge">{tr("nicht gesetzt", "not set")}</span>}
            </label>
            <div className="row">
              <input
                type="password"
                className="grow"
                value={hfTokenInput}
                onChange={(e) => setHfTokenInput(e.target.value)}
                placeholder="hf_..."
              />
              <button type="button" className="btn btn-sm" onClick={handleSaveHfToken}>
                <KeyRound size={12} /> {tr("Speichern", "Save")}
              </button>
            </div>
          </div>

          <label className="check-line">
            <input
              type="checkbox"
              checked={forwardHfToken}
              onChange={(e) => setForwardHfToken(e.target.checked)}
            />
            <span className="muted">
              {tr(
                "HF-Token beim Remote-Training an GPU-Server mitübertragen (Opt-in · wird dort nicht gespeichert)",
                "Forward HF token to GPU server for remote training (opt-in · not stored there)"
              )}
            </span>
          </label>

          <div className="field">
            <label>{tr("Trainingsdatensatz (.jsonl)", "Training Dataset (.jsonl)")}</label>
            <select value={datasetName} onChange={(e) => setDatasetName(e.target.value)}>
              {datasets.map((d) => (
                <option key={d.name} value={d.name}>
                  {d.name} ({d.count.toLocaleString(localeTag)} {tr("Einträge", "entries")})
                </option>
              ))}
            </select>
          </div>

          <div className="field">
            <label>
              {tr("Quantisierung", "Quantization")}
              <HelpTip text={t("training.tips.quant")} />
            </label>
            <select value={quant} onChange={(e) => setQuant(e.target.value)}>
              <option value="4bit_nf4">{tr("4-Bit NF4 QLoRA (Empfohlen · minimaler VRAM)", "4-Bit NF4 QLoRA (Recommended · minimal VRAM)")}</option>
              <option value="4bit_fp4">4-Bit FP4 QLoRA</option>
              <option value="8bit">8-Bit LoRA</option>
              <option value="none_bf16">BF16 / FP16 (Standard LoRA)</option>
            </select>
          </div>

          <div className="field">
            <label>{tr("Name des neuen LoRA-Adapters", "New LoRA Adapter Name")}</label>
            <input type="text" value={adapterName} onChange={(e) => setAdapterName(e.target.value)} />
          </div>

          <div className="grid-2" style={{ gap: 8 }}>
            <div className="field">
              <label>{tr("Epochen", "Epochs")}</label>
              <input type="number" min={1} max={20} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>{tr("Lernrate", "Learning Rate")}</label>
              <input type="number" step="0.00005" value={lr} onChange={(e) => setLr(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>Batch Size</label>
              <input type="number" min={1} max={16} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>Grad. Accumulation</label>
              <input type="number" min={1} max={64} value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>
                LoRA Rank (r)
                <HelpTip text={t("training.tips.loraR")} />
              </label>
              <input type="number" min={4} max={128} value={loraR} onChange={(e) => setLoraR(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>LoRA Alpha</label>
              <input type="number" min={8} max={256} value={loraAlpha} onChange={(e) => setLoraAlpha(Number(e.target.value))} />
            </div>
          </div>

          <div className="field">
            <label>
              {tr("Max. Sequenzlänge (Tokens pro Beispiel)", "Max Sequence Length (tokens per example)")}
              <HelpTip text={t("training.tips.maxLength")} />
            </label>
            <select value={maxLength} onChange={(e) => setMaxLength(Number(e.target.value))}>
              <option value={512}>{tr("512 Tokens (extra sparsam)", "512 tokens (extra lean)")}</option>
              <option value={768}>{tr("768 Tokens (Empfohlen für 16 GB VRAM)", "768 tokens (Recommended for 16 GB VRAM)")}</option>
              <option value={1024}>{tr("1024 Tokens", "1024 tokens")}</option>
              <option value={2048}>{tr("2048 Tokens (24+ GB VRAM)", "2048 tokens (24+ GB VRAM)")}</option>
            </select>
          </div>

          <label className="check-line">
            <input type="checkbox" checked={gradCkpt} onChange={(e) => setGradCkpt(e.target.checked)} />
            <span>{tr("Gradient Checkpointing (spart VRAM)", "Gradient Checkpointing (saves VRAM)")}</span>
          </label>
          <label className="check-line">
            <input type="checkbox" checked={sleepAfter} onChange={handleToggleSleep} />
            <span>{tr("🌙 Nach Abschluss PC automatisch in den Energiesparmodus versetzen", "🌙 Automatically put PC to sleep after completion")}</span>
          </label>
        </div>

        {/* Right Column: Live Progress + Loss Curve + Adapters + Exports */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16, minWidth: 0 }}>
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("Live-Fortschritt & Loss-Kurve", "Live Progress & Loss Curve")}</h3>
                <div className="muted">{training?.message || tr("Bereit für das Training.", "Ready for training.")}</div>
              </div>
              <div className="row" style={{ gap: 6 }}>
                <button type="button" className="btn btn-sm" onClick={handleToggleSleep}>
                  <Moon size={12} /> Standby {sleepAfter ? tr("EIN", "ON") : tr("AUS", "OFF")}
                </button>
                <span className={`badge ${active ? "green" : ""}`}>
                  {(training?.status || "IDLE").toUpperCase()}
                </span>
                {active ? (
                  <>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => apiFetch("/api/training/pause", { method: "POST" })}
                    >
                      <Pause size={12} /> Pause
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => apiFetch("/api/training/stop", { method: "POST" })}
                    >
                      <Square size={12} /> {tr("Stopp", "Stop")}
                    </button>
                  </>
                ) : null}
              </div>
            </div>

            {/* 4 Training KPIs */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>STEP</div>
                <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>
                  {training?.current_step || 0} / {training?.total_steps || 0}
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("EPOCHE", "EPOCH")}</div>
                <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>
                  {Number(training?.current_epoch || 0).toFixed(1)} / {training?.total_epochs || 0}
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("AKTUELLER LOSS", "CURRENT LOSS")}</div>
                <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2, color: "#a5b4fc" }}>
                  {training?.latest_loss != null ? Number(training.latest_loss).toFixed(4) : "—"}
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("LAUFZEIT / RESTZEIT", "ELAPSED / REMAINING")}</div>
                <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>
                  {formatDuration(training?.elapsed_sec)}
                </div>
                {etaSec !== null ? (
                  <div className="muted" style={{ fontSize: 11, marginTop: 2, color: "#6ee7b7" }}>
                    ⏳ {tr("Rest", "ETA")} ~{formatDuration(etaSec)} ({tr("ca.", "approx.")} {finishClock})
                  </div>
                ) : null}
              </div>
            </div>

            {/* 4 Energy KPIs */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>
                  <Zap size={10} color="#fbbf24" /> {tr("AKTUELL (GPU / PC)", "CURRENT (GPU / PC)")}
                </div>
                <div style={{ fontSize: 15, fontWeight: 700, marginTop: 2 }}>
                  {gpu?.power ? `${gpu.power.gpu_w.toFixed(0)} W / ~${gpu.power.system_w.toFixed(0)} W` : "— W"}
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("⚡ GPU (EINHEIT)", "⚡ GPU (SESSION)")}</div>
                <div style={{ fontSize: 15, fontWeight: 700, marginTop: 2 }}>
                  {(training?.energy?.gpu_kwh || 0).toFixed(3)} kWh
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("🏠 PC GESAMT (EINHEIT)", "🏠 PC TOTAL (SESSION)")}</div>
                <div style={{ fontSize: 15, fontWeight: 700, marginTop: 2 }}>
                  ≈ {(training?.energy?.system_kwh || 0).toFixed(3)} kWh
                </div>
              </div>
              <div style={kpiStyle}>
                <div className="muted" style={{ fontSize: 11 }}>{tr("💶 STROMKOSTEN (~0,32€)", "💶 POWER COST (~€0.32/kWh)")}</div>
                <div style={{ fontSize: 15, fontWeight: 700, marginTop: 2, color: "#34d399" }}>
                  ≈ {(training?.energy?.cost_eur || 0).toFixed(2)} €
                </div>
              </div>
            </div>

            <LossChart points={training?.loss_history || []} />

            <div className="console-box">
              {(training?.logs && training.logs.length > 0
                ? training.logs
                : [tr("Noch keine Trainings-Logs.", "No training logs yet.")]
              ).join("\n")}
            </div>
          </div>

          {/* Resumable Checkpoints */}
          {checkpoints.length > 0 ? (
            <div className="card" style={{ borderColor: "rgba(245,158,11,0.45)" }}>
              <div className="card-header">
                <h3>⏸️ {tr("Fortsetzbare Checkpoints", "Resumable Checkpoints")} ({checkpoints.length})</h3>
                <button type="button" className="btn btn-sm" onClick={loadExtras}>
                  <RefreshCw size={12} />
                </button>
              </div>
              {checkpoints.map((cp) => (
                <div key={cp.adapter_name} className="entry-card">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <div>
                      <strong>{cp.adapter_name}</strong> · Step {cp.step}
                      <div className="muted">
                        {cp.base_model} · {cp.dataset}
                      </div>
                    </div>
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm btn-success"
                        onClick={async () => {
                          try {
                            await apiFetch("/api/training/resume", {
                              method: "POST",
                              body: JSON.stringify({ adapter_name: cp.adapter_name }),
                            });
                            notify(
                              tr(`Setze ${cp.adapter_name} ab Step ${cp.step} fort!`, `Resuming ${cp.adapter_name} from step ${cp.step}!`),
                              "success"
                            );
                          } catch (e) {
                            notify(String(e), "error");
                          }
                        }}
                      >
                        <Play size={12} /> {tr("Fortsetzen", "Resume")}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={async () => {
                          await apiFetch(
                            `/api/training/checkpoints/${encodeURIComponent(cp.adapter_name)}`,
                            { method: "DELETE" }
                          );
                          loadExtras();
                        }}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          ) : null}

          {/* Saved LoRA Adapters */}
          <div className="card">
            <div className="card-header">
              <h3>{tr("Gespeicherte LoRA-Adapter", "Saved LoRA Adapters")} ({adapters.length})</h3>
              <button type="button" className="btn btn-sm" onClick={() => onRefreshAdapters()}>
                <RefreshCw size={12} />
              </button>
            </div>

            {exportModalAdapter ? (
              <div
                className="card"
                style={{
                  background: "rgba(99,102,241,0.1)",
                  borderColor: "rgba(99,102,241,0.45)",
                  padding: 12,
                }}
              >
                <div className="card-header">
                  <div>
                    <strong>📦 {tr("Adapter exportieren", "Export Adapter")}: {exportModalAdapter.name}</strong>
                    <div className="muted">{tr("Basismodell", "Base model")}: {exportModalAdapter.base_model || effectiveModelId}</div>
                  </div>
                  <button type="button" className="btn btn-sm" onClick={() => setExportModalAdapter(null)}>
                    {tr("Abbrechen", "Cancel")}
                  </button>
                </div>
                {active ? (
                  <div className="badge amber" style={{ width: "fit-content" }}>
                    {tr(
                      "⏸️ Export erst möglich, wenn das laufende Training pausiert oder abgeschlossen ist (schützt deinen RAM/VRAM).",
                      "⏸️ Export is only available once active training is paused or finished (protects your RAM/VRAM)."
                    )}
                  </div>
                ) : null}
                <div className="row" style={{ alignItems: "flex-end" }}>
                  <div className="field grow">
                    <label>{tr("Zielformat", "Target Format")}</label>
                    <select value={exportFormat} onChange={(e) => setExportFormat(e.target.value)}>
                      <option value="gguf">GGUF (Ollama / LM Studio / llama.cpp)</option>
                      <option value="openvino">Intel NPU / OpenVINO IR</option>
                      <option value="mlx">Apple Silicon MLX (macOS M1–M4)</option>
                      <option value="both">GGUF + Apple MLX</option>
                      <option value="all">{tr("Alle Formate (GGUF + MLX + OpenVINO)", "All Formats (GGUF + MLX + OpenVINO)")}</option>
                    </select>
                  </div>
                  {exportFormat === "openvino" || exportFormat === "all" ? (
                    <div className="field" style={{ width: 210 }}>
                      <label>{tr("OpenVINO NPU Präzision", "OpenVINO NPU Precision")}</label>
                      <select value={ovPrecision} onChange={(e) => setOvPrecision(e.target.value)}>
                        <option value="int4_sym">{tr("INT4 Symmetrisch (NPU Empfohlen)", "INT4 Symmetric (NPU Recommended)")}</option>
                        <option value="int8">{tr("INT8 (Höchste Qualität)", "INT8 (Highest Quality)")}</option>
                      </select>
                    </div>
                  ) : null}
                  {exportFormat === "gguf" || exportFormat === "both" || exportFormat === "all" ? (
                    <>
                      <div className="field" style={{ width: 165 }}>
                        <label>
                          {tr("GGUF Basis-Format", "GGUF Base Format")}
                          <HelpTip text={t("training.tips.ggufOuttype")} />
                        </label>
                        <select value={exportQuant} onChange={(e) => setExportQuant(e.target.value)}>
                          <option value="q8_0">{tr("Q8_0 (Empfohlen)", "Q8_0 (Recommended)")}</option>
                          <option value="bf16">{tr("BF16 (Verlustfrei)", "BF16 (Lossless)")}</option>
                          <option value="f16">F16</option>
                        </select>
                      </div>
                      <div className="field" style={{ width: 205 }}>
                        <label>
                          {tr("4-Bit Ziel-Quantisierung", "4-Bit Target Quantization")}
                          <HelpTip text={t("training.tips.ollamaQuant")} />
                        </label>
                        <select value={ollamaQuant} onChange={(e) => setOllamaQuant(e.target.value)}>
                          <option value="q4_K_M">{tr("Q4_K_M (Empfohlen · beste 4-Bit-Qualität)", "Q4_K_M (Recommended · best 4-bit quality)")}</option>
                          <option value="q4_0">{tr("Q4_0 (Extra schnell / ältere CPUs)", "Q4_0 (Extra fast / older CPUs)")}</option>
                          <option value="q5_K_M">{tr("Q5_K_M (Sehr hohe Qualität)", "Q5_K_M (Very high quality)")}</option>
                          <option value="q8_0">{tr("Q8_0 (Nahezu verlustfrei)", "Q8_0 (Near lossless)")}</option>
                          <option value="">{tr("Keine Nach-Quantisierung", "No post-quantization")}</option>
                        </select>
                      </div>
                    </>
                  ) : null}
                  {exportFormat === "mlx" || exportFormat === "both" || exportFormat === "all" ? (
                    <div className="field" style={{ width: 130 }}>
                      <label>MLX Bits</label>
                      <select value={mlxBits} onChange={(e) => setMlxBits(Number(e.target.value))}>
                        <option value={4}>4-Bit</option>
                        <option value={8}>8-Bit</option>
                      </select>
                    </div>
                  ) : null}
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={active}
                    onClick={handleStartExport}
                  >
                    {tr("Export starten", "Start Export")}
                  </button>
                </div>
              </div>
            ) : null}

            {exportStatus &&
            ["merging", "converting", "importing"].includes(exportStatus.status || "") ? (
              <div
                className="card"
                style={{
                  background: "rgba(16,185,129,0.08)",
                  borderColor: "rgba(16,185,129,0.45)",
                  padding: 10,
                }}
              >
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <strong>⚙️ {tr("Export läuft", "Export running")}: {exportStatus.export_name || "Adapter"}</strong>
                  <span className="badge green">{(exportStatus.status || "").toUpperCase()}</span>
                </div>
                {exportStatus.message ? <div className="muted">{exportStatus.message}</div> : null}
                {exportStatus.logs && exportStatus.logs.length > 0 ? (
                  <div className="console-box" style={{ maxHeight: 120 }}>
                    {exportStatus.logs.slice(-10).join("\n")}
                  </div>
                ) : null}
              </div>
            ) : null}

            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {adapters.length === 0 ? (
                <div className="muted">{tr("Noch keine LoRA-Adapter vorhanden.", "No LoRA adapters yet.")}</div>
              ) : (
                adapters.map((a) => (
                  <div key={a.name} className="entry-card">
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <div>
                        <strong>{a.name}</strong>
                        <div className="muted">
                          {a.base_model ? `${tr("Basis", "Base")}: ${a.base_model}` : ""}
                          {a.dataset ? ` · ${tr("Datensatz", "Dataset")}: ${a.dataset}` : ""}
                          {a.latest_loss != null ? ` · Loss: ${Number(a.latest_loss).toFixed(4)}` : ""}
                        </div>
                      </div>
                      <div className="row" style={{ gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          onClick={() => setExportModalAdapter(a)}
                        >
                          <Package size={12} /> {tr("Exportieren", "Export")}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          onClick={() => handleDeleteAdapter(a.name)}
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Finished Exports */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>📦 {tr("Fertige Modell-Exporte (GGUF · Apple MLX · Intel NPU)", "Finished Model Exports (GGUF · Apple MLX · Intel NPU)")}</h3>
                {systemInfo?.exports_dir ? (
                  <div className="muted">{tr("Gespeichert unter", "Saved in")} {systemInfo.exports_dir}</div>
                ) : null}
              </div>
              <button type="button" className="btn btn-sm" onClick={loadExtras}>
                <RefreshCw size={12} />
              </button>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {exportsList.length === 0 ? (
                <div className="muted">{tr("Noch keine fertigen Exporte vorhanden.", "No finished exports yet.")}</div>
              ) : (
                exportsList.map((ex) => (
                  <div key={ex.name} className="entry-card">
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <div>
                        <strong>{ex.name}</strong>{" "}
                        {ex.has_gguf || ex.gguf_file ? <span className="badge accent">GGUF</span> : null}{" "}
                        {ex.has_mlx ? <span className="badge green">Apple MLX</span> : null}{" "}
                        {ex.has_openvino ? <span className="badge amber">Intel NPU</span> : null}
                        <div className="muted">
                          {ex.size_gb != null ? `${ex.size_gb} GB` : ex.size_mb ? `${ex.size_mb} MB` : ""}
                          {ex.base_model ? ` · ${tr("Basis", "Base")}: ${ex.base_model}` : ""}
                          {ex.created ? ` · ${ex.created}` : ""}
                        </div>
                      </div>
                      <div className="row" style={{ gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={async () => {
                            const folderPath = ex.folder || ex.path || "";
                            if (!folderPath) {
                              notify(tr("Kein Export-Ordnerpfad vorhanden.", "No export folder path available."), "error");
                              return;
                            }
                            try {
                              await apiFetch("/api/system/open-folder", {
                                method: "POST",
                                body: JSON.stringify({ path: folderPath }),
                              });
                            } catch (e) {
                              notify(String(e), "error");
                            }
                          }}
                        >
                          <FolderOpen size={12} /> {tr("Ordner öffnen", "Open Folder")}
                        </button>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          onClick={() => handleDeleteExport(ex.name)}
                        >
                          <Trash2 size={12} /> {tr("Löschen", "Delete")}
                        </button>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
