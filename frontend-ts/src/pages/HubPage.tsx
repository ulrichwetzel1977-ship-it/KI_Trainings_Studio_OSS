import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Cpu,
  Download,
  Flame,
  FolderOpen,
  HardDrive,
  RefreshCw,
  Search,
  Square,
  Trash2,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  DownloadStatus,
  GpuStatus,
  HubModelItem,
  LocalModelItem,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { PageHelpButton } from "../components/HelpSystem";
import { useI18n } from "../i18n/I18nProvider";

function estimateModelParamsB(repoId: string): number | null {
  const low = repoId.toLowerCase();
  // Match explicit sizes like "35b", "e4b", "14b", "0.6b", "1.5b", "500m", "256m"
  const mB = low.match(/(?:^|[-_/e])(\d+(?:\.\d+)?)\s*b(?=$|[-_/])/i);
  if (mB) {
    const val = parseFloat(mB[1]);
    if (!Number.isNaN(val) && val > 0 && val < 2000) return val;
  }
  const mM = low.match(/(?:^|[-_/])(\d+(?:\.\d+)?)\s*m(?=$|[-_/])/i);
  if (mM) {
    const val = parseFloat(mM[1]);
    if (!Number.isNaN(val) && val >= 50 && val < 1000) return val / 1000;
  }
  if (/phi-4-mini|phi-3-mini/.test(low)) return 3.8;
  if (/phi-4(?!-mini)/.test(low)) return 14;
  if (/mistral-nemo/.test(low)) return 12;
  if (/deepseek-(v3|v4|r1)(?!.*(distill|lite|1\.5b|7b|8b|14b))/.test(low)) return 671;
  if (/mixtral-8x22/.test(low)) return 141;
  if (/mixtral-8x7/.test(low)) return 47;
  if (/command-r-plus/.test(low)) return 104;
  if (/command-r(?!-plus)/.test(low)) return 35;
  if (/tiny-aya|smol/.test(low)) return 1.5;
  return null;
}

function estimateQloraVramGb(repoId: string): {
  paramsB: number | null;
  vramGb: number | null;
} {
  const paramsB = estimateModelParamsB(repoId);
  if (paramsB === null) return { paramsB: null, vramGb: null };
  // 4-bit NF4 QLoRA + LoRA adapters + activations
  const vramGb = Math.round((paramsB * 0.65 + 2.5) * 10) / 10;
  return { paramsB, vramGb };
}

const PROVIDERS: { id: string; label: string }[] = [
  { id: "all", label: "🌐 Alle Top-Anbieter" },
  { id: "google", label: "Google (Gemma)" },
  { id: "Qwen", label: "Alibaba (Qwen)" },
  { id: "nvidia", label: "NVIDIA (Nemotron)" },
  { id: "meta-llama", label: "Meta (Llama)" },
  { id: "mistralai", label: "Mistral AI" },
  { id: "deepseek-ai", label: "DeepSeek" },
  { id: "microsoft", label: "Microsoft (Phi)" },
  { id: "HuggingFaceTB", label: "HuggingFace (SmolLM)" },
  { id: "ibm-granite", label: "IBM (Granite)" },
  { id: "CohereLabs", label: "Cohere (Command)" },
];

export const HubPage: React.FC<{
  localModels: LocalModelItem[];
  hfHome?: string;
  gpu?: GpuStatus;
  onRefreshLocal: () => Promise<void>;
  onUseInTraining: (repoId: string) => void;
}> = ({ localModels, hfHome, gpu, onRefreshLocal, onUseInTraining }) => {
  const { notify } = useToast();
  const { t, tr } = useI18n();
  const [org, setOrg] = useState("all");
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState("featured");
  const [results, setResults] = useState<HubModelItem[]>([]);
  const [loading, setLoading] = useState(false);
  const [dlStatus, setDlStatus] = useState<DownloadStatus | null>(null);
  const [showCache, setShowCache] = useState(true);
  const [onlyCompatible, setOnlyCompatible] = useState(true);

  const searchHub = async (o = org, q = query, s = sort) => {
    setLoading(true);
    try {
      const qs = new URLSearchParams({
        org: o,
        search: q,
        sort: s,
        limit: "30",
      });
      const res = await apiFetch<{ models?: HubModelItem[] } | HubModelItem[]>(
        `/api/hub/models?${qs.toString()}`
      );
      setResults(Array.isArray(res) ? res : res.models || []);
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    searchHub("all", "", "featured");
    const pollDl = async () => {
      try {
        const st = await apiFetch<DownloadStatus>("/api/hub/download/status");
        setDlStatus(st);
        if (st.status === "completed") {
          onRefreshLocal();
        }
      } catch {
        // ignore
      }
    };
    pollDl();
    const t = window.setInterval(pollDl, 2000);
    return () => window.clearInterval(t);
  }, []);

  const selectProvider = (nextOrg: string) => {
    setOrg(nextOrg);
    searchHub(nextOrg, query, sort);
  };

  const startDownload = async (modelId: string) => {
    try {
      await apiFetch("/api/hub/download", {
        method: "POST",
        body: JSON.stringify({ repo_id: modelId }),
      });
      notify(tr(`Download gestartet: ${modelId}`, `Download started: ${modelId}`), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const stopDownload = async () => {
    try {
      await apiFetch("/api/hub/download/stop", { method: "POST" });
      notify(tr("Download-Abbruch angefordert.", "Download cancellation requested."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const deleteCachedModel = async (repoId: string) => {
    if (
      !window.confirm(
        tr(
          `Modell „${repoId}“ wirklich aus dem lokalen Cache löschen?`,
          `Really delete model "${repoId}" from local cache?`
        )
      )
    )
      return;
    try {
      const res = await apiFetch<{ freed_gb?: number }>(
        `/api/hub/local/${encodeURIComponent(repoId)}`,
        { method: "DELETE" }
      );
      notify(
        tr(
          `Aus Cache gelöscht (${res.freed_gb ?? "?"} GB freigegeben).`,
          `Deleted from cache (${res.freed_gb ?? "?"} GB freed).`
        ),
        "info"
      );
      await onRefreshLocal();
      searchHub(org, query, sort);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const totalCacheGb = localModels.reduce((acc, m) => acc + (m.size_gb || 0), 0);
  const dlActive = dlStatus?.status === "downloading";

  const hwLimitGb =
    gpu?.available && gpu.vram_total_mb
      ? Math.round((gpu.vram_total_mb / 1024) * 0.94 * 10) / 10
      : gpu?.cpu?.ram_total_gb
        ? Math.round(gpu.cpu.ram_total_gb * 0.75 * 10) / 10
        : 15.0;
  const hwLabel =
    gpu?.available && gpu.vram_total_mb
      ? `${(gpu.vram_total_mb / 1024).toFixed(0)} GB VRAM · ${(gpu.name || "GPU").replace("NVIDIA GeForce ", "")}`
      : `${(gpu?.cpu?.ram_total_gb || 16).toFixed(0)} GB RAM (CPU/Controller)`;

  const enrichedResults = results.map((m) => {
    const est = estimateQloraVramGb(m.id);
    const fits = est.vramGb === null ? true : est.vramGb <= hwLimitGb;
    return { ...m, estParamsB: est.paramsB, estVramGb: est.vramGb, fits };
  });
  const visibleResults = onlyCompatible
    ? enrichedResults.filter((m) => m.fits)
    : enrichedResults;
  const hiddenCount = enrichedResults.length - visibleResults.length;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>{t("hub.title")}</h1>
          <p className="subtitle">{t("hub.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="hub" />
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowCache((v) => !v)}
          >
            <HardDrive size={13} /> Cache ({localModels.length} · {totalCacheGb.toFixed(1)} GB)
          </button>
          <button type="button" className="btn btn-sm" onClick={() => onRefreshLocal()}>
            <RefreshCw size={13} /> {t("common.refresh")}
          </button>
        </div>
      </div>

      {/* Live Download Bar */}
      {dlActive && dlStatus ? (
        <div
          className="card"
          style={{
            marginBottom: 16,
            borderColor: "rgba(16,185,129,0.5)",
            background: "rgba(16,185,129,0.08)",
          }}
        >
          <div className="row" style={{ justifyContent: "space-between" }}>
            <strong>⬇️ {tr("Lade herunter", "Downloading")}: {dlStatus.repo_id}</strong>
            <div className="row">
              <span className="badge green">
                {(dlStatus.downloaded_gb || 0).toFixed(2)} / {(dlStatus.total_gb || 0).toFixed(2)} GB ({Math.round(dlStatus.percent || 0)}%)
              </span>
              <button type="button" className="btn btn-sm btn-danger" onClick={stopDownload}>
                <Square size={12} /> {tr("Stopp", "Stop")}
              </button>
            </div>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${Math.min(100, dlStatus.percent || 0)}%` }} />
          </div>
          {dlStatus.message ? <div className="muted">{dlStatus.message}</div> : null}
        </div>
      ) : null}

      {/* Local Model Cache (3-column grid, collapsible) */}
      {showCache ? (
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card-header">
            <div>
              <h3>💾 {tr("Lokaler Modell-Cache", "Local Model Cache")} ({localModels.length} {tr("Modelle", "models")} · {totalCacheGb.toFixed(2)} GB)</h3>
              {hfHome ? <div className="muted">{hfHome}</div> : null}
            </div>
            {hfHome ? (
              <button
                type="button"
                className="btn btn-sm"
                onClick={() =>
                  apiFetch("/api/system/open-folder", {
                    method: "POST",
                    body: JSON.stringify({ path: hfHome }),
                  })
                }
              >
                <FolderOpen size={13} /> {tr("Cache-Ordner öffnen", "Open Cache Folder")}
              </button>
            ) : null}
          </div>

          {localModels.length === 0 ? (
            <div className="muted">{tr("Noch keine lokalen Modelle im Cache.", "No local models in cache yet.")}</div>
          ) : (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))",
                gap: 10,
              }}
            >
              {localModels.map((m) => (
                <div key={m.id} className="entry-card" style={{ justifyContent: "space-between" }}>
                  <div>
                    <strong style={{ wordBreak: "break-all" }}>{m.id}</strong>
                    <div className="muted" style={{ marginTop: 3 }}>
                      <strong>{m.size_gb} GB</strong>
                      {m.last_modified ? ` · ${m.last_modified}` : ""}
                    </div>
                  </div>
                  <div className="row" style={{ justifyContent: "space-between", marginTop: 6 }}>
                    <button
                      type="button"
                      className="btn btn-sm btn-primary"
                      onClick={() => onUseInTraining(m.id)}
                    >
                      <Flame size={12} /> {tr("Im Training nutzen", "Use in Training")}
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm btn-danger"
                      onClick={() => deleteCachedModel(m.id)}
                      title={tr("Aus lokalem Cache löschen", "Delete from local cache")}
                    >
                      <Trash2 size={12} /> {tr("Löschen", "Delete")}
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      ) : null}

      {/* Filter & Search Bar */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="pill-bar">
          {PROVIDERS.map((p) => (
            <button
              key={p.id}
              type="button"
              className={`pill ${org === p.id ? "active" : ""}`}
              onClick={() => selectProvider(p.id)}
            >
              {p.id === "all" ? tr("🌐 Alle Top-Anbieter", "🌐 All Top Providers") : p.label}
            </button>
          ))}
        </div>

        <div className="row">
          <div style={{ position: "relative", flex: 1 }}>
            <Search
              size={14}
              style={{
                position: "absolute",
                left: 10,
                top: "50%",
                transform: "translateY(-50%)",
                color: "#8b9bb8",
              }}
            />
            <input
              type="text"
              style={{ paddingLeft: 32 }}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") searchHub(org, query, sort);
              }}
              placeholder={tr("z. B. Qwen4, Gemma-4, DeepSeek, Nemotron, Llama-3.3, Mistral...", "e.g. Qwen4, Gemma-4, DeepSeek, Nemotron, Llama-3.3, Mistral...")}
            />
          </div>
          <select
            style={{ width: 215 }}
            value={sort}
            onChange={(e) => {
              setSort(e.target.value);
              searchHub(org, query, e.target.value);
            }}
          >
            <option value="featured">{tr("⭐ Neu & Beliebt (Featured)", "⭐ New & Popular (Featured)")}</option>
            <option value="downloads">{tr("🔥 Meiste Downloads", "🔥 Most Downloads")}</option>
            <option value="newest">{tr("🆕 Neueste Releases", "🆕 Newest Releases")}</option>
            <option value="likes">{tr("❤️ Meiste Likes", "❤️ Most Likes")}</option>
          </select>
          <button
            type="button"
            className="btn btn-primary"
            disabled={loading}
            onClick={() => searchHub(org, query, sort)}
          >
            {tr("Suchen", "Search")}
          </button>
        </div>

        {/* Default-ON Hardware Compatibility Filter */}
        <div
          className="row"
          style={{
            justifyContent: "space-between",
            paddingTop: 8,
            borderTop: "1px solid var(--border)",
          }}
        >
          <label
            className={`chip-check ${onlyCompatible ? "selected" : ""}`}
            style={{
              borderColor: onlyCompatible ? "rgba(16,185,129,0.65)" : undefined,
              background: onlyCompatible ? "rgba(16,185,129,0.14)" : undefined,
            }}
          >
            <input
              type="checkbox"
              checked={onlyCompatible}
              onChange={(e) => setOnlyCompatible(e.target.checked)}
            />
            <Cpu size={13} color={onlyCompatible ? "#34d399" : undefined} />
            <span>
              <strong>{tr("Nur für meine Hardware geeignet", "Compatible with my hardware only")}</strong> ({tr("Empfohlen", "Recommended")} · ≤ {hwLimitGb} GB QLoRA · {hwLabel})
            </span>
          </label>
          {onlyCompatible && hiddenCount > 0 ? (
            <span className="muted" style={{ fontSize: 12 }}>
              {tr(
                `${hiddenCount} zu große Modelle ausgeblendet (z. B. 35B–671B · Filter deaktivieren für Remote/Colab)`,
                `${hiddenCount} oversized models hidden (e.g. 35B–671B · disable filter for Remote/Colab)`
              )}
            </span>
          ) : null}
        </div>
      </div>

      {/* Full-Width 3-Column Model Grid (matching Classic Hub) */}
      <div className="card">
        <div className="card-header">
          <h3>
            {tr("HuggingFace Modelle", "HuggingFace Models")} ({visibleResults.length}
            {onlyCompatible && hiddenCount > 0 ? ` ${tr("von", "of")} ${enrichedResults.length}` : ""})
            {org !== "all"
              ? ` · ${PROVIDERS.find((p) => p.id === org)?.label || org}`
              : ""}
          </h3>
        </div>
        {loading ? <div className="muted">{tr("Lade Modelle von HuggingFace...", "Loading models from HuggingFace...")}</div> : null}
        {!loading && visibleResults.length === 0 ? (
          <div className="muted">
            {hiddenCount > 0
              ? tr(
                  `Alle ${hiddenCount} gefundenen Modelle dieses Anbieters sind größer als ${hwLimitGb} GB VRAM. Deaktiviere oben den Hardware-Filter, um auch größere Modelle (für Remote-GPU-Server / Colab) zu sehen.`,
                  `All ${hiddenCount} models found for this provider exceed ${hwLimitGb} GB VRAM. Disable the hardware filter above to view larger models (for remote GPU servers / Colab).`
                )
              : tr("Keine Modelle gefunden.", "No models found.")}
          </div>
        ) : null}

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
            gap: 12,
          }}
        >
          {visibleResults.map((m) => (
            <div
              key={m.id}
              className="entry-card"
              style={{
                justifyContent: "space-between",
                padding: "13px 14px",
                minHeight: 132,
              }}
            >
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="row" style={{ justifyContent: "space-between", gap: 6 }}>
                  {m.provider ? <span className="badge accent">{m.provider}</span> : <span />}
                  <div className="row" style={{ gap: 4 }}>
                    {m.estVramGb !== null ? (
                      <span
                        className={`badge ${m.fits ? "green" : "amber"}`}
                        title={
                          m.fits
                            ? tr(
                                `Geschätzter QLoRA-VRAM: ~${m.estVramGb} GB (passt auf deine Hardware)`,
                                `Estimated QLoRA VRAM: ~${m.estVramGb} GB (fits your hardware)`
                              )
                            : tr(
                                `Geschätzter QLoRA-VRAM: ~${m.estVramGb} GB (nur für größere Remote-GPUs / Colab)`,
                                `Estimated QLoRA VRAM: ~${m.estVramGb} GB (for larger remote GPUs / Colab only)`
                              )
                        }
                      >
                        {m.fits ? `✅ ~${m.estVramGb} GB` : `⚠️ ~${m.estVramGb} GB`}
                      </span>
                    ) : null}
                    {m.gated ? <span className="badge amber">HF-Token</span> : null}
                  </div>
                </div>
                <strong style={{ wordBreak: "break-word", fontSize: 13.5, lineHeight: 1.35 }}>
                  {m.id}
                </strong>
                <div className="row muted" style={{ gap: 10, fontSize: 11.5 }}>
                  {m.downloads != null ? (
                    <span>⬇ {m.downloads.toLocaleString(tr("de-DE", "en-US"))}</span>
                  ) : null}
                  {m.likes != null ? (
                    <span>❤ {m.likes.toLocaleString(tr("de-DE", "en-US"))}</span>
                  ) : null}
                  {m.last_modified ? <span>🕒 {m.last_modified}</span> : null}
                </div>
              </div>

              <div className="row" style={{ justifyContent: "space-between", marginTop: 10 }}>
                {m.downloaded ? (
                  <>
                    <span className="badge green">
                      <CheckCircle2 size={12} /> {tr("Lokal", "Local")} ({m.local_size_gb ?? "?"} GB)
                    </span>
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => onUseInTraining(m.id)}
                    >
                      <Flame size={12} /> {tr("Trainieren", "Train")}
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    style={{ width: "100%" }}
                    onClick={() => startDownload(m.id)}
                  >
                    <Download size={13} /> {tr("Herunterladen", "Download")}
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
