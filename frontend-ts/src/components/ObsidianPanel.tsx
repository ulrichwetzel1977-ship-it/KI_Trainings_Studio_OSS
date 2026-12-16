import React, { useEffect, useState } from "react";
import {
  Eye,
  FolderOpen,
  Play,
  RefreshCw,
  Search,
  Square,
  Trash2,
} from "lucide-react";
import { apiFetch } from "../api/client";
import { DocPreviewModal } from "./DocPreviewModal";
import { useToast } from "./ToastProvider";
import { useI18n } from "../i18n/I18nProvider";

interface ObsidianNote {
  rel_path: string;
  title?: string;
  folder?: string;
  top_folder?: string;
  type?: string;
  status?: string;
  obsidian_status?: string;
  language?: string;
  tags?: string[];
  aliases?: string[];
  word_count?: number;
}

interface ObsidianScanResult {
  vault_path: string;
  total_notes: number;
  folders?: string[];
  types?: string[];
  statuses?: string[];
  languages?: string[];
  top_tags?: ([string, number] | { tag: string; count: number } | string)[];
  notes: ObsidianNote[];
  scanned_at?: string;
}

interface ObsidianStatus {
  status: string;
  mode?: string;
  provider_label?: string;
  total_notes?: number;
  processed_notes?: number;
  generated_pairs?: number;
  dataset_name?: string;
  message?: string;
  error?: string | null;
  logs?: string[];
  checkpoint?: {
    remaining_rel_paths?: string[];
    total_count?: number;
    dataset_name?: string;
    saved_at?: string;
    reason?: string;
  } | null;
}

export const ObsidianPanel: React.FC<{ onDatasetsChanged: () => void }> = ({
  onDatasetsChanged,
}) => {
  const { notify } = useToast();
  const { tr } = useI18n();
  const [vaultPath, setVaultPath] = useState("");
  const [notes, setNotes] = useState<ObsidianNote[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [filterText, setFilterText] = useState("");
  const [filterFolder, setFilterFolder] = useState("");
  const [filterType, setFilterType] = useState("");
  const [filterStatus, setFilterStatus] = useState("");
  const [filterLang, setFilterLang] = useState("");
  const [filterTag, setFilterTag] = useState("");
  const [facets, setFacets] = useState<{
    folders: string[];
    types: string[];
    statuses: string[];
    languages: string[];
    top_tags: { tag: string; count?: number }[];
  }>({ folders: [], types: [], statuses: [], languages: [], top_tags: [] });
  const [scanning, setScanning] = useState(false);

  const [datasetName, setDatasetName] = useState("obsidian_okf.jsonl");
  const [append, setAppend] = useState(false);
  const [mode, setMode] = useState("structure");
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434");
  const [externalModel, setExternalModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [targetLang, setTargetLang] = useState("auto");
  const [pairsPerNote, setPairsPerNote] = useState(4);
  const [systemPrompt, setSystemPrompt] = useState("");
  const [status, setStatus] = useState<ObsidianStatus | null>(null);
  const [previewPath, setPreviewPath] = useState<string | null>(null);

  const applyScanData = (scan: ObsidianScanResult) => {
    setVaultPath(scan.vault_path || "");
    const list = scan.notes || [];
    setNotes(list);
    setSelected(list.map((n) => n.rel_path));
    const normTags = (scan.top_tags || []).map((t) => {
      if (typeof t === "string") return { tag: t };
      if (Array.isArray(t)) return { tag: String(t[0]), count: Number(t[1]) || undefined };
      return { tag: String(t.tag), count: t.count };
    });
    const folders =
      scan.folders && scan.folders.length
        ? scan.folders
        : Array.from(new Set(list.map((n) => n.top_folder || n.folder || "").filter(Boolean))).sort();
    const types =
      scan.types && scan.types.length
        ? scan.types
        : Array.from(new Set(list.map((n) => n.type || "").filter(Boolean))).sort();
    const statuses =
      scan.statuses && scan.statuses.length
        ? scan.statuses
        : Array.from(new Set(list.map((n) => n.status || n.obsidian_status || "").filter(Boolean))).sort();
    const languages =
      scan.languages && scan.languages.length
        ? scan.languages
        : Array.from(new Set(list.map((n) => n.language || "").filter(Boolean))).sort();
    setFacets({ folders, types, statuses, languages, top_tags: normTags });
  };

  useEffect(() => {
    apiFetch<{ has_scan?: boolean; scan?: ObsidianScanResult }>("/api/obsidian/last-scan")
      .then((res) => {
        if (res.has_scan && res.scan) {
          applyScanData(res.scan);
        }
      })
      .catch(() => {});

    const poll = () => {
      apiFetch<ObsidianStatus>("/api/obsidian/status")
        .then(setStatus)
        .catch(() => {});
    };
    poll();
    const t = window.setInterval(poll, 2000);
    return () => window.clearInterval(t);
  }, []);

  const pickVault = async () => {
    try {
      const res = await apiFetch<{ path?: string }>("/api/system/pick-folder", {
        method: "POST",
        body: JSON.stringify({ initial_dir: vaultPath || undefined }),
      });
      if (res.path) setVaultPath(res.path);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleScan = async () => {
    if (!vaultPath.trim()) {
      return notify(tr("Bitte Vault-Pfad eingeben.", "Please enter a vault path."), "error");
    }
    setScanning(true);
    try {
      const res = await apiFetch<ObsidianScanResult>("/api/obsidian/scan", {
        method: "POST",
        body: JSON.stringify({ vault_path: vaultPath.trim() }),
      });
      applyScanData(res);
      notify(
        tr(
          `Vault gescannt: ${(res.notes || []).length} OKF-Notizen gefunden!`,
          `Vault scanned: ${(res.notes || []).length} OKF notes found!`
        ),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setScanning(false);
    }
  };

  const handleGenerate = async () => {
    if (!selected.length) {
      return notify(
        tr("Bitte mindestens eine Notiz auswählen.", "Please select at least one note."),
        "error"
      );
    }
    try {
      const st = await apiFetch<ObsidianStatus>("/api/obsidian/generate", {
        method: "POST",
        body: JSON.stringify({
          vault_path: vaultPath.trim(),
          rel_paths: selected,
          dataset_name: datasetName.trim() || "obsidian_okf.jsonl",
          mode,
          pairs_per_note: pairsPerNote,
          append,
          target_language: targetLang,
          system_prompt: systemPrompt.trim(),
          external_model: externalModel.trim(),
          external_api_key: apiKey.trim(),
          ollama_url: ollamaUrl.trim(),
        }),
      });
      setStatus(st);
      notify(
        tr("Obsidian-OKF Generierung gestartet!", "Obsidian OKF generation started!"),
        "success"
      );
      onDatasetsChanged();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleResume = async () => {
    try {
      const st = await apiFetch<ObsidianStatus>("/api/obsidian/resume", {
        method: "POST",
        body: JSON.stringify({
          mode,
          external_model: externalModel.trim() || undefined,
          external_api_key: apiKey.trim(),
          ollama_url: ollamaUrl.trim() || undefined,
        }),
      });
      setStatus(st);
      notify(
        tr(
          "Setze Obsidian-Generierung ab Checkpoint fort!",
          "Resuming Obsidian generation from checkpoint!"
        ),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const hasActiveFilter = Boolean(
    filterText.trim() || filterFolder || filterType || filterStatus || filterLang || filterTag
  );

  const visibleNotes = notes.filter((n) => {
    if (filterFolder && n.folder !== filterFolder && n.top_folder !== filterFolder) return false;
    if (filterType && (n.type || "") !== filterType) return false;
    if (filterStatus && (n.status || "") !== filterStatus && (n.obsidian_status || "") !== filterStatus) return false;
    if (filterLang && (n.language || "") !== filterLang) return false;
    if (filterTag && !(n.tags || []).some((t) => t.toLowerCase() === filterTag.toLowerCase())) return false;
    if (filterText.trim()) {
      const hay = `${n.rel_path} ${n.title || ""} ${n.type || ""} ${n.status || ""} ${(n.tags || []).join(" ")} ${(n.aliases || []).join(" ")}`.toLowerCase();
      const tokens = filterText.trim().toLowerCase().split(/\s+/);
      if (!tokens.every((tok) => hay.includes(tok))) return false;
    }
    return true;
  });

  const resetFilters = () => {
    setFilterText("");
    setFilterFolder("");
    setFilterType("");
    setFilterStatus("");
    setFilterLang("");
    setFilterTag("");
  };

  const running = status?.status === "running";
  const pct =
    status && status.total_notes
      ? Math.round(((status.processed_notes || 0) / status.total_notes) * 100)
      : 0;

  return (
    <div className="grid-2">
      {/* Left: Vault Scan & Note Selection */}
      <div className="card">
        <div className="card-header">
          <div>
            <h3>{tr("1. Obsidian OKF Vault & Notizen", "1. Obsidian OKF Vault & Notes")}</h3>
            <div className="muted">
              {selected.length} {tr("ausgewählt", "selected")} · {visibleNotes.length} / {notes.length}{" "}
              {tr("gefiltert", "filtered")}
            </div>
          </div>
          <div className="row" style={{ gap: 4 }}>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setSelected(visibleNotes.map((n) => n.rel_path))}
              title={tr(
                "Alle aktuell gefilterten Notizen auswählen",
                "Select all currently filtered notes"
              )}
            >
              {tr("Alle", "All")} ({visibleNotes.length})
            </button>
            <button type="button" className="btn btn-sm" onClick={() => setSelected([])}>
              {tr("Keine", "None")}
            </button>
            {hasActiveFilter ? (
              <button type="button" className="btn btn-sm btn-danger" onClick={resetFilters}>
                ✕ {tr("Filter", "Filters")}
              </button>
            ) : null}
          </div>
        </div>

        <div className="row" style={{ alignItems: "flex-end" }}>
          <div className="field grow">
            <label>{tr("Obsidian Vault Ordner", "Obsidian Vault Folder")}</label>
            <input
              type="text"
              value={vaultPath}
              onChange={(e) => setVaultPath(e.target.value)}
              placeholder={tr(
                "z. B. C:\\Users\\Name\\Documents\\ObsidianVault",
                "e.g. C:\\Users\\Name\\Documents\\ObsidianVault"
              )}
            />
          </div>
          <button type="button" className="btn" onClick={pickVault}>
            <FolderOpen size={14} color="#fbbf24" />
          </button>
          <button type="button" className="btn btn-primary" disabled={scanning} onClick={handleScan}>
            <RefreshCw size={14} />{" "}
            {scanning ? tr("Scanne...", "Scanning...") : tr("Vault scannen", "Scan Vault")}
          </button>
        </div>

        <div style={{ position: "relative" }}>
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
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder={tr(
              "Notizen filtern (mehrere Wörter = UND · Pfad, Titel, Tags, Aliases)...",
              "Filter notes (multiple words = AND · path, title, tags, aliases)..."
            )}
          />
        </div>

        {/* Multi-Facet Filter Bar (Folder, OKF Type, Status, Language) */}
        <div className="grid-2" style={{ gap: 8 }}>
          <select value={filterFolder} onChange={(e) => setFilterFolder(e.target.value)}>
            <option value="">
              📁 {tr("Alle Ordner", "All Folders")} ({facets.folders.length})
            </option>
            {facets.folders.map((f) => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
          <select value={filterType} onChange={(e) => setFilterType(e.target.value)}>
            <option value="">
              🏷️ {tr("Alle OKF-Typen", "All OKF Types")} ({facets.types.length})
            </option>
            {facets.types.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
          <select value={filterStatus} onChange={(e) => setFilterStatus(e.target.value)}>
            <option value="">
              ✅ {tr("Alle Status", "All Statuses")} ({facets.statuses.length})
            </option>
            {facets.statuses.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
          <select value={filterLang} onChange={(e) => setFilterLang(e.target.value)}>
            <option value="">
              🌐 {tr("Alle Sprachen", "All Languages")} ({facets.languages.length})
            </option>
            {facets.languages.map((l) => (
              <option key={l} value={l}>{l.toUpperCase()}</option>
            ))}
          </select>
        </div>

        {/* Clickable Top Tag Pills */}
        {facets.top_tags.length > 0 ? (
          <div className="pill-bar">
            {facets.top_tags.slice(0, 14).map((t) => (
              <button
                key={t.tag}
                type="button"
                className={`pill ${filterTag === t.tag ? "active" : ""}`}
                onClick={() => setFilterTag(filterTag === t.tag ? "" : t.tag)}
              >
                #{t.tag}{t.count ? ` (${t.count})` : ""}
              </button>
            ))}
          </div>
        ) : null}

        <div
          style={{
            maxHeight: 420,
            overflowY: "auto",
            display: "flex",
            flexDirection: "column",
            gap: 5,
            border: "1px solid var(--border)",
            borderRadius: 10,
            padding: 8,
            background: "var(--bg-input)",
          }}
        >
          {visibleNotes.length === 0 ? (
            <div className="muted" style={{ textAlign: "center", padding: 30 }}>
              {tr(
                "Noch keine Notizen geladen – klicke auf „Vault scannen“.",
                'No notes loaded yet — click "Scan Vault".'
              )}
            </div>
          ) : (
            visibleNotes.slice(0, 300).map((n) => {
              const isSel = selected.includes(n.rel_path);
              const fullPath = vaultPath.replace(/[\\/]+$/, "") + "\\" + n.rel_path.replace(/\//g, "\\");
              return (
                <div
                  key={n.rel_path}
                  className="row"
                  style={{
                    padding: "5px 7px",
                    borderRadius: 7,
                    background: isSel ? "rgba(99,102,241,0.12)" : "transparent",
                    justifyContent: "space-between",
                    flexWrap: "nowrap",
                    gap: 6,
                  }}
                >
                  <label className="check-line" style={{ flex: 1, minWidth: 0 }}>
                    <input
                      type="checkbox"
                      checked={isSel}
                      onChange={() =>
                        setSelected((prev) =>
                          prev.includes(n.rel_path)
                            ? prev.filter((x) => x !== n.rel_path)
                            : [...prev, n.rel_path]
                        )
                      }
                    />
                    <div style={{ minWidth: 0, flex: 1 }}>
                      <div style={{ fontSize: 12.5, fontWeight: 500, wordBreak: "break-word" }}>
                        {n.title || n.rel_path}
                      </div>
                      <div className="muted" style={{ fontSize: 11 }}>
                        {n.rel_path}
                        {n.type ? ` · ${n.type}` : ""}
                        {n.status ? ` · ${n.status}` : ""}
                        {n.language ? ` · ${n.language.toUpperCase()}` : ""}
                        {n.word_count ? ` · ${n.word_count} ${tr("Wörter", "words")}` : ""}
                      </div>
                    </div>
                  </label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    style={{ padding: "3px 7px", flexShrink: 0 }}
                    title={tr("Dokument lesen / Vorschau", "Read / preview document")}
                    onClick={() => setPreviewPath(fullPath)}
                  >
                    <Eye size={13} />
                  </button>
                </div>
              );
            })
          )}
          {visibleNotes.length > 300 ? (
            <div className="muted" style={{ textAlign: "center", fontSize: 11.5 }}>
              {tr(
                `… und ${visibleNotes.length - 300} weitere Notizen (Filter nutzen zum Eingrenzen)`,
                `… and ${visibleNotes.length - 300} more notes (use filters to narrow down)`
              )}
            </div>
          ) : null}
        </div>
      </div>

      {/* Right: OKF Generator Settings */}
      <div className="card">
        <div className="card-header">
          <h3>2. OKF → JSONL Generator</h3>
        </div>

        <div className="row">
          <div className="field grow">
            <label>{tr("Ziel-Dateiname (in trainingsdaten/)", "Target filename (in trainingsdaten/)")}</label>
            <input
              type="text"
              value={datasetName}
              onChange={(e) => setDatasetName(e.target.value)}
            />
          </div>
          <label className="chip-check" style={{ marginTop: 18 }}>
            <input
              type="checkbox"
              checked={append}
              onChange={(e) => setAppend(e.target.checked)}
            />
            {tr("Anhängen", "Append")}
          </label>
        </div>

        <div className="field">
          <label>{tr("Generierungs-Modus", "Generation Mode")}</label>
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="structure">
              {tr(
                "⚡ Struktur-Parser (OKF-Überschriften & Fakten · kostenlos & blitzschnell)",
                "⚡ Structure Parser (OKF headings & facts · free & instant)"
              )}
            </option>
            <option value="ollama">{tr("🦙 Ollama-Server (lokal / LAN)", "🦙 Ollama Server (local / LAN)")}</option>
            <option value="lm_studio">🖥️ LM Studio Server (Port 1234)</option>
            <option value="claude_cli">🤖 Claude Code CLI</option>
            <option value="chatgpt">💬 ChatGPT / OpenAI</option>
            <option value="antigravity">✨ Gemini / Antigravity</option>
            <option value="llm">{tr("🔥 Lokales HuggingFace LLM (GPU)", "🔥 Local HuggingFace LLM (GPU)")}</option>
          </select>
        </div>

        {mode !== "structure" ? (
          <>
            <div className="row">
              <div className="field grow">
                <label>{tr("Modell-ID", "Model ID")}</label>
                <input
                  type="text"
                  value={externalModel}
                  onChange={(e) => setExternalModel(e.target.value)}
                  placeholder={tr("z. B. qwen3:14b / gemini-4-carbon", "e.g. qwen3:14b / gemini-4-carbon")}
                />
              </div>
              {mode === "ollama" || mode === "lm_studio" ? (
                <div className="field grow">
                  <label>{tr("Server-URL", "Server URL")}</label>
                  <input
                    type="text"
                    value={ollamaUrl}
                    onChange={(e) => setOllamaUrl(e.target.value)}
                  />
                </div>
              ) : (
                <div className="field grow">
                  <label>{tr("API-Key (optional)", "API Key (optional)")}</label>
                  <input
                    type="password"
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="sk-... / AIza..."
                  />
                </div>
              )}
            </div>
          </>
        ) : null}

        <div className="row">
          <div className="field grow">
            <label>{tr("Zielsprache", "Target Language")}</label>
            <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
              <option value="auto">{tr("Originalsprache der Notiz", "Original language of the note")}</option>
              <option value="de">{tr("Deutsch", "German")}</option>
              <option value="en">{tr("Englisch", "English")}</option>
            </select>
          </div>
          <div className="field" style={{ width: 140 }}>
            <label>{tr("Paare je Notiz", "Pairs per Note")}</label>
            <input
              type="number"
              min={1}
              max={20}
              value={pairsPerNote}
              onChange={(e) => setPairsPerNote(Number(e.target.value) || 4)}
            />
          </div>
        </div>

        <div className="field">
          <label>{tr("Optionaler System-Prompt", "Optional System Prompt")}</label>
          <textarea
            rows={2}
            value={systemPrompt}
            onChange={(e) => setSystemPrompt(e.target.value)}
            placeholder={tr(
              "Du bist ein Fachexperte und antwortest präzise auf Basis der Wissensdatenbank.",
              "You are a domain expert and answer precisely based on the knowledge base."
            )}
          />
        </div>

        {status?.checkpoint?.remaining_rel_paths?.length && !running ? (
          <div
            className="card"
            style={{
              background: "rgba(245,158,11,0.09)",
              borderColor: "rgba(245,158,11,0.4)",
              padding: 10,
            }}
          >
            <div className="row" style={{ justifyContent: "space-between" }}>
              <strong>{tr("⏸️ Gespeicherter Obsidian-Stand", "⏸️ Saved Obsidian Checkpoint")}</strong>
              <button
                type="button"
                className="btn btn-sm btn-danger"
                onClick={() => apiFetch("/api/obsidian/checkpoint", { method: "DELETE" })}
              >
                <Trash2 size={12} />
              </button>
            </div>
            <div className="muted">
              {tr(
                `Noch ${status.checkpoint.remaining_rel_paths.length}/${status.checkpoint.total_count} Notizen offen für ${status.checkpoint.dataset_name} (${status.checkpoint.saved_at}).`,
                `${status.checkpoint.remaining_rel_paths.length}/${status.checkpoint.total_count} notes remaining for ${status.checkpoint.dataset_name} (${status.checkpoint.saved_at}).`
              )}
            </div>
            <button type="button" className="btn btn-sm btn-primary" onClick={handleResume}>
              <Play size={12} /> {tr("Ab Checkpoint fortsetzen", "Resume from Checkpoint")}
            </button>
          </div>
        ) : null}

        <div className="row">
          <button
            type="button"
            className="btn btn-primary grow"
            disabled={running}
            onClick={handleGenerate}
          >
            <Play size={14} />{" "}
            {tr(
              "Trainingsdaten aus Obsidian OKF erzeugen",
              "Generate Training Data from Obsidian OKF"
            )}
          </button>
          {running ? (
            <button
              type="button"
              className="btn btn-danger"
              onClick={() => apiFetch("/api/obsidian/stop", { method: "POST" })}
            >
              <Square size={14} /> {tr("Stopp", "Stop")}
            </button>
          ) : null}
        </div>

        {status && (running || (status.logs?.length ?? 0) > 0) ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <span className="muted">
                {status.message || status.status} ({status.generated_pairs || 0} {tr("Paare", "pairs")})
              </span>
              <span className="badge accent">{pct}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${pct}%` }} />
            </div>
            <div className="console-box">{(status.logs || []).slice(-18).join("\n")}</div>
          </div>
        ) : null}
      </div>
      <DocPreviewModal filePath={previewPath} onClose={() => setPreviewPath(null)} />
    </div>
  );
};
