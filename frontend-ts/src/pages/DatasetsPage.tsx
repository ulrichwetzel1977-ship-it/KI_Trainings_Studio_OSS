import React, { useEffect, useState } from "react";
import {
  Combine,
  Edit3,
  Globe,
  Plus,
  RefreshCw,
  Save,
  Search,
  Square,
  Trash2,
  X,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  DatasetInfo,
  DatasetQueryResponse,
  DatasetRow,
  MergeDatasetsResponse,
  TranslateStatus,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { PageHelpButton } from "../components/HelpSystem";
import { useI18n } from "../i18n/I18nProvider";

interface DatasetsPageProps {
  datasets: DatasetInfo[];
  onRefresh: () => Promise<void>;
}

const LANG_OPTIONS = [
  { code: "de", de: "Deutsch (DE)", en: "German (DE)" },
  { code: "en", de: "Englisch (EN)", en: "English (EN)" },
  { code: "fr", de: "Französisch (FR)", en: "French (FR)" },
  { code: "es", de: "Spanisch (ES)", en: "Spanish (ES)" },
  { code: "it", de: "Italienisch (IT)", en: "Italian (IT)" },
];

export const DatasetsPage: React.FC<DatasetsPageProps> = ({
  datasets,
  onRefresh,
}) => {
  const { notify } = useToast();
  const { t, tr } = useI18n();
  const [selectedName, setSelectedName] = useState<string>("");
  const [queryText, setQueryText] = useState("");
  const [searchField, setSearchField] = useState("all");
  const [sortOrder, setSortOrder] = useState("id_asc");
  const [category, setCategory] = useState("");
  const [page, setPage] = useState(1);
  const [compact, setCompact] = useState(true);
  const [expandedId, setExpandedId] = useState<number | null>(null);
  const [result, setResult] = useState<DatasetQueryResponse | null>(null);
  const [loading, setLoading] = useState(false);

  // Entry Editor (Create & Edit)
  const [editorOpen, setEditorOpen] = useState(false);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [edSystem, setEdSystem] = useState("");
  const [edUser, setEdUser] = useState("");
  const [edAssistant, setEdAssistant] = useState("");
  const [savingEntry, setSavingEntry] = useState(false);

  // AI Translator Panel
  const [translatorOpen, setTranslatorOpen] = useState(false);
  const [trTargetName, setTrTargetName] = useState("uebersetzt.jsonl");
  const [trLangs, setTrLangs] = useState<string[]>(["en"]);
  const [trMode, setTrMode] = useState("ollama");
  const [trModel, setTrModel] = useState("");
  const [trOllamaUrl, setTrOllamaUrl] = useState("http://localhost:11434");
  const [trApiKey, setTrApiKey] = useState("");
  const [trStatus, setTrStatus] = useState<TranslateStatus | null>(null);

  // Merge state (directly in left file sidebar!)
  const [mergeSelected, setMergeSelected] = useState<string[]>([]);
  const [mergeTarget, setMergeTarget] = useState("kombi_lerndatei.jsonl");
  const [deduplicate, setDeduplicate] = useState(true);
  const [shuffle, setShuffle] = useState(true);
  const [keepMeta, setKeepMeta] = useState(true);
  const [merging, setMerging] = useState(false);

  useEffect(() => {
    if (!selectedName && datasets.length > 0) {
      setSelectedName(datasets[0].name);
    }
  }, [datasets, selectedName]);

  const loadQuery = async (
    name = selectedName,
    q = queryText,
    field = searchField,
    cat = category,
    sort = sortOrder,
    p = page
  ) => {
    if (!name) return;
    setLoading(true);
    try {
      const qs = new URLSearchParams({
        q,
        field,
        category: cat,
        subtag: "",
        sort,
        page: String(p),
        page_size: "25",
      });
      const res = await apiFetch<DatasetQueryResponse>(
        `/api/datasets/${encodeURIComponent(name)}/query?${qs.toString()}`
      );
      setResult(res);
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const t = window.setTimeout(() => {
      if (selectedName)
        loadQuery(selectedName, queryText, searchField, category, sortOrder, page);
    }, 150);
    return () => window.clearTimeout(t);
  }, [selectedName, queryText, searchField, category, sortOrder, page]);

  // Poll translator status when open or running
  useEffect(() => {
    if (!translatorOpen && trStatus?.status !== "running") return;
    const poll = async () => {
      try {
        const st = await apiFetch<TranslateStatus>("/api/translate/status");
        setTrStatus(st);
      } catch {
        // ignore
      }
    };
    poll();
    const t = window.setInterval(poll, 1800);
    return () => window.clearInterval(t);
  }, [translatorOpen, trStatus?.status]);

  const openNewEntry = () => {
    setEditingId(null);
    setEdSystem("");
    setEdUser("");
    setEdAssistant("");
    setEditorOpen(true);
  };

  const openEditEntry = (row: DatasetRow) => {
    setEditingId(row.id);
    setEdSystem(row.system || "");
    setEdUser(row.user || "");
    setEdAssistant(row.assistant || "");
    setEditorOpen(true);
  };

  const handleSaveEntry = async () => {
    if (!selectedName) {
      notify(tr("Bitte zuerst links einen Datensatz auswählen.", "Please select a dataset on the left first."), "error");
      return;
    }
    if (!edUser.trim() || !edAssistant.trim()) {
      notify(tr("Bitte Frage (User) und Antwort (Assistant) ausfüllen.", "Please fill in both Question (User) and Answer (Assistant)."), "error");
      return;
    }
    setSavingEntry(true);
    try {
      if (editingId === null) {
        await apiFetch(
          `/api/datasets/${encodeURIComponent(selectedName)}/entries`,
          {
            method: "POST",
            body: JSON.stringify({
              system: edSystem.trim(),
              user: edUser.trim(),
              assistant: edAssistant.trim(),
            }),
          }
        );
        notify(tr("Neuer Trainings-Eintrag hinzugefügt!", "New training entry added!"), "success");
      } else {
        await apiFetch(
          `/api/datasets/${encodeURIComponent(selectedName)}/entries/${editingId}`,
          {
            method: "PUT",
            body: JSON.stringify({
              system: edSystem.trim(),
              user: edUser.trim(),
              assistant: edAssistant.trim(),
            }),
          }
        );
        notify(tr(`Eintrag #${editingId + 1} aktualisiert!`, `Entry #${editingId + 1} updated!`), "success");
      }
      setEditorOpen(false);
      await loadQuery();
      await onRefresh();
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setSavingEntry(false);
    }
  };

  const handleStartTranslate = async () => {
    if (!selectedName || !trLangs.length) {
      notify(tr("Bitte Quell-Datensatz und mindestens eine Zielsprache wählen.", "Please select a source dataset and at least one target language."), "error");
      return;
    }
    try {
      const st = await apiFetch<TranslateStatus>(
        `/api/datasets/${encodeURIComponent(selectedName)}/translate`,
        {
          method: "POST",
          body: JSON.stringify({
            target_dataset: trTargetName.trim() || `${selectedName.replace(".jsonl", "")}_translated.jsonl`,
            target_languages: trLangs,
            mode: trMode,
            external_model: trModel.trim(),
            ollama_url: trOllamaUrl.trim(),
            external_api_key: trApiKey.trim(),
          }),
        }
      );
      setTrStatus(st);
      notify(tr("KI-Übersetzung gestartet!", "AI translation started!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const toggleMerge = (name: string) => {
    setMergeSelected((prev) =>
      prev.includes(name) ? prev.filter((x) => x !== name) : [...prev, name]
    );
  };

  const mergeTotalRows = datasets
    .filter((d) => mergeSelected.includes(d.name))
    .reduce((acc, d) => acc + (d.count || 0), 0);

  const handleMerge = async () => {
    if (!mergeSelected.length || !mergeTarget.trim()) {
      notify(tr("Bitte Dateien auswählen und Zielnamen angeben.", "Please select files and specify a target name."), "error");
      return;
    }
    setMerging(true);
    try {
      const res = await apiFetch<MergeDatasetsResponse>("/api/datasets/merge", {
        method: "POST",
        body: JSON.stringify({
          source_names: mergeSelected,
          target_name: mergeTarget.trim(),
          deduplicate,
          shuffle,
          keep_source_meta: keepMeta,
          overwrite: true,
        }),
      });
      notify(
        tr(
          `✅ ${res.written.toLocaleString("de-DE")} Einträge in „${res.name}“ kombiniert` +
            (res.duplicates_removed
              ? ` (${res.duplicates_removed} Duplikate entfernt)`
              : ""),
          `✅ Combined ${res.written.toLocaleString("en-US")} entries into "${res.name}"` +
            (res.duplicates_removed
              ? ` (${res.duplicates_removed} duplicates removed)`
              : "")
        ),
        "success"
      );
      setMergeSelected([]);
      await onRefresh();
      setSelectedName(res.name);
      setPage(1);
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setMerging(false);
    }
  };

  const handleDeleteEntry = async (entryId: number) => {
    if (!selectedName || !window.confirm(tr(`Eintrag #${entryId + 1} löschen?`, `Delete entry #${entryId + 1}?`))) return;
    try {
      await apiFetch(
        `/api/datasets/${encodeURIComponent(selectedName)}/entries/${entryId}`,
        { method: "DELETE" }
      );
      notify(tr("Eintrag gelöscht.", "Entry deleted."), "info");
      loadQuery();
      onRefresh();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const categories = result?.facets?.categories || result?.categories || [];
  const trRunning = trStatus?.status === "running";
  const trPct =
    trStatus && trStatus.total_tasks
      ? Math.round(((trStatus.completed_tasks || 0) / trStatus.total_tasks) * 100)
      : 0;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>{t("datasets.title")}</h1>
          <p className="subtitle">{t("datasets.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="datasets" />
          <button type="button" className="btn" onClick={() => onRefresh()}>
            <RefreshCw size={14} /> {t("common.refresh")}
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setTranslatorOpen((v) => !v);
              if (selectedName) {
                setTrTargetName(selectedName.replace(/\.jsonl$/i, "") + "_en.jsonl");
              }
            }}
          >
            <Globe size={14} /> {t("datasets.translate")}
          </button>
          <button type="button" className="btn btn-primary" onClick={openNewEntry}>
            <Plus size={14} /> {t("datasets.newEntry")}
          </button>
        </div>
      </div>

      {/* AI Translator Panel */}
      {translatorOpen ? (
        <div className="card" style={{ marginBottom: 16, borderColor: "rgba(99,102,241,0.45)" }}>
          <div className="card-header">
            <h3>🌐 {tr("Datensatz per KI übersetzen", "Translate Dataset via AI")} ({selectedName || "–"})</h3>
            <button type="button" className="btn btn-sm" onClick={() => setTranslatorOpen(false)}>
              <X size={13} /> {tr("Schließen", "Close")}
            </button>
          </div>
          <div className="row">
            <div className="field grow">
              <label>{tr("Ziel-Dateiname", "Target Filename")}</label>
              <input
                type="text"
                value={trTargetName}
                onChange={(e) => setTrTargetName(e.target.value)}
              />
            </div>
            <div className="field" style={{ width: 190 }}>
              <label>{tr("KI-Anbieter", "AI Provider")}</label>
              <select value={trMode} onChange={(e) => setTrMode(e.target.value)}>
                <option value="ollama">{tr("Ollama (lokal/LAN)", "Ollama (local/LAN)")}</option>
                <option value="lm_studio">LM Studio</option>
                <option value="claude_cli">Claude CLI</option>
                <option value="chatgpt">ChatGPT / OpenAI</option>
                <option value="antigravity">Gemini / Antigravity</option>
              </select>
            </div>
            <div className="field grow">
              <label>{tr("Modell-ID", "Model ID")}</label>
              <input
                type="text"
                value={trModel}
                onChange={(e) => setTrModel(e.target.value)}
                placeholder={tr("z. B. qwen3:14b", "e.g. qwen3:14b")}
              />
            </div>
          </div>
          <div className="row">
            {trMode === "ollama" || trMode === "lm_studio" ? (
              <div className="field grow">
                <label>{tr("Server-URL", "Server URL")}</label>
                <input
                  type="text"
                  value={trOllamaUrl}
                  onChange={(e) => setTrOllamaUrl(e.target.value)}
                />
              </div>
            ) : (
              <div className="field grow">
                <label>{tr("API-Key (optional)", "API Key (optional)")}</label>
                <input
                  type="password"
                  value={trApiKey}
                  onChange={(e) => setTrApiKey(e.target.value)}
                />
              </div>
            )}
            <div className="field grow">
              <label>{tr("Zielsprachen", "Target Languages")}</label>
              <div className="chip-grid">
                {LANG_OPTIONS.map((l) => {
                  const sel = trLangs.includes(l.code);
                  return (
                    <label key={l.code} className={`chip-check ${sel ? "selected" : ""}`}>
                      <input
                        type="checkbox"
                        checked={sel}
                        onChange={() =>
                          setTrLangs((prev) =>
                            prev.includes(l.code)
                              ? prev.filter((x) => x !== l.code)
                              : [...prev, l.code]
                          )
                        }
                      />
                      {tr(l.de, l.en)}
                    </label>
                  );
                })}
              </div>
            </div>
          </div>
          <div className="row">
            <button
              type="button"
              className="btn btn-primary"
              disabled={trRunning}
              onClick={handleStartTranslate}
            >
              🌐 {tr("Übersetzung starten", "Start Translation")}
            </button>
            {trRunning ? (
              <button
                type="button"
                className="btn btn-danger"
                onClick={() => apiFetch("/api/translate/stop", { method: "POST" })}
              >
                <Square size={13} /> {tr("Stopp", "Stop")}
              </button>
            ) : null}
            {trStatus && (trRunning || (trStatus.logs?.length ?? 0) > 0) ? (
              <span className="badge accent">
                {trStatus.status} · {trPct}% ({trStatus.written_entries || 0} {tr("geschrieben", "written")})
              </span>
            ) : null}
          </div>
        </div>
      ) : null}

      <div className="grid-datasets">
        {/* Left: Files + Direct Merge Box */}
        <div className="card">
          <div className="card-header">
            <h3>{tr("Dateien", "Files")} ({datasets.length})</h3>
            <div className="row" style={{ gap: 4 }}>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setMergeSelected(datasets.map((d) => d.name))}
              >
                {tr("Alle", "All")}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => setMergeSelected([])}
              >
                {tr("Keine", "None")}
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {datasets.map((d) => {
              const checked = mergeSelected.includes(d.name);
              const active = selectedName === d.name;
              return (
                <div
                  key={d.name}
                  className={`file-item ${active ? "active" : ""} ${checked ? "merge-selected" : ""}`}
                  onClick={() => {
                    setSelectedName(d.name);
                    setCategory("");
                    setPage(1);
                  }}
                >
                  <input
                    type="checkbox"
                    checked={checked}
                    style={{ marginTop: 3, accentColor: "#6366f1", cursor: "pointer" }}
                    onClick={(e) => e.stopPropagation()}
                    onChange={() => toggleMerge(d.name)}
                    title={tr("Zum Kombinieren markieren", "Select for merging")}
                  />
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div className="file-name">{d.name}</div>
                    <div className="file-meta">
                      {d.count.toLocaleString(tr("de-DE", "en-US"))} {tr("Paare", "pairs")} · {d.size_kb} KB
                    </div>
                  </div>
                </div>
              );
            })}
          </div>

          {mergeSelected.length === 0 ? (
            <div
              className="muted"
              style={{
                border: "1px dashed var(--border)",
                borderRadius: 9,
                padding: "9px 10px",
                fontSize: 12,
              }}
            >
              ☑️ {tr("Dateien oben anhaken, um sie direkt zu einer gemeinsamen Lerndatei zu kombinieren.", "Check files above to combine them directly into a single training dataset.")}
            </div>
          ) : (
            <div
              className="card"
              style={{
                background: "rgba(99,102,241,0.11)",
                borderColor: "rgba(99,102,241,0.48)",
                padding: 12,
              }}
            >
              <div className="card-header">
                <strong>🔀 {tr("Kombinieren", "Merge")}</strong>
                <span className="badge accent">
                  {mergeSelected.length} · {mergeTotalRows.toLocaleString(tr("de-DE", "en-US"))}
                </span>
              </div>
              <div className="field">
                <label>{tr("Name der neuen Lerndatei", "New Dataset Filename")}</label>
                <input
                  type="text"
                  value={mergeTarget}
                  onChange={(e) => setMergeTarget(e.target.value)}
                />
              </div>
              <label className="row" style={{ fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={deduplicate}
                  onChange={(e) => setDeduplicate(e.target.checked)}
                />
                {tr("Duplikate entfernen", "Remove duplicates")}
              </label>
              <label className="row" style={{ fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={shuffle}
                  onChange={(e) => setShuffle(e.target.checked)}
                />
                {tr("Mischen (Shuffle fürs Training)", "Shuffle (randomize for training)")}
              </label>
              <label className="row" style={{ fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={keepMeta}
                  onChange={(e) => setKeepMeta(e.target.checked)}
                />
                {tr("Quelldatei in Metadaten merken", "Keep source file in metadata")}
              </label>
              <button
                type="button"
                className="btn btn-primary"
                disabled={merging}
                onClick={handleMerge}
              >
                <Combine size={15} />
                {merging ? tr("Kombiniere...", "Merging...") : tr("Zu Lerndatei kombinieren", "Merge into Dataset")}
              </button>
            </div>
          )}
        </div>

        {/* Right: Inspector + Entry Editor */}
        <div className="card">
          <div className="card-header">
            <div>
              <h3>{selectedName || tr("Kein Datensatz gewählt", "No dataset selected")}</h3>
              {result ? (
                <div className="muted">
                  {(result.filtered || 0).toLocaleString(tr("de-DE", "en-US"))} /{" "}
                  {(result.total || 0).toLocaleString(tr("de-DE", "en-US"))}{" "}
                  {tr("Einträge", "entries")} · Ø{" "}
                  {result.avg_chars || 0} {tr("Zeichen", "chars")} · {result.query_ms} ms
                </div>
              ) : null}
            </div>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => setCompact((v) => !v)}
            >
              {compact ? tr("📖 Volltext", "📖 Full text") : tr("📋 Kompakt", "📋 Compact")}
            </button>
          </div>

          {/* Inline Create / Edit Entry Card */}
          {editorOpen ? (
            <div
              className="card"
              style={{
                background: "rgba(16,185,129,0.07)",
                borderColor: "rgba(16,185,129,0.45)",
                padding: 13,
              }}
            >
              <div className="card-header">
                <strong>
                  {editingId === null
                    ? tr(`➕ Neuen Eintrag in „${selectedName}“ anlegen`, `➕ Add new entry to "${selectedName}"`)
                    : tr(`✏️ Eintrag #${editingId + 1} bearbeiten`, `✏️ Edit entry #${editingId + 1}`)}
                </strong>
                <button type="button" className="btn btn-sm" onClick={() => setEditorOpen(false)}>
                  <X size={13} /> {tr("Abbrechen", "Cancel")}
                </button>
              </div>
              <div className="field">
                <label>{tr("System-Prompt (optional)", "System Prompt (optional)")}</label>
                <input
                  type="text"
                  value={edSystem}
                  onChange={(e) => setEdSystem(e.target.value)}
                  placeholder={tr("Optionaler Rollen-Prompt...", "Optional role prompt...")}
                />
              </div>
              <div className="field">
                <label>{tr("Frage / Aufgabe (User)", "Question / Task (User)")}</label>
                <textarea
                  rows={3}
                  value={edUser}
                  onChange={(e) => setEdUser(e.target.value)}
                  placeholder={tr("Frage oder Anweisung an die KI...", "Question or instruction for the AI...")}
                />
              </div>
              <div className="field">
                <label>{tr("Experten-Antwort (Assistant)", "Expert Answer (Assistant)")}</label>
                <textarea
                  rows={5}
                  value={edAssistant}
                  onChange={(e) => setEdAssistant(e.target.value)}
                  placeholder={tr("Gewünschte Ziel-Antwort für das Training...", "Desired target answer for training...")}
                />
              </div>
              <div className="row" style={{ justifyContent: "flex-end" }}>
                <button
                  type="button"
                  className="btn btn-success"
                  disabled={savingEntry}
                  onClick={handleSaveEntry}
                >
                  <Save size={14} /> {savingEntry ? tr("Speichere...", "Saving...") : tr("Eintrag speichern", "Save Entry")}
                </button>
              </div>
            </div>
          ) : null}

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
                value={queryText}
                onChange={(e) => {
                  setQueryText(e.target.value);
                  setPage(1);
                }}
                placeholder={tr("Suche (mehrere Wörter = UND, oder #123 für Sprung)...", "Search (multiple words = AND, or #123 to jump)...")}
              />
            </div>
            <select
              style={{ width: 155 }}
              value={searchField}
              onChange={(e) => {
                setSearchField(e.target.value);
                setPage(1);
              }}
            >
              <option value="all">{tr("Überall suchen", "Search everywhere")}</option>
              <option value="user">{tr("Nur Fragen", "Questions only")}</option>
              <option value="assistant">{tr("Nur Antworten", "Answers only")}</option>
              <option value="meta">{tr("Metadaten", "Metadata")}</option>
            </select>
            <select
              style={{ width: 165 }}
              value={sortOrder}
              onChange={(e) => {
                setSortOrder(e.target.value);
                setPage(1);
              }}
            >
              <option value="id_asc">{tr("Reihenfolge (#1 → #N)", "Order (#1 → #N)")}</option>
              <option value="id_desc">{tr("Neueste (#N → #1)", "Newest (#N → #1)")}</option>
              <option value="longest">{tr("Längste zuerst", "Longest first")}</option>
              <option value="shortest">{tr("Kürzeste zuerst", "Shortest first")}</option>
            </select>
          </div>

          {result && categories.length > 0 ? (
            <div className="pill-bar">
              <button
                type="button"
                className={`pill ${category === "" ? "active" : ""}`}
                onClick={() => {
                  setCategory("");
                  setPage(1);
                }}
              >
                {tr("Alle", "All")} ({(result.total || 0).toLocaleString(tr("de-DE", "en-US"))})
              </button>
              {categories.slice(0, 12).map((c) => (
                <button
                  key={c.name}
                  type="button"
                  className={`pill ${category === c.name ? "active" : ""}`}
                  onClick={() => {
                    setCategory(c.name);
                    setPage(1);
                  }}
                >
                  {c.name} ({(c.count || 0).toLocaleString(tr("de-DE", "en-US"))})
                </button>
              ))}
            </div>
          ) : null}

          {loading ? <div className="muted">{tr("Lade...", "Loading...")}</div> : null}

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {(result?.rows || []).map((row) => {
              const isOpen = !compact || expandedId === row.id;
              return (
                <div key={row.id} className="entry-card">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <div className="row" style={{ gap: 6 }}>
                      <span className="badge accent">#{row.id + 1}</span>
                      <span className="badge">{row.category}</span>
                      {row.subtag ? <span className="badge green">{row.subtag}</span> : null}
                      <span className="muted">
                        {(row.user_len + row.assistant_len).toLocaleString(tr("de-DE", "en-US"))} {tr("Z.", "ch.")}
                      </span>
                    </div>
                    <div className="row" style={{ gap: 6 }}>
                      {compact ? (
                        <button
                          type="button"
                          className="btn btn-sm"
                          onClick={() =>
                            setExpandedId(expandedId === row.id ? null : row.id)
                          }
                        >
                          {isOpen ? tr("Zuklappen", "Collapse") : tr("Volltext", "Full text")}
                        </button>
                      ) : null}
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() => openEditEntry(row)}
                        title={tr("Eintrag bearbeiten", "Edit entry")}
                      >
                        <Edit3 size={13} /> {tr("Bearbeiten", "Edit")}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        onClick={() => handleDeleteEntry(row.id)}
                        title={tr("Eintrag löschen", "Delete entry")}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                  <div style={{ fontWeight: 600 }}>
                    Q:{" "}
                    {isOpen
                      ? row.user
                      : row.user.slice(0, 200) + (row.user.length > 200 ? "…" : "")}
                  </div>
                  <div className="muted" style={{ whiteSpace: isOpen ? "pre-wrap" : "normal" }}>
                    {isOpen
                      ? row.assistant
                      : row.assistant.slice(0, 260) +
                        (row.assistant.length > 260 ? "…" : "")}
                  </div>
                </div>
              );
            })}
          </div>

          {result && result.total_pages > 1 ? (
            <div className="row" style={{ justifyContent: "space-between" }}>
              <button
                type="button"
                className="btn btn-sm"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
              >
                ← {tr("Zurück", "Previous")}
              </button>
              <span className="muted">
                {tr("Seite", "Page")} {result.page} / {result.total_pages}
              </span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={page >= result.total_pages}
                onClick={() => setPage((p) => Math.min(result.total_pages, p + 1))}
              >
                {tr("Weiter", "Next")} →
              </button>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};
