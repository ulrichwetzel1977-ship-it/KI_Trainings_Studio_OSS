import React, { useEffect, useState } from "react";
import {
  Eye,
  FileSearch,
  FolderSearch,
  Play,
  Plus,
  Save,
  Sparkles,
  Square,
  Trash2,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  ScanDocsResponse,
  TaskMixItem,
  TaskTypeItem,
  TopicMixesResponse,
  TopicResearchStatus,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { DocPreviewModal } from "../components/DocPreviewModal";
import { PageHelpButton } from "../components/HelpSystem";
import { ObsidianPanel } from "../components/ObsidianPanel";
import { useI18n } from "../i18n/I18nProvider";

export const SourcesPage: React.FC<{ onDatasetsChanged: () => void }> = ({
  onDatasetsChanged,
}) => {
  const { notify } = useToast();
  const { t, tr } = useI18n();
  const CAT_LABELS: Record<string, string> = {
    fach: tr("📚 Fachthemen & Recherche", "📚 Domain Topics & Research"),
    docs: tr("📄 Eigene Dokumente & Wissensbasis", "📄 Local Documents & Knowledge Base"),
    software: tr("💻 Software, IT & SAP", "💻 Software, IT & SAP"),
    custom: tr("✨ Eigene Aufgabentypen", "✨ Custom Task Types"),
  };
  const [sourceSubTab, setSourceSubTab] = useState<"obsidian" | "topic">("obsidian");
  const [topic, setTopic] = useState("");
  const [goal, setGoal] = useState("");
  const [subtopicNum, setSubtopicNum] = useState(10);
  const [webResearch, setWebResearch] = useState(true);
  const [useLocalDocs, setUseLocalDocs] = useState(false);
  const [docsPath, setDocsPath] = useState("");
  const [docScan, setDocScan] = useState<ScanDocsResponse | null>(null);
  const [previewDocPath, setPreviewDocPath] = useState<string | null>(null);
  const [subtopicsText, setSubtopicsText] = useState("");
  const [planning, setPlanning] = useState(false);

  const [datasetName, setDatasetName] = useState("themen_trainingsdaten.jsonl");
  const [append, setAppend] = useState(true);
  const [mode, setMode] = useState("ollama");
  const [ollamaUrl, setOllamaUrl] = useState("http://localhost:11434");
  const [externalModel, setExternalModel] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [targetLang, setTargetLang] = useState("de");
  const [pairsPerSub, setPairsPerSub] = useState(8);
  const [systemPrompt, setSystemPrompt] = useState("");
  const [customInstr, setCustomInstr] = useState("");

  const [mixes, setMixes] = useState<TaskMixItem[]>([]);
  const [taskTypes, setTaskTypes] = useState<TaskTypeItem[]>([]);
  const [selectedMixId, setSelectedMixId] = useState("fachthemen_experte");
  const [activeTasks, setActiveTasks] = useState<string[]>([
    "fachantwort",
    "fach_recherche",
    "fallstudie_praxis",
  ]);

  // Inline creators
  const [showSaveMix, setShowSaveMix] = useState(false);
  const [newMixName, setNewMixName] = useState("");
  const [newMixDesc, setNewMixDesc] = useState("");
  const [showAddType, setShowAddType] = useState(false);
  const [newTypeLabel, setNewTypeLabel] = useState("");
  const [newTypePrompt, setNewTypePrompt] = useState("");

  const [status, setStatus] = useState<TopicResearchStatus | null>(null);

  const loadMixes = async (selectId?: string) => {
    try {
      const res = await apiFetch<TopicMixesResponse>("/api/topic-research/mixes");
      setMixes(res.mixes || []);
      setTaskTypes(res.task_types || []);
      const targetId = selectId || selectedMixId;
      const found = (res.mixes || []).find((m) => m.id === targetId);
      if (found) {
        setSelectedMixId(found.id);
        setActiveTasks(found.task_types || []);
        if (!systemPrompt && found.default_system_prompt) {
          setSystemPrompt(found.default_system_prompt);
        }
      }
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadMixes();
    const poll = async () => {
      try {
        const st = await apiFetch<TopicResearchStatus>("/api/topic-research/status");
        setStatus(st);
      } catch {
        // ignore
      }
    };
    poll();
    const t = window.setInterval(poll, 2000);
    return () => window.clearInterval(t);
  }, []);

  const applyMix = (id: string) => {
    setSelectedMixId(id);
    const m = mixes.find((x) => x.id === id);
    if (!m) return;
    setActiveTasks(m.task_types || []);
    if (m.default_system_prompt) setSystemPrompt(m.default_system_prompt);
    setCustomInstr(m.custom_instructions || "");
    if (m.id === "dokumente_wissen") setUseLocalDocs(true);
  };

  const toggleTask = (id: string) => {
    setActiveTasks((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleScanDocs = async () => {
    if (!docsPath.trim()) {
      notify(
        tr(
          "Bitte zuerst einen Ordner- oder Dateipfad eingeben.",
          "Please enter a folder or file path first."
        ),
        "error"
      );
      return;
    }
    try {
      const res = await apiFetch<ScanDocsResponse>("/api/topic-research/scan-docs", {
        method: "POST",
        body: JSON.stringify({ docs_path: docsPath.trim() }),
      });
      setDocScan(res);
      if (res.exists && res.count > 0) setUseLocalDocs(true);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleSaveMix = async () => {
    if (!newMixName.trim() || !activeTasks.length) {
      notify(
        tr(
          "Bitte Mix-Namen und mindestens einen Aufgabentyp wählen.",
          "Please enter a mix name and select at least one task type."
        ),
        "error"
      );
      return;
    }
    try {
      const res = await apiFetch<TopicMixesResponse & { mix: TaskMixItem }>(
        "/api/topic-research/mixes",
        {
          method: "POST",
          body: JSON.stringify({
            name: newMixName.trim(),
            description: newMixDesc.trim(),
            task_types: activeTasks,
            default_system_prompt: systemPrompt.trim(),
            custom_instructions: customInstr.trim(),
          }),
        }
      );
      setMixes(res.mixes);
      setTaskTypes(res.task_types);
      setSelectedMixId(res.mix.id);
      setShowSaveMix(false);
      setNewMixName("");
      setNewMixDesc("");
      notify(
        tr(`Eigener Mix „${res.mix.name}“ gespeichert!`, `Custom mix "${res.mix.name}" saved!`),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleDeleteMix = async () => {
    const cur = mixes.find((m) => m.id === selectedMixId);
    if (!cur || cur.builtin) return;
    try {
      const res = await apiFetch<TopicMixesResponse>(
        `/api/topic-research/mixes/${encodeURIComponent(cur.id)}`,
        { method: "DELETE" }
      );
      setMixes(res.mixes);
      setTaskTypes(res.task_types);
      applyMix("fachthemen_experte");
      notify(tr("Eigener Mix gelöscht.", "Custom mix deleted."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleAddTaskType = async () => {
    if (!newTypeLabel.trim()) {
      notify(
        tr(
          "Bitte einen Namen für den Aufgabentyp angeben.",
          "Please enter a name for the task type."
        ),
        "error"
      );
      return;
    }
    try {
      const res = await apiFetch<TopicMixesResponse & { task_type: TaskTypeItem }>(
        "/api/topic-research/task-types",
        {
          method: "POST",
          body: JSON.stringify({
            label: newTypeLabel.trim(),
            prompt: newTypePrompt.trim(),
            category: "custom",
          }),
        }
      );
      setMixes(res.mixes);
      setTaskTypes(res.task_types);
      setActiveTasks((prev) => [...prev, res.task_type.id]);
      setShowAddType(false);
      setNewTypeLabel("");
      setNewTypePrompt("");
      notify(
        tr(
          `Aufgabentyp „${res.task_type.label}“ angelegt!`,
          `Task type "${res.task_type.label}" created!`
        ),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const parseSubtopics = () =>
    subtopicsText
      .split("\n")
      .map((l) => l.trim())
      .filter(Boolean)
      .map((line) => {
        const [t, ...rest] = line.split("|");
        return { title: t.trim(), focus: rest.join("|").trim() };
      })
      .filter((x) => x.title);

  const handlePlan = async () => {
    if (!topic.trim()) {
      notify(
        tr("Bitte zuerst ein Hauptthema eingeben.", "Please enter a main topic first."),
        "error"
      );
      return;
    }
    setPlanning(true);
    try {
      const res = await apiFetch<{
        subtopics: { title: string; focus: string }[];
        web_sources?: number;
        doc_sources?: number;
      }>("/api/topic-research/plan", {
        method: "POST",
        body: JSON.stringify({
          topic: topic.trim(),
          goal: goal.trim(),
          subtopic_count: subtopicNum,
          mode,
          target_language: targetLang,
          use_web_research: webResearch,
          use_local_docs: useLocalDocs,
          docs_path: docsPath.trim(),
          external_api_key: apiKey.trim(),
          external_model: externalModel.trim(),
          ollama_url: ollamaUrl.trim(),
        }),
      });
      setSubtopicsText(
        (res.subtopics || [])
          .map((s) => (s.focus ? `${s.title} | ${s.focus}` : s.title))
          .join("\n")
      );
      notify(
        tr(
          `Lehrplan mit ${res.subtopics.length} Unterthemen erstellt (${res.web_sources || 0} Web · ${res.doc_sources || 0} Dok-Auszüge).`,
          `Curriculum created with ${res.subtopics.length} subtopics (${res.web_sources || 0} web · ${res.doc_sources || 0} doc excerpts).`
        ),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setPlanning(false);
    }
  };

  const handleGenerate = async () => {
    const subs = parseSubtopics();
    if (!topic.trim() || !subs.length) {
      notify(
        tr(
          "Bitte Thema und mindestens ein Unterthema angeben.",
          "Please enter a topic and at least one subtopic."
        ),
        "error"
      );
      return;
    }
    try {
      const st = await apiFetch<TopicResearchStatus>("/api/topic-research/generate", {
        method: "POST",
        body: JSON.stringify({
          topic: topic.trim(),
          goal: goal.trim(),
          subtopics: subs,
          dataset_name: datasetName.trim() || "themen_trainingsdaten.jsonl",
          mode,
          pairs_per_subtopic: pairsPerSub,
          append,
          target_language: targetLang,
          task_types: activeTasks,
          use_web_research: webResearch,
          use_local_docs: useLocalDocs,
          docs_path: docsPath.trim(),
          custom_mix_instructions: customInstr.trim(),
          system_prompt: systemPrompt.trim(),
          external_api_key: apiKey.trim(),
          external_model: externalModel.trim(),
          ollama_url: ollamaUrl.trim(),
        }),
      });
      setStatus(st);
      notify(tr("KI-Themen-Recherche gestartet!", "AI topic research started!"), "success");
      onDatasetsChanged();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleStop = async () => {
    await apiFetch("/api/topic-research/stop", { method: "POST" });
    notify(tr("Abbruch angefordert.", "Cancellation requested."), "info");
  };

  const curMix = mixes.find((m) => m.id === selectedMixId);
  const running = status?.status === "running";
  const pct =
    status && status.total_subtopics > 0
      ? Math.round((status.processed_subtopics / status.total_subtopics) * 100)
      : 0;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>{t("sources.title")}</h1>
          <p className="subtitle">{t("sources.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="sources" />
          {sourceSubTab === "topic" ? (
            <span className="badge accent">
              {parseSubtopics().length} {tr("Unterthemen", "subtopics")}
            </span>
          ) : null}
        </div>
      </div>

      <div className="subtabs">
        <button
          type="button"
          className={`subtab ${sourceSubTab === "obsidian" ? "active" : ""}`}
          onClick={() => setSourceSubTab("obsidian")}
        >
          📚 Obsidian OKF
        </button>
        <button
          type="button"
          className={`subtab ${sourceSubTab === "topic" ? "active" : ""}`}
          onClick={() => setSourceSubTab("topic")}
        >
          {tr("🌐 KI-Themen-Recherche", "🌐 AI Topic Research")}
        </button>
      </div>

      {sourceSubTab === "obsidian" ? (
        <ObsidianPanel onDatasetsChanged={onDatasetsChanged} />
      ) : (
      <div className="grid-2">
        {/* Left: Topic, Local Docs & Curriculum */}
        <div className="card">
          <div className="card-header">
            <h3>{tr("1. Thema, Eigene Dokumente & Lehrplan", "1. Topic, Local Documents & Curriculum")}</h3>
          </div>

          <div className="field">
            <label>{tr("Hauptthema", "Main Topic")}</label>
            <input
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder={tr(
                "z. B. Arbeitsrecht, Photovoltaik, eigene Handbücher oder SAP S/4HANA",
                "e.g. Labor law, photovoltaics, internal manuals, or SAP S/4HANA"
              )}
            />
          </div>

          <div className="field">
            <label>{tr("Ziel & Qualitätsanforderungen", "Goal & Quality Requirements")}</label>
            <textarea
              rows={3}
              value={goal}
              onChange={(e) => setGoal(e.target.value)}
              placeholder={tr(
                "z. B. Fundierte Fachantworten mit klaren Erklärungen, Praxisbeispielen, Checklisten und Quellenbezug.",
                "e.g. Well-founded expert answers with clear explanations, practical examples, checklists, and citations."
              )}
            />
          </div>

          <div className="row">
            <div className="field" style={{ width: 150 }}>
              <label>{tr("Unterthemen", "Subtopics")}</label>
              <input
                type="number"
                min={3}
                max={40}
                value={subtopicNum}
                onChange={(e) => setSubtopicNum(Number(e.target.value) || 10)}
              />
            </div>
            <label className="chip-check" style={{ marginTop: 18 }}>
              <input
                type="checkbox"
                checked={webResearch}
                onChange={(e) => setWebResearch(e.target.checked)}
              />
              {tr("🌐 Web-Recherche einbeziehen", "🌐 Include web research")}
            </label>
          </div>

          {/* Local Documents */}
          <div
            className="card"
            style={{
              background: "rgba(99,102,241,0.07)",
              borderColor: "rgba(99,102,241,0.28)",
              padding: 12,
            }}
          >
            <label style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={useLocalDocs}
                onChange={(e) => setUseLocalDocs(e.target.checked)}
              />
              <FileSearch size={15} />
              {tr(
                "Eigene Dokumente durchsuchen (MD, TXT, DOCX, PDF, CSV, JSON)",
                "Search local documents (MD, TXT, DOCX, PDF, CSV, JSON)"
              )}
            </label>
            <div className="row">
              <input
                type="text"
                className="grow"
                value={docsPath}
                onChange={(e) => setDocsPath(e.target.value)}
                placeholder={tr("z. B. E:\\Dokumente\\Fachwissen", "e.g. E:\\Documents\\Knowledge")}
              />
              <button type="button" className="btn btn-sm" onClick={handleScanDocs}>
                <FolderSearch size={14} /> {tr("Prüfen", "Scan")}
              </button>
            </div>
            {docScan ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="muted">
                  {docScan.exists
                    ? tr(
                        `✅ ${docScan.count} lesbare Dokumente gefunden (${Object.entries(docScan.by_ext)
                          .map(([k, v]) => `${v}× ${k}`)
                          .join(", ")}) – zum Lesen anklicken:`,
                        `✅ ${docScan.count} readable documents found (${Object.entries(docScan.by_ext)
                          .map(([k, v]) => `${v}× ${k}`)
                          .join(", ")}) — click to read:`
                      )
                    : tr("⚠️ Pfad nicht gefunden.", "⚠️ Path not found.")}
                </div>
                {docScan.exists && docScan.files && docScan.files.length > 0 ? (
                  <div
                    className="chip-grid"
                    style={{ maxHeight: 130, overflowY: "auto", paddingTop: 2 }}
                  >
                    {docScan.files.map((f) => (
                      <button
                        key={f.path}
                        type="button"
                        className="chip-check"
                        onClick={() => setPreviewDocPath(f.path)}
                        title={tr(
                          `${f.path} (${f.size_kb} KB) – Klicken zum Lesen`,
                          `${f.path} (${f.size_kb} KB) — Click to read`
                        )}
                      >
                        <Eye size={12} color="#818cf8" />
                        <span>{f.name}</span>
                      </button>
                    ))}
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>

          <button
            type="button"
            className="btn btn-primary"
            disabled={planning}
            onClick={handlePlan}
          >
            <Sparkles size={15} />
            {planning
              ? tr("Plane Lehrplan...", "Planning curriculum...")
              : tr("Lehrplan per KI planen", "Plan Curriculum with AI")}
          </button>

          <div className="field">
            <label>
              {tr(
                "Unterthemen (1 pro Zeile · Format: Titel | Fokus)",
                "Subtopics (1 per line · Format: Title | Focus)"
              )}
            </label>
            <textarea
              rows={9}
              value={subtopicsText}
              onChange={(e) => setSubtopicsText(e.target.value)}
              placeholder={tr(
                "Grundlagen & Begriffe | Definitionen, Kernprinzipien, Abgrenzung\nPraxisfälle & Checklisten | Konkrete Szenarien, typische Fehler",
                "Fundamentals & Terms | Definitions, core principles, scope\nCase Studies & Checklists | Concrete scenarios, common mistakes"
              )}
            />
          </div>
        </div>

        {/* Right: Provider & Task Mixes */}
        <div className="card">
          <div className="card-header">
            <h3>{tr("2. KI-Anbieter & Aufgabenmix", "2. AI Provider & Task Mix")}</h3>
          </div>

          <div className="row">
            <div className="field grow">
              <label>{tr("Ziel-Dateiname", "Target Filename")}</label>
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

          <div className="row">
            <div className="field grow">
              <label>{tr("KI-Anbieter", "AI Provider")}</label>
              <select value={mode} onChange={(e) => setMode(e.target.value)}>
                <option value="ollama">{tr("Ollama (lokal / LAN)", "Ollama (local / LAN)")}</option>
                <option value="lm_studio">LM Studio (Port 1234)</option>
                <option value="claude_cli">Claude Code CLI</option>
                <option value="chatgpt">ChatGPT / OpenAI</option>
                <option value="antigravity">Gemini / Antigravity</option>
              </select>
            </div>
            <div className="field grow">
              <label>{tr("Modell-ID", "Model ID")}</label>
              <input
                type="text"
                value={externalModel}
                onChange={(e) => setExternalModel(e.target.value)}
                placeholder={tr("z. B. qwen3:14b / gemini-4-carbon", "e.g. qwen3:14b / gemini-4-carbon")}
              />
            </div>
          </div>

          {mode === "ollama" || mode === "lm_studio" ? (
            <div className="field">
              <label>{tr("Server-URL", "Server URL")}</label>
              <input
                type="text"
                value={ollamaUrl}
                onChange={(e) => setOllamaUrl(e.target.value)}
              />
            </div>
          ) : (
            <div className="field">
              <label>
                {tr(
                  "API-Key (optional falls CLI angemeldet)",
                  "API Key (optional if CLI is signed in)"
                )}
              </label>
              <input
                type="password"
                value={apiKey}
                onChange={(e) => setApiKey(e.target.value)}
                placeholder="sk-... / AIza..."
              />
            </div>
          )}

          <div className="row">
            <div className="field grow">
              <label>{tr("Zielsprache", "Target Language")}</label>
              <select value={targetLang} onChange={(e) => setTargetLang(e.target.value)}>
                <option value="de">{tr("Komplett Deutsch", "German only")}</option>
                <option value="de_en_code">
                  {tr(
                    "Deutsch + Englisch (Fachbegriffe/Code)",
                    "German + English (technical terms/code)"
                  )}
                </option>
                <option value="en">{tr("Komplett Englisch", "English only")}</option>
              </select>
            </div>
            <div className="field" style={{ width: 130 }}>
              <label>{tr("Paare / Thema", "Pairs / Topic")}</label>
              <input
                type="number"
                min={1}
                max={25}
                value={pairsPerSub}
                onChange={(e) => setPairsPerSub(Number(e.target.value) || 8)}
              />
            </div>
          </div>

          {/* Mix Presets & Custom Mixes */}
          <div className="field">
            <div className="card-header">
              <label style={{ margin: 0 }}>{tr("Aufgabenmix-Profil", "Task Mix Profile")}</label>
              <div className="row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setShowSaveMix((v) => !v);
                    setShowAddType(false);
                  }}
                >
                  <Save size={13} /> {tr("Mix speichern", "Save Mix")}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setShowAddType((v) => !v);
                    setShowSaveMix(false);
                  }}
                >
                  <Plus size={13} /> {tr("Eigener Typ", "Custom Type")}
                </button>
                {curMix && !curMix.builtin ? (
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={handleDeleteMix}
                    title={tr("Eigenen Mix löschen", "Delete custom mix")}
                  >
                    <Trash2 size={13} />
                  </button>
                ) : null}
              </div>
            </div>
            <select
              value={selectedMixId}
              onChange={(e) => applyMix(e.target.value)}
            >
              {mixes.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.builtin ? m.name : `⭐ ${m.name}`}
                </option>
              ))}
            </select>
            {curMix ? <div className="muted">{curMix.description}</div> : null}

            {showSaveMix ? (
              <div
                className="card"
                style={{
                  padding: 10,
                  marginTop: 6,
                  background: "rgba(16,185,129,0.08)",
                  borderColor: "rgba(16,185,129,0.35)",
                }}
              >
                <div className="row">
                  <input
                    type="text"
                    className="grow"
                    value={newMixName}
                    onChange={(e) => setNewMixName(e.target.value)}
                    placeholder={tr("Name des eigenen Mixes...", "Custom mix name...")}
                  />
                  <button type="button" className="btn btn-sm btn-success" onClick={handleSaveMix}>
                    {tr("Speichern", "Save")}
                  </button>
                </div>
                <input
                  type="text"
                  value={newMixDesc}
                  onChange={(e) => setNewMixDesc(e.target.value)}
                  placeholder={tr("Kurze Beschreibung (optional)", "Short description (optional)")}
                />
              </div>
            ) : null}

            {showAddType ? (
              <div
                className="card"
                style={{
                  padding: 10,
                  marginTop: 6,
                  background: "rgba(99,102,241,0.08)",
                  borderColor: "rgba(99,102,241,0.35)",
                }}
              >
                <div className="row">
                  <input
                    type="text"
                    className="grow"
                    value={newTypeLabel}
                    onChange={(e) => setNewTypeLabel(e.target.value)}
                    placeholder={tr(
                      "Neuer Aufgabentyp, z. B. Risiko- & Vertragsprüfung",
                      "New task type, e.g. Risk & Contract Review"
                    )}
                  />
                  <button type="button" className="btn btn-sm btn-primary" onClick={handleAddTaskType}>
                    {tr("Hinzufügen", "Add")}
                  </button>
                </div>
                <input
                  type="text"
                  value={newTypePrompt}
                  onChange={(e) => setNewTypePrompt(e.target.value)}
                  placeholder={tr("Prompt-Anweisung für die KI...", "Prompt instruction for the AI...")}
                />
              </div>
            ) : null}
          </div>

          {/* Categorized Task Types */}
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {(["fach", "docs", "software", "custom"] as const).map((cat) => {
              const items = taskTypes.filter((t) => t.category === cat);
              if (!items.length) return null;
              return (
                <div key={cat}>
                  <div className="muted" style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>
                    {CAT_LABELS[cat]}
                  </div>
                  <div className="chip-grid">
                    {items.map((t) => {
                      const sel = activeTasks.includes(t.id);
                      return (
                        <label
                          key={t.id}
                          className={`chip-check ${sel ? "selected" : ""}`}
                          title={t.prompt}
                        >
                          <input
                            type="checkbox"
                            checked={sel}
                            onChange={() => toggleTask(t.id)}
                          />
                          {t.label}
                        </label>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="field">
            <label>{tr("Zusätzliche Mix-Anweisung (optional)", "Additional Mix Instruction (optional)")}</label>
            <input
              type="text"
              value={customInstr}
              onChange={(e) => setCustomInstr(e.target.value)}
              placeholder={tr(
                "z. B. Jede Antwort mit Kurzfazit & Quellenangabe beenden",
                "e.g. End every answer with a brief summary & source citation"
              )}
            />
          </div>

          <div className="field">
            <label>{tr("System-Prompt", "System Prompt")}</label>
            <textarea
              rows={2}
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
            />
          </div>

          <div className="row">
            <button
              type="button"
              className="btn btn-primary grow"
              disabled={running}
              onClick={handleGenerate}
            >
              <Play size={15} />{" "}
              {tr("Trainingsdaten recherchieren & generieren", "Research & Generate Training Data")}
            </button>
            {running ? (
              <button type="button" className="btn btn-danger" onClick={handleStop}>
                <Square size={14} /> {tr("Stopp", "Stop")}
              </button>
            ) : null}
          </div>

          {status && (running || status.logs?.length > 0) ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <div className="row" style={{ justifyContent: "space-between" }}>
                <span className="muted">
                  {status.message || status.status} ({status.generated_pairs} {tr("Paare", "pairs")})
                </span>
                <span className="badge accent">{pct}%</span>
              </div>
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${pct}%` }} />
              </div>
              <div className="console-box">{(status.logs || []).join("\n")}</div>
            </div>
          ) : null}
        </div>
      </div>
      )}
      <DocPreviewModal filePath={previewDocPath} onClose={() => setPreviewDocPath(null)} />
    </div>
  );
};
