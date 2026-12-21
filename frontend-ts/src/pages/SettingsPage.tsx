import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
  FolderOpen,
  Play,
  Plus,
  RefreshCw,
  Save,
  Search,
  Server,
  Trash2,
  XCircle,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  ComputeSettings,
  GpuStatus,
  SystemInfoResponse,
  WorkerNode,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { PageHelpButton } from "../components/HelpSystem";
import type { AssistantSettings, AssistantStatus } from "../components/KiChatAssistant";
import { useI18n } from "../i18n/I18nProvider";

interface DiagnosticsData {
  settings: {
    training_root: string;
    venv_dir: string;
    hf_home: string;
    torch_home: string;
    pip_cache_dir: string;
    obsidian_vault: string;
    gpu_target: string;
  };
  python_version: string;
  python_executable: string;
  venv_exists: boolean;
  llama_cpp_exists: boolean;
  ollama_installed: boolean;
  git_installed: boolean;
  hf_token_set: boolean;
  env_vars: Record<string, string>;
  packages: Record<string, boolean>;
}

interface SetupRunStatus {
  status: string;
  step: number;
  total_steps: number;
  message: string;
  error?: string | null;
  logs: string[];
}

export const SettingsPage: React.FC<{
  systemInfo?: SystemInfoResponse;
  gpu?: GpuStatus;
}> = ({ systemInfo }) => {
  const { notify } = useToast();
  const { t, tr, lang, available, setLang, reloadLocales } = useI18n();

  // Compute / Controller Mode
  const [workers, setWorkers] = useState<WorkerNode[]>([]);
  const [compute, setCompute] = useState<ComputeSettings>({
    execution_mode: "auto",
    default_worker_id: "",
    controller_only: false,
  });

  // Editable Paths & Tool Setup Checkboxes
  const [trainingRoot, setTrainingRoot] = useState("");
  const [venvDir, setVenvDir] = useState("");
  const [hfHome, setHfHome] = useState("");
  const [torchHome, setTorchHome] = useState("");
  const [pipCacheDir, setPipCacheDir] = useState("");
  const [obsidianVault, setObsidianVault] = useState("");
  const [gpuTarget, setGpuTarget] = useState("cuda_cu124");
  const [hfToken, setHfToken] = useState("");

  const [setupVenv, setSetupVenv] = useState(false);
  const [installPytorch, setInstallPytorch] = useState(false);
  const [installHfStack, setInstallHfStack] = useState(false);
  const [installGguf, setInstallGguf] = useState(false);

  // Diagnostics & Setup Protocol Terminal
  const [diag, setDiag] = useState<DiagnosticsData | null>(null);
  const [setupSt, setSetupSt] = useState<SetupRunStatus | null>(null);
  const [assistantSt, setAssistantSt] = useState<AssistantStatus | null>(null);
  const [assistantCfg, setAssistantCfg] = useState<AssistantSettings>({
    enabled: true,
    language: "auto",
    theme: "dark",
    position: "bottom-right",
    show_in_all_areas: true,
    disable_local_llm_during_local_training: true,
  });
  const [checking, setChecking] = useState(false);

  // Add Worker form
  const [newName, setNewName] = useState("");
  const [newUrl, setNewUrl] = useState("http://192.168.178.50:8100");
  const [newType, setNewType] = useState("studio_gpu");
  const [newToken, setNewToken] = useState("");

  // Edit & Ping/Test state for existing workers
  const [editingWorkerId, setEditingWorkerId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editUrl, setEditUrl] = useState("");
  const [editType, setEditType] = useState("studio_gpu");
  const [editToken, setEditToken] = useState("");
  const [testingWorkerId, setTestingWorkerId] = useState<string | null>(null);
  const [workerTestResults, setWorkerTestResults] = useState<
    Record<string, { ok: boolean; message: string; latency_ms?: number }>
  >({});

  const loadAll = async (populatePaths = true) => {
    setChecking(true);
    try {
      const [wRes, cRes, dRes, sRes, aRes] = await Promise.all([
        apiFetch<WorkerNode[] | { workers: WorkerNode[] }>("/api/workers").catch(() => []),
        apiFetch<ComputeSettings>("/api/settings/compute").catch(() => null),
        apiFetch<DiagnosticsData>("/api/settings/diagnostics").catch(() => null),
        apiFetch<SetupRunStatus>("/api/settings/setup-status").catch(() => null),
        apiFetch<AssistantStatus>("/api/assistant/status").catch(() => null),
      ]);
      const workerList = Array.isArray(wRes) ? wRes : (wRes?.workers || []);
      setWorkers(workerList);
      if (cRes) setCompute(cRes);
      if (dRes) {
        setDiag(dRes);
        if (populatePaths && dRes.settings) {
          setTrainingRoot(dRes.settings.training_root || "");
          setVenvDir(dRes.settings.venv_dir || "");
          setHfHome(dRes.settings.hf_home || "");
          setTorchHome(dRes.settings.torch_home || "");
          setPipCacheDir(dRes.settings.pip_cache_dir || "");
          setObsidianVault(dRes.settings.obsidian_vault || "");
          setGpuTarget(dRes.settings.gpu_target || "cuda_cu124");
        }
      }
      if (sRes) setSetupSt(sRes);
      if (aRes) {
        setAssistantSt(aRes);
        if (aRes.settings) setAssistantCfg(aRes.settings);
      }
    } finally {
      setChecking(false);
    }
  };

  useEffect(() => {
    loadAll(true);
  }, []);

  // Poll setup protocol terminal while running
  useEffect(() => {
    if (setupSt?.status !== "running") return;
    const t = window.setInterval(async () => {
      try {
        const s = await apiFetch<SetupRunStatus>("/api/settings/setup-status");
        setSetupSt(s);
        if (s.status !== "running") {
          loadAll(false);
          if (s.status === "completed") {
            notify(tr("✅ Basis-Setup erfolgreich abgeschlossen!", "✅ Base setup completed successfully!"), "success");
          } else if (s.status === "error") {
            notify(tr(`Setup-Fehler: ${s.error || s.message}`, `Setup error: ${s.error || s.message}`), "error");
          }
        }
      } catch {
        // ignore
      }
    }, 1200);
    return () => window.clearInterval(t);
  }, [setupSt?.status]);

  const pickFolder = async (currentVal: string, setter: (v: string) => void) => {
    try {
      const res = await apiFetch<{ path?: string }>("/api/system/pick-folder", {
        method: "POST",
        body: JSON.stringify({ initial_dir: currentVal || undefined }),
      });
      if (res.path) setter(res.path);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleRunSetup = async () => {
    try {
      const st = await apiFetch<SetupRunStatus>("/api/settings/run-setup", {
        method: "POST",
        body: JSON.stringify({
          training_root: trainingRoot.trim(),
          venv_dir: venvDir.trim(),
          hf_home: hfHome.trim(),
          torch_home: torchHome.trim(),
          pip_cache_dir: pipCacheDir.trim(),
          obsidian_vault: obsidianVault.trim(),
          gpu_target: gpuTarget,
          hf_token: hfToken.trim(),
          setup_venv: setupVenv,
          install_pytorch: installPytorch,
          install_hf_stack: installHfStack,
          install_gguf_converter: installGguf,
        }),
      });
      setSetupSt(st);
      setHfToken("");
      notify(tr("Einstellungen gespeichert & Setup gestartet!", "Settings saved & setup started!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const saveCompute = async () => {
    try {
      await apiFetch("/api/settings/compute", {
        method: "POST",
        body: JSON.stringify(compute),
      });
      notify(tr("Rechenmodus gespeichert!", "Compute mode saved!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const saveAssistantSettings = async () => {
    try {
      const res = await apiFetch<{ status?: AssistantStatus }>("/api/assistant/settings", {
        method: "POST",
        body: JSON.stringify(assistantCfg),
      });
      if (res.status) setAssistantSt(res.status);
      window.dispatchEvent(new CustomEvent("kichat:settings-changed"));
      notify(
        tr(
          "KI-Chat-Assistent gespeichert – gilt ab sofort in allen Bereichen!",
          "AI Chat Assistant saved – active across all areas!"
        ),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const addWorker = async () => {
    if (!newName.trim() || !newUrl.trim()) {
      notify(tr("Bitte Name und URL angeben.", "Please enter name and URL."), "error");
      return;
    }
    try {
      await apiFetch("/api/workers", {
        method: "POST",
        body: JSON.stringify({
          name: newName.trim(),
          url: newUrl.trim(),
          server_type: newType,
          api_token: newToken.trim(),
        }),
      });
      setNewName("");
      setNewToken("");
      notify(tr("Server hinzugefügt!", "Server added!"), "success");
      loadAll(false);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const startEditWorker = (w: WorkerNode) => {
    setEditingWorkerId(w.id);
    setEditName(w.name);
    setEditUrl(w.url);
    setEditType(w.server_type || "studio_gpu");
    setEditToken("");
  };

  const saveEditWorker = async () => {
    if (!editingWorkerId) return;
    if (!editName.trim() || !editUrl.trim()) {
      notify(tr("Bitte Name und URL angeben.", "Please enter name and URL."), "error");
      return;
    }
    try {
      await apiFetch(`/api/workers/${encodeURIComponent(editingWorkerId)}`, {
        method: "PUT",
        body: JSON.stringify({
          name: editName.trim(),
          url: editUrl.trim(),
          server_type: editType,
          api_token: editToken.trim(),
        }),
      });
      setEditingWorkerId(null);
      setEditToken("");
      notify(tr("Server aktualisiert!", "Server updated!"), "success");
      loadAll(false);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const testWorker = async (w: WorkerNode) => {
    setTestingWorkerId(w.id);
    try {
      const res = await apiFetch<{ ok: boolean; message: string; latency_ms?: number }>(
        `/api/workers/${encodeURIComponent(w.id)}/test`,
        { method: "POST" }
      );
      setWorkerTestResults((prev) => ({ ...prev, [w.id]: res }));
      notify(res.message, res.ok ? "success" : "error");
      loadAll(false);
    } catch (e) {
      const msg = String(e);
      setWorkerTestResults((prev) => ({ ...prev, [w.id]: { ok: false, message: msg } }));
      notify(msg, "error");
    } finally {
      setTestingWorkerId(null);
    }
  };

  const deleteWorker = async (id: string) => {
    try {
      await apiFetch(`/api/workers/${encodeURIComponent(id)}`, { method: "DELETE" });
      notify(tr("Server entfernt.", "Server removed."), "info");
      loadAll(false);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const gpuNodes = workers.filter((w) => w.server_type === "studio_gpu");
  const setupRunning = setupSt?.status === "running";
  const setupPct =
    setupSt && setupSt.total_steps > 0
      ? Math.round((setupSt.step / setupSt.total_steps) * 100)
      : 0;

  const statusPill = (ok: boolean, label: string) => (
    <span
      key={label}
      className={`badge ${ok ? "green" : "red"}`}
      style={{ padding: "4px 9px", fontSize: 11.5 }}
    >
      {ok ? <CheckCircle2 size={12} /> : <XCircle size={12} />} {label}
    </span>
  );

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>⚙️ {t("settings.title")}</h1>
          <p className="subtitle">{t("settings.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="settings" />
          <button
            type="button"
            className="btn"
            disabled={checking}
            onClick={() => loadAll(true)}
          >
            <Search size={14} /> {checking ? "..." : t("settings.checkSystem")}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            disabled={setupRunning}
            onClick={handleRunSetup}
          >
            <Play size={14} /> {setupRunning ? "..." : t("settings.saveAndRun")}
          </button>
        </div>
      </div>

      {/* Top Full-Width Card: Compute / Controller Mode */}
      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card-header">
          <div>
            <h3>{tr("🖥️ Rechenmodus & Remote GPU-Steuerung (Controller-Modus)", "🖥️ Compute Mode & Remote GPU Control (Controller Mode)")}</h3>
            <div className="muted">
              {tr(
                "Standard ist die lokale GPU. Falls auf diesem Rechner keine GPU installiert ist, fungiert er rein als Steuerungs-Server und sendet Trainings an deine Remote GPU-Server.",
                "Local GPU is the default. If no GPU is installed on this machine, it acts purely as a controller server and sends training jobs to your remote GPU servers."
              )}
            </div>
          </div>
        </div>
        <div className="row" style={{ alignItems: "flex-end" }}>
          <div className="field grow">
            <label>{tr("Ausführungsmodus", "Execution Mode")}</label>
            <select
              value={compute.execution_mode}
              onChange={(e) =>
                setCompute({
                  ...compute,
                  execution_mode: e.target.value as ComputeSettings["execution_mode"],
                  controller_only: e.target.value === "remote" || e.target.value === "cluster",
                })
              }
            >
              <option value="auto">{tr("🔄 Automatisch (Lokal wenn GPU vorhanden, sonst Remote)", "🔄 Automatic (Local if GPU available, otherwise Remote)")}</option>
              <option value="local">{tr("💻 Lokal (Dieser PC)", "💻 Local (This PC)")}</option>
              <option value="remote">{tr("🌐 Controller-Modus (PC ohne GPU) – Trainings automatisch auf Remote GPU-Server starten", "🌐 Controller Mode (PC without GPU) – start trainings automatically on remote GPU server")}</option>
              <option value="cluster">{tr("⚡ Multi-GPU Cluster – Trainings auf alle geeigneten GPU-Server verteilen", "⚡ Multi-GPU Cluster – distribute trainings across all compatible GPU servers")}</option>
            </select>
          </div>
          <div className="field grow">
            <label>{tr("Standard Remote GPU-Server", "Default Remote GPU Server")}</label>
            <select
              value={compute.default_worker_id}
              onChange={(e) =>
                setCompute({ ...compute, default_worker_id: e.target.value })
              }
            >
              <option value="">{tr("– Automatisch erster verfügbarer GPU-Server –", "– Automatically first available GPU server –")}</option>
              {gpuNodes.map((w) => (
                <option key={w.id} value={w.id}>
                  {w.name} ({w.url})
                </option>
              ))}
            </select>
          </div>
          <button type="button" className="btn btn-primary" onClick={saveCompute}>
            <Save size={14} /> {tr("Modus speichern", "Save Mode")}
          </button>
        </div>
      </div>

      {/* Main 2-Column Layout matching Classic Setup */}
      <div style={{ display: "grid", gridTemplateColumns: "390px minmax(0, 1fr)", gap: 16, alignItems: "start" }}>
        {/* Left: 1. Ordner & Umgebungsvariablen + Tool Install Checkboxes */}
        <div className="card">
          <div className="card-header">
            <h3>{tr("1. Ordner & Umgebungsvariablen", "1. Folders & Environment Variables")}</h3>
          </div>

          {[
            { label: tr("Trainings-Basisordner (KI_TRAINING_ROOT)", "Training Root Folder (KI_TRAINING_ROOT)"), val: trainingRoot, set: setTrainingRoot },
            { label: tr("Isolierte Python-Umgebung (.venv)", "Isolated Python Environment (.venv)"), val: venvDir, set: setVenvDir },
            { label: tr("Hugging Face Modell-Cache (HF_HOME)", "Hugging Face Model Cache (HF_HOME)"), val: hfHome, set: setHfHome },
            { label: tr("PyTorch / Vision Cache (TORCH_HOME)", "PyTorch / Vision Cache (TORCH_HOME)"), val: torchHome, set: setTorchHome },
            { label: tr("pip Download-Cache (PIP_CACHE_DIR)", "pip Download Cache (PIP_CACHE_DIR)"), val: pipCacheDir, set: setPipCacheDir },
            { label: tr("Obsidian OKF Vault (KI_OBSIDIAN_VAULT)", "Obsidian OKF Vault (KI_OBSIDIAN_VAULT)"), val: obsidianVault, set: setObsidianVault },
          ].map((f) => (
            <div key={f.label} className="field">
              <label>{f.label}</label>
              <div className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
                <input
                  type="text"
                  className="grow"
                  value={f.val}
                  onChange={(e) => f.set(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => pickFolder(f.val, f.set)}
                  title={tr("Ordner auswählen", "Select folder")}
                >
                  <FolderOpen size={14} color="#fbbf24" />
                </button>
              </div>
            </div>
          ))}

          <div className="field">
            <label>{tr("GPU-Plattform (für PyTorch-Installation)", "GPU Platform (for PyTorch installation)")}</label>
            <select value={gpuTarget} onChange={(e) => setGpuTarget(e.target.value)}>
              <option value="cuda_cu124">NVIDIA CUDA 12.4 (RTX 3000 / 4000 / 5000)</option>
              <option value="amd_rocm">AMD ROCm 6.2 (Radeon / Instinct · Linux)</option>
              <option value="intel_xpu">Intel Arc / Core Ultra (XPU)</option>
              <option value="cpu">{tr("Nur CPU (ohne GPU)", "CPU Only (no GPU)")}</option>
            </select>
          </div>

          <div className="field">
            <label>{tr("Hugging Face Token (optional, für geschützte Modelle)", "Hugging Face Token (optional, for gated models)")}</label>
            <input
              type="password"
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
              placeholder={tr("hf_... (leer lassen, um bestehenden Token zu behalten)", "hf_... (leave empty to keep existing token)")}
            />
          </div>

          <div
            style={{
              display: "flex",
              flexDirection: "column",
              gap: 8,
              paddingTop: 6,
              borderTop: "1px solid var(--border)",
            }}
          >
            <label className="check-line">
              <input
                type="checkbox"
                checked={setupVenv}
                onChange={(e) => setSetupVenv(e.target.checked)}
              />
              <span>
                {tr("Python", "Create Python")} <code>.venv</code> {tr("anlegen (falls nicht vorhanden)", "(if missing)")}
              </span>
            </label>
            <label className="check-line">
              <input
                type="checkbox"
                checked={installPytorch}
                onChange={(e) => setInstallPytorch(e.target.checked)}
              />
              <span>{tr("PyTorch passend zur GPU-Plattform installieren / aktualisieren", "Install / update PyTorch for selected GPU platform")}</span>
            </label>
            <label className="check-line">
              <input
                type="checkbox"
                checked={installHfStack}
                onChange={(e) => setInstallHfStack(e.target.checked)}
              />
              <span>{tr("Hugging Face, QLoRA, GGUF, ONNX & Web-UI Pakete installieren", "Install Hugging Face, QLoRA, GGUF, ONNX & Web UI packages")}</span>
            </label>
            <label className="check-line">
              <input
                type="checkbox"
                checked={installGguf}
                onChange={(e) => setInstallGguf(e.target.checked)}
              />
              <span>
                <code>llama.cpp</code> {tr("GGUF-Konverter herunterladen (falls fehlend)", "Download GGUF converter (if missing)")}
              </span>
            </label>
          </div>
        </div>

        {/* Right Column: 2. System & Package Status + 3. Basis-Setup Protokoll + Server Pool */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16, minWidth: 0 }}>
          {/* 2. System- & Paket-Status */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("2. System- & Paket-Status", "2. System & Package Status")}</h3>
                {diag ? (
                  <div className="muted">
                    Python {diag.python_version} ({diag.python_executable})
                  </div>
                ) : null}
              </div>
            </div>

            {diag ? (
              <>
                <div className="chip-grid">
                  {statusPill(diag.venv_exists, "Python .venv")}
                  {statusPill(diag.hf_token_set, "Hugging Face Token")}
                  {statusPill(diag.llama_cpp_exists, tr("GGUF-Konverter (llama.cpp)", "GGUF Converter (llama.cpp)"))}
                  {statusPill(diag.ollama_installed, "Ollama")}
                  {statusPill(diag.git_installed, "Git")}
                  {statusPill(Boolean(diag.env_vars?.HF_HOME), `HF_HOME: ${diag.env_vars?.HF_HOME || "–"}`)}
                </div>

                <div style={{ fontWeight: 600, fontSize: 12.5, marginTop: 4 }}>
                  {tr("Installierte KI- & Hugging-Face-Komponenten:", "Installed AI & Hugging Face Components:")}
                </div>
                <div className="chip-grid">
                  {Object.entries(diag.packages || {}).map(([pkg, installed]) =>
                    statusPill(installed, pkg)
                  )}
                </div>
              </>
            ) : (
              <div className="muted">{tr("Lade Systemdiagnose...", "Loading system diagnostics...")}</div>
            )}
          </div>

          {/* 3. Basis-Setup Protokoll Terminal */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("3. Basis-Setup Protokoll", "3. Base Setup Log")}</h3>
                <div className="muted">
                  {tr(
                    "Setzt dauerhaft alle Windows-Umgebungsvariablen, ExecutionPolicy,",
                    "Permanently sets all Windows environment variables, ExecutionPolicy,"
                  )}{" "}
                  <code>settings.json</code>, <code>start.ps1</code> &amp; <code>start.bat</code>.
                </div>
              </div>
              <span
                className={`badge ${
                  setupRunning
                    ? "accent"
                    : setupSt?.status === "completed"
                      ? "green"
                      : setupSt?.status === "error"
                        ? "red"
                        : ""
                }`}
              >
                {(setupSt?.status || "IDLE").toUpperCase()}
              </span>
            </div>

            {setupRunning ? (
              <div className="progress-track">
                <div className="progress-fill" style={{ width: `${Math.min(100, setupPct)}%` }} />
              </div>
            ) : null}

            <div className="console-box" style={{ minHeight: 140 }}>
              {setupSt?.logs && setupSt.logs.length > 0
                ? setupSt.logs.join("\n")
                : tr("Noch kein Setup-Lauf in dieser Session.", "No setup run in this session yet.")}
            </div>
          </div>

          {/* 4. Remote GPU & AI Server Pool */}
          <div className="card">
            <div className="card-header">
              <h3>
                <Server size={15} style={{ marginRight: 6 }} />
                {tr("4. Parallele GPU- & KI-Server", "4. Parallel GPU & AI Servers")} ({workers.length})
              </h3>
            </div>
            <div className="row">
              <input
                type="text"
                className="grow"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                placeholder={tr("Name, z. B. RTX 4090 Server", "Name, e.g. RTX 4090 Server")}
              />
              <select
                style={{ width: 165 }}
                value={newType}
                onChange={(e) => setNewType(e.target.value)}
              >
                <option value="studio_gpu">{tr("KI GPU-Node", "AI GPU Node")}</option>
                <option value="ollama">Ollama Server</option>
                <option value="lm_studio">LM Studio</option>
                <option value="openai">OpenAI API</option>
                <option value="anthropic">Anthropic API</option>
                <option value="gemini">Gemini API</option>
              </select>
            </div>
            <div className="row">
              <input
                type="text"
                className="grow"
                value={newUrl}
                onChange={(e) => setNewUrl(e.target.value)}
                placeholder="http://192.168.178.50:8100"
              />
              <input
                type="password"
                style={{ width: 170 }}
                value={newToken}
                onChange={(e) => setNewToken(e.target.value)}
                placeholder="Worker-Token / Key"
              />
              <button type="button" className="btn btn-primary" onClick={addWorker}>
                <Plus size={14} /> {tr("Hinzufügen", "Add")}
              </button>
            </div>
            {workers.length > 0 ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {workers.map((w) => {
                  const isEditing = editingWorkerId === w.id;
                  const tRes = workerTestResults[w.id];
                  return (
                    <div key={w.id} className="entry-card">
                      {isEditing ? (
                        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                          <div className="row">
                            <input
                              type="text"
                              className="grow"
                              value={editName}
                              onChange={(e) => setEditName(e.target.value)}
                              placeholder={tr("Name", "Name")}
                            />
                            <select
                              value={editType}
                              onChange={(e) => setEditType(e.target.value)}
                              style={{ width: 170 }}
                            >
                              <option value="studio_gpu">KI GPU-Node</option>
                              <option value="ollama">Ollama</option>
                              <option value="lm_studio">LM Studio</option>
                              <option value="openai">OpenAI API</option>
                              <option value="anthropic">Anthropic API</option>
                              <option value="gemini">Gemini API</option>
                            </select>
                          </div>
                          <div className="row">
                            <input
                              type="text"
                              className="grow"
                              value={editUrl}
                              onChange={(e) => setEditUrl(e.target.value)}
                              placeholder="http://192.168.178.69:8100"
                            />
                            <input
                              type="password"
                              style={{ width: 190 }}
                              value={editToken}
                              onChange={(e) => setEditToken(e.target.value)}
                              placeholder={tr("Neuer Token (leer = behalten)", "New token (empty = keep)")}
                            />
                          </div>
                          <div className="row">
                            <button type="button" className="btn btn-primary btn-sm" onClick={saveEditWorker}>
                              <Save size={12} /> {tr("Speichern", "Save")}
                            </button>
                            <button type="button" className="btn btn-sm" onClick={() => setEditingWorkerId(null)}>
                              {tr("Abbrechen", "Cancel")}
                            </button>
                          </div>
                        </div>
                      ) : (
                        <>
                          <div className="row" style={{ justifyContent: "space-between" }}>
                            <div className="row" style={{ gap: 8 }}>
                              <span className={`dot ${w.online ? "" : "off"}`} />
                              <strong>{w.name}</strong>
                              <span className="badge">{w.server_type}</span>
                            </div>
                            <div className="row" style={{ gap: 4 }}>
                              <button
                                type="button"
                                className="btn btn-sm"
                                disabled={testingWorkerId === w.id}
                                onClick={() => testWorker(w)}
                                title={tr("Verbindung & Token live testen (Ping)", "Live test connection & token (Ping)")}
                              >
                                📡 {testingWorkerId === w.id ? "..." : tr("Testen", "Test")}
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => startEditWorker(w)}
                                title={tr("Server bearbeiten", "Edit server")}
                              >
                                ✏️
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-danger"
                                onClick={() => deleteWorker(w.id)}
                                title={tr("Server entfernen", "Remove server")}
                              >
                                <Trash2 size={13} />
                              </button>
                            </div>
                          </div>
                          <div className="muted">
                            {w.url}
                            {w.gpu_name ? ` · ${w.gpu_name}` : ""}
                            {w.vram_total_gb ? ` (${w.vram_total_gb.toFixed(1)} GB VRAM)` : ""}
                            {!w.online && (w as unknown as { error?: string }).error
                              ? ` · ⚠️ ${(w as unknown as { error?: string }).error}`
                              : ""}
                          </div>
                          {tRes ? (
                            <div
                              style={{
                                marginTop: 4,
                                fontSize: 11.5,
                                color: tRes.ok ? "#86efac" : "#fca5a5",
                              }}
                            >
                              {tRes.ok ? "✅" : "❌"} {tRes.message}
                            </div>
                          ) : null}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
            ) : null}
          </div>

          {/* KI-Chat-Assistent (ki-chat-kit) */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>
                  {tr("🤖 KI-Chat-Assistent (ki-chat-kit", "🤖 AI Chat Assistant (ki-chat-kit")}
                  {assistantSt?.kit_version ? ` v${assistantSt.kit_version}` : ""})
                </h3>
                <div className="muted">
                  {tr(
                    "Anbieter, Modellkatalog, eigene Verbindungen & Verbindungstest werden direkt im KI-Chat (⚙️ Einstellungen) verwaltet.",
                    "Providers, model catalog, custom connections & connection tests are managed directly inside the AI Chat (⚙️ Settings)."
                  )}
                </div>
              </div>
              <span
                className={`badge ${
                  !assistantCfg.enabled
                    ? ""
                    : assistantSt?.blocked_by_local_training
                      ? "amber"
                      : assistantSt?.running
                        ? "green"
                        : ""
                }`}
              >
                {!assistantCfg.enabled
                  ? tr("AUS", "OFF")
                  : assistantSt?.blocked_by_local_training
                    ? tr("PAUSIERT (VRAM)", "PAUSED (VRAM)")
                    : assistantSt?.running
                      ? "ONLINE"
                      : tr("BEREIT", "READY")}
              </span>
            </div>

            {assistantSt?.blocked_by_local_training ? (
              <div
                style={{
                  padding: "8px 12px",
                  borderRadius: 8,
                  background: "rgba(245, 158, 11, 0.12)",
                  border: "1px solid rgba(245, 158, 11, 0.4)",
                  color: "#fde68a",
                  fontSize: 12,
                }}
              >
                {assistantSt.block_reason}
              </div>
            ) : null}

            <div className="grid-2">
              <div className="field">
                <label>{tr("Aktiver Anbieter & Modell (aus KI-Chat-Kit)", "Active Provider & Model (from KI-Chat-Kit)")}</label>
                <div
                  style={{
                    padding: "8px 10px",
                    borderRadius: 8,
                    border: "1px solid var(--border)",
                    background: "var(--bg-input)",
                    fontSize: 12.5,
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: 8,
                  }}
                >
                  <span>
                    <strong>{assistantSt?.effective_provider_label || assistantSt?.effective_provider || "Ollama"}</strong>
                    {assistantSt?.effective_model ? ` · ${assistantSt.effective_model}` : ""}
                  </span>
                  <span className="muted" style={{ fontSize: 11 }}>
                    {assistantSt?.is_local_llm ? tr("Lokal (VRAM)", "Local (VRAM)") : "API / CLI"}
                  </span>
                </div>
              </div>
              <div className="field">
                <label>{tr("Position im Studio", "Popup Position")}</label>
                <select
                  value={assistantCfg.position}
                  onChange={(e) =>
                    setAssistantCfg({
                      ...assistantCfg,
                      position: e.target.value === "bottom-left" ? "bottom-left" : "bottom-right",
                    })
                  }
                >
                  <option value="bottom-right">{tr("Unten rechts (Standard)", "Bottom right (Default)")}</option>
                  <option value="bottom-left">{tr("Unten links", "Bottom left")}</option>
                </select>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={assistantCfg.enabled}
                  onChange={(e) => setAssistantCfg({ ...assistantCfg, enabled: e.target.checked })}
                />
                <span>{tr("KI-Chat-Assistent aktivieren", "Enable AI Chat Assistant")}</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={assistantCfg.show_in_all_areas}
                  onChange={(e) => setAssistantCfg({ ...assistantCfg, show_in_all_areas: e.target.checked })}
                />
                <span>
                  {tr(
                    "In allen Studio-Bereichen anzeigen (sonst nur im Training & Einstellungen)",
                    "Show in all studio areas (otherwise only in Training & Settings)"
                  )}
                </span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={assistantCfg.disable_local_llm_during_local_training}
                  onChange={(e) =>
                    setAssistantCfg({
                      ...assistantCfg,
                      disable_local_llm_during_local_training: e.target.checked,
                    })
                  }
                />
                <span>
                  {tr(
                    "Lokale Modelle (Ollama / LM Studio) bei lokalem Training automatisch deaktivieren (VRAM-Schutz · bei Remote-Nodes aktiv lassen)",
                    "Automatically disable local models (Ollama / LM Studio) during local training (VRAM protection · stays active on remote nodes)"
                  )}
                </span>
              </label>
            </div>

            <div className="row">
              <button type="button" className="btn btn-primary btn-sm" onClick={saveAssistantSettings}>
                <Save size={13} /> {tr("Studio-Einstellungen speichern", "Save Studio Settings")}
              </button>
              <button
                type="button"
                className="btn btn-sm"
                disabled={!assistantSt?.active_for_ui}
                onClick={() => window.dispatchEvent(new CustomEvent("kichat:open"))}
              >
                🤖 {tr("KI-Chat öffnen (Anbieter & Modelle)", "Open AI Chat (Providers & Models)")}
              </button>
            </div>
          </div>

          {/* Erweiterbare Sprachdateien (locales/*.json) */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("🌐 Mehrsprachigkeit (eigene Sprachdateien)", "🌐 Languages (Custom Locale Files)")}</h3>
                <div className="muted">
                  {tr(
                    "Lege beliebige neue Sprachen als locales/<code>.json (Vorlage: locales/_template.json) ab – sofort ohne Neukompilierung verfügbar.",
                    "Drop any new language file into locales/<code>.json (template: locales/_template.json) – available immediately without rebuilding."
                  )}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={async () => {
                  await reloadLocales();
                  notify(tr("Sprachdateien neu eingelesen!", "Locale files reloaded!"), "success");
                }}
              >
                <RefreshCw size={13} /> {tr("Neu einlesen", "Reload")}
              </button>
            </div>
            <div className="chip-grid">
              {available.map((loc) => (
                <button
                  key={loc.code}
                  type="button"
                  className={`btn btn-sm ${lang === loc.code ? "btn-primary" : ""}`}
                  onClick={() => setLang(loc.code)}
                >
                  {loc.code.toUpperCase()} · {loc.name}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
