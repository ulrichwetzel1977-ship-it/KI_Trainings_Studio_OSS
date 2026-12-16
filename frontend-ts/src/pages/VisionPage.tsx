import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  FileText,
  FolderOpen,
  Image as ImageIcon,
  Play,
  Plus,
  RefreshCw,
  Save,
  Search,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type { SystemInfoResponse } from "../api/types";
import { HelpTip, PageHelpButton } from "../components/HelpSystem";
import { useToast } from "../components/ToastProvider";
import { useI18n } from "../i18n/I18nProvider";

interface UseCaseItem {
  id: string;
  name: string;
  icon?: string;
  training_type?: string;
  description?: string;
  recommended_model?: string;
  system_prompt?: string;
  default_prompt?: string;
  response_template?: string;
  examples_count?: number;
}

interface ScannedPhoto {
  path: string;
  name: string;
  annotated?: boolean;
  user_prompt?: string;
  assistant?: string;
}

interface VlmAdapter {
  name: string;
  path: string;
  base_model?: string;
  created?: string;
}

interface VlmTrainStatus {
  status: string;
  current_step?: number;
  total_steps?: number;
  latest_loss?: number | null;
  message?: string;
  logs?: string[];
}

interface VisionModelItem {
  name: string;
  arch?: string;
  classes?: string[];
  val_acc?: number;
  has_onnx?: boolean;
}

export const VisionPage: React.FC<{ systemInfo?: SystemInfoResponse }> = ({
  systemInfo,
}) => {
  const { notify } = useToast();
  const { t, tr } = useI18n();
  const [subTab, setSubTab] = useState<"vlm" | "classify">("vlm");

  // --- VLM State ---
  const [useCases, setUseCases] = useState<UseCaseItem[]>([]);
  const [selectedUcId, setSelectedUcId] = useState("");
  const [showNewUc, setShowNewUc] = useState(false);
  const [newUcName, setNewUcName] = useState("");
  const [newUcDesc, setNewUcDesc] = useState("");
  const [newUcPrompt, setNewUcPrompt] = useState("");
  const [newUcTemplate, setNewUcTemplate] = useState("");

  const [photoFolder, setPhotoFolder] = useState("");
  const [photos, setPhotos] = useState<ScannedPhoto[]>([]);
  const [selectedPhoto, setSelectedPhoto] = useState<ScannedPhoto | null>(null);
  const [userPrompt, setUserPrompt] = useState("");
  const [assistantText, setAssistantText] = useState("");
  const [drafting, setDrafting] = useState(false);

  const vlmCatalog = systemInfo?.vlm_models || [
    { id: "google/gemma-4-E2B-it", label: tr("Gemma 4 E2B IT · Multimodal, schnell & 16 GB RAM/VRAM", "Gemma 4 E2B IT · Multimodal, fast & 16 GB RAM/VRAM") },
    { id: "google/gemma-4-E4B-it", label: tr("Gemma 4 E4B IT · Top Qualität (~6 GB QLoRA)", "Gemma 4 E4B IT · Top quality (~6 GB QLoRA)") },
    { id: "Qwen/Qwen2.5-VL-3B-Instruct", label: tr("Qwen 2.5 VL 3B Instruct · Sehr stark für Fotos & Dokumente", "Qwen 2.5 VL 3B Instruct · Very strong for photos & documents") },
  ];
  const [vlmModel, setVlmModel] = useState(vlmCatalog[0]?.id || "google/gemma-4-E2B-it");
  const [vlmCustomModel, setVlmCustomModel] = useState("");
  const [vlmAdapterName, setVlmAdapterName] = useState("bootsschaden_vlm_v1");
  const [vlmQuant, setVlmQuant] = useState("4bit_nf4");
  const [vlmEpochs, setVlmEpochs] = useState(3);
  const [vlmLr, setVlmLr] = useState(0.00015);
  const [vlmGradAccum, setVlmGradAccum] = useState(4);
  const [vlmLoraR, setVlmLoraR] = useState(16);
  const [vlmLoraAlpha, setVlmLoraAlpha] = useState(32);
  const [vlmMaxImg, setVlmMaxImg] = useState(512);
  const [vlmStatus, setVlmStatus] = useState<VlmTrainStatus | null>(null);

  const [vlmAdapters, setVlmAdapters] = useState<VlmAdapter[]>([]);
  const [testAdapterPath, setTestAdapterPath] = useState("");
  const [testFile, setTestFile] = useState<File | null>(null);
  const [testPrompt, setTestPrompt] = useState("");
  const [testResult, setTestResult] = useState("");
  const [testing, setTesting] = useState(false);

  // --- Classification State ---
  const [clsFolder, setClsFolder] = useState("");
  const [clsScanInfo, setClsScanInfo] = useState<{ total_images?: number; classes?: Record<string, number> } | null>(null);
  const [clsModelName, setClsModelName] = useState("vision_classifier_v1");
  const [clsArch, setClsArch] = useState("resnet18");
  const [clsEpochs, setClsEpochs] = useState(10);
  const [clsStatus, setClsStatus] = useState<VlmTrainStatus | null>(null);
  const [clsModels, setClsModels] = useState<VisionModelItem[]>([]);
  const [clsTestModel, setClsTestModel] = useState("");
  const [clsTestFile, setClsTestFile] = useState<File | null>(null);
  const [clsTestResult, setClsTestResult] = useState("");

  const loadUseCases = async () => {
    try {
      const list = await apiFetch<UseCaseItem[]>("/api/use-cases?training_type=vlm_multimodal");
      const arr = Array.isArray(list) ? list : [];
      setUseCases(arr);
      if (!selectedUcId && arr.length > 0) {
        setSelectedUcId(arr[0].id);
        setUserPrompt(arr[0].default_prompt || "");
        setTestPrompt(arr[0].default_prompt || "");
      }
    } catch {
      // ignore
    }
  };

  const loadVlmAdapters = async () => {
    try {
      const list = await apiFetch<VlmAdapter[]>("/api/vlm/adapters");
      setVlmAdapters(Array.isArray(list) ? list : []);
    } catch {
      // ignore
    }
  };

  const loadClsModels = async () => {
    try {
      const list = await apiFetch<VisionModelItem[]>("/api/vision/models");
      const arr = Array.isArray(list) ? list : [];
      setClsModels(arr);
      if (!clsTestModel && arr.length > 0) setClsTestModel(arr[0].name);
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadUseCases();
    loadVlmAdapters();
    loadClsModels();
    const poll = () => {
      apiFetch<VlmTrainStatus>("/api/vlm/train/status").then(setVlmStatus).catch(() => {});
      apiFetch<VlmTrainStatus>("/api/vision/train/status").then(setClsStatus).catch(() => {});
    };
    poll();
    const t = window.setInterval(poll, 2500);
    return () => window.clearInterval(t);
  }, []);

  const currentUc = useCases.find((u) => u.id === selectedUcId);
  const effectiveVlmModel = vlmCustomModel.trim() || vlmModel;

  const handleSelectUc = (id: string) => {
    setSelectedUcId(id);
    const uc = useCases.find((u) => u.id === id);
    if (uc) {
      setUserPrompt(uc.default_prompt || "");
      setTestPrompt(uc.default_prompt || "");
      if (uc.recommended_model) setVlmModel(uc.recommended_model);
    }
  };

  const handleCreateUc = async () => {
    if (!newUcName.trim()) return notify(tr("Bitte einen Profilnamen angeben.", "Please enter a profile name."), "error");
    try {
      const created = await apiFetch<UseCaseItem>("/api/use-cases", {
        method: "POST",
        body: JSON.stringify({
          name: newUcName.trim(),
          icon: "🎯",
          training_type: "vlm_multimodal",
          description: newUcDesc.trim(),
          recommended_model: effectiveVlmModel,
          default_prompt: newUcPrompt.trim(),
          response_template: newUcTemplate.trim(),
        }),
      });
      await loadUseCases();
      setSelectedUcId(created.id);
      setShowNewUc(false);
      setNewUcName("");
      setNewUcDesc("");
      setNewUcPrompt("");
      setNewUcTemplate("");
      notify(tr(`Profil „${created.name}“ erstellt!`, `Profile "${created.name}" created!`), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const pickFolder = async (cur: string, setter: (v: string) => void) => {
    try {
      const res = await apiFetch<{ path?: string }>("/api/system/pick-folder", {
        method: "POST",
        body: JSON.stringify({ initial_dir: cur || undefined }),
      });
      if (res.path) setter(res.path);
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleScanPhotos = async () => {
    if (!photoFolder.trim()) return notify(tr("Bitte zuerst einen Foto-Ordner wählen.", "Please select a photo folder first."), "error");
    try {
      const res = await apiFetch<{ images?: ScannedPhoto[] }>("/api/vlm/scan", {
        method: "POST",
        body: JSON.stringify({
          folder_path: photoFolder.trim(),
          use_case_id: selectedUcId || "bootsschaden_gutachter",
        }),
      });
      const list = res.images || [];
      setPhotos(list);
      if (list.length > 0) {
        selectPhoto(list[0]);
      }
      notify(tr(`${list.length} Fotos geladen.`, `${list.length} photos loaded.`), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const selectPhoto = (p: ScannedPhoto) => {
    setSelectedPhoto(p);
    setUserPrompt(p.user_prompt || currentUc?.default_prompt || "");
    setAssistantText(p.assistant || "");
  };

  const handleGenerateDraft = async () => {
    if (!selectedPhoto) return notify(tr("Bitte zuerst links ein Foto auswählen.", "Please select a photo on the left first."), "error");
    setDrafting(true);
    try {
      const res = await apiFetch<{ draft?: string; text?: string }>("/api/vlm/draft", {
        method: "POST",
        body: JSON.stringify({
          use_case_id: selectedUcId || "bootsschaden_gutachter",
          image_path: selectedPhoto.path,
          base_model: effectiveVlmModel,
          user_prompt: userPrompt.trim(),
          system_prompt: currentUc?.system_prompt || "",
          response_template: currentUc?.response_template || "",
        }),
      });
      setAssistantText(res.draft || res.text || "");
      notify(tr("KI-Entwurf erzeugt – bitte prüfen & ggf. korrigieren!", "AI draft generated – please review & edit if needed!"), "success");
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setDrafting(false);
    }
  };

  const handleSaveAnnotation = async () => {
    if (!selectedPhoto || !assistantText.trim()) {
      return notify(tr("Bitte ein Foto wählen und die gewünschte Antwort eingeben.", "Please select a photo and enter the desired response."), "error");
    }
    try {
      await apiFetch("/api/vlm/annotations", {
        method: "POST",
        body: JSON.stringify({
          use_case_id: selectedUcId || "bootsschaden_gutachter",
          image_path: selectedPhoto.path,
          user_prompt: userPrompt.trim() || currentUc?.default_prompt || tr("Analysiere dieses Bild.", "Analyze this image."),
          assistant: assistantText.trim(),
          system_prompt: currentUc?.system_prompt || "",
        }),
      });
      setPhotos((prev) =>
        prev.map((x) =>
          x.path === selectedPhoto.path
            ? { ...x, annotated: true, user_prompt: userPrompt, assistant: assistantText }
            : x
        )
      );
      loadUseCases();
      notify(tr("Trainingsbeispiel gespeichert!", "Training example saved!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleDeleteAnnotation = async () => {
    if (!selectedPhoto) return;
    try {
      const qs = new URLSearchParams({
        use_case_id: selectedUcId || "bootsschaden_gutachter",
        image_path: selectedPhoto.path,
      });
      await apiFetch(`/api/vlm/annotations?${qs.toString()}`, { method: "DELETE" });
      setAssistantText("");
      setPhotos((prev) =>
        prev.map((x) => (x.path === selectedPhoto.path ? { ...x, annotated: false, assistant: "" } : x))
      );
      loadUseCases();
      notify(tr("Annotation entfernt.", "Annotation removed."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleStartVlmTrain = async () => {
    try {
      await apiFetch("/api/vlm/train/start", {
        method: "POST",
        body: JSON.stringify({
          use_case_id: selectedUcId || "bootsschaden_gutachter",
          model_id: effectiveVlmModel,
          adapter_name: vlmAdapterName.trim() || "vlm_adapter_v1",
          quantization: vlmQuant,
          epochs: vlmEpochs,
          grad_accum: vlmGradAccum,
          learning_rate: vlmLr,
          lora_r: vlmLoraR,
          lora_alpha: vlmLoraAlpha,
          max_image_size: vlmMaxImg,
        }),
      });
      notify(tr("VLM-Training gestartet!", "VLM training started!"), "success");
      loadVlmAdapters();
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleAnalyzePhoto = async () => {
    if (!testFile) return notify(tr("Bitte ein Testfoto auswählen.", "Please select a test photo."), "error");
    setTesting(true);
    try {
      const fd = new FormData();
      fd.append("file", testFile);
      fd.append("base_model", effectiveVlmModel);
      if (testAdapterPath) fd.append("adapter_path", testAdapterPath);
      fd.append("prompt", testPrompt.trim() || currentUc?.default_prompt || tr("Analysiere dieses Bild detailliert.", "Analyze this image in detail."));
      const res = await apiFetch<{ response?: string; text?: string; reply?: string }>(
        "/api/vlm/analyze",
        { method: "POST", body: fd }
      );
      setTestResult(res.response || res.reply || res.text || JSON.stringify(res, null, 2));
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setTesting(false);
    }
  };

  const vlmRunning = Boolean(
    vlmStatus && ["loading", "training", "saving"].includes(vlmStatus.status || "")
  );

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>🖼️ {t("vision.title")}</h1>
          <p className="subtitle">
            {tr(
              "Wähle hier die Trainingsart für deine Bilder: Multimodales VLM-Training (z. B. Schadensanalyse, Ursache & Reparatur) oder schnelle Bild-Klassifikation.",
              "Choose the training mode for your images: Multimodal VLM training (e.g. damage analysis, cause & repair) or fast image classification."
            )}
          </p>
        </div>
        <div className="row">
          <div className="subtabs" style={{ marginBottom: 0 }}>
            <button
              type="button"
              className={`subtab ${subTab === "vlm" ? "active" : ""}`}
              onClick={() => setSubTab("vlm")}
            >
              {tr("🔍 Bild → Analyse / Schaden (VLM)", "🔍 Image → Analysis / Damage (VLM)")}
            </button>
            <button
              type="button"
              className={`subtab ${subTab === "classify" ? "active" : ""}`}
              onClick={() => setSubTab("classify")}
            >
              {tr("🗂️ Bild → Kategorie (Klassifikation)", "🗂️ Image → Category (Classification)")}
            </button>
          </div>
        </div>
      </div>

      {subTab === "vlm" ? (
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {/* Top Profile + 4-Step Overview Card */}
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between", alignItems: "flex-end" }}>
              <div className="row grow" style={{ alignItems: "flex-end" }}>
                <div className="field" style={{ minWidth: 320, flex: 1, maxWidth: 480 }}>
                  <label>{tr("Trainings-Profil / Anwendungsfall für Bildanalyse", "Training Profile / Use Case for Image Analysis")}</label>
                  <select
                    value={selectedUcId}
                    onChange={(e) => handleSelectUc(e.target.value)}
                  >
                    {useCases.map((uc) => (
                      <option key={uc.id} value={uc.id}>
                        {uc.icon || "🎯"} {uc.name} ({uc.examples_count || 0} {tr("Beispiele", "examples")})
                      </option>
                    ))}
                  </select>
                </div>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => setShowNewUc((v) => !v)}
                >
                  <Plus size={13} /> {tr("Neues Bildanalyse-Profil", "New Image Analysis Profile")}
                </button>
              </div>
              <div className="row">
                <PageHelpButton section="vision" />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={vlmRunning}
                  onClick={handleStartVlmTrain}
                >
                  <Play size={14} /> {tr("VLM-Training starten", "Start VLM Training")}
                </button>
              </div>
            </div>

            {currentUc?.description ? (
              <div className="muted">{currentUc.description}</div>
            ) : null}

            {showNewUc ? (
              <div
                className="card"
                style={{
                  background: "rgba(99,102,241,0.08)",
                  borderColor: "rgba(99,102,241,0.35)",
                  padding: 12,
                }}
              >
                <div className="row">
                  <input
                    type="text"
                    className="grow"
                    value={newUcName}
                    onChange={(e) => setNewUcName(e.target.value)}
                    placeholder={tr("Profilname, z. B. Maschinen-Defektanalyse", "Profile name, e.g. Machine Defect Analysis")}
                  />
                  <button type="button" className="btn btn-sm btn-primary" onClick={handleCreateUc}>
                    {tr("Speichern", "Save")}
                  </button>
                </div>
                <input
                  type="text"
                  value={newUcDesc}
                  onChange={(e) => setNewUcDesc(e.target.value)}
                  placeholder={tr("Kurzbeschreibung (optional)", "Short description (optional)")}
                />
                <input
                  type="text"
                  value={newUcPrompt}
                  onChange={(e) => setNewUcPrompt(e.target.value)}
                  placeholder={tr("Standard-Trainingsfrage zum Foto...", "Default training prompt for the photo...")}
                />
                <textarea
                  rows={2}
                  value={newUcTemplate}
                  onChange={(e) => setNewUcTemplate(e.target.value)}
                  placeholder={tr("Antwort-Vorlage (optional)...", "Response template (optional)...")}
                />
              </div>
            ) : null}

            {/* 4-Step Guide Strip */}
            <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10 }}>
              {[
                { step: tr("1. Fotos laden", "1. Load Photos"), desc: tr("Schadens- / Trainingsfotos-Ordner wählen", "Select damage / training photos folder") },
                { step: tr("2. Beispiele erstellen", "2. Create Examples"), desc: tr("Pro Foto Antwort prüfen & speichern", "Review & save response per photo") },
                { step: tr("3. VLM trainieren", "3. Train VLM"), desc: tr("Modell wählen, ⚡ Best Practice, Start", "Choose model, ⚡ Best Practice, Start") },
                { step: tr("4. Live testen", "4. Live Test"), desc: tr("Neues Foto hochladen & prüfen", "Upload a new photo & test") },
              ].map((s) => (
                <div key={s.step} className="entry-card" style={{ padding: "8px 11px" }}>
                  <strong style={{ fontSize: 12.5 }}>{s.step}</strong>
                  <div className="muted" style={{ fontSize: 11.5 }}>{s.desc}</div>
                </div>
              ))}
            </div>
          </div>

          {/* 1. Prepare Training Examples from Photos */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("1. Trainingsbeispiele aus deinen Fotos vorbereiten", "1. Prepare Training Examples from Your Photos")}</h3>
                <div className="muted">
                  {tr(
                    "Wähle deinen Foto-Ordner, lass dir pro Foto einen KI-Entwurf erstellen, korrigiere Ursache/Reparatur/Kosten und speichere es als Trainingsbeispiel.",
                    "Select your photo folder, generate an AI draft per photo, refine cause/repair/cost, and save it as a training example."
                  )}
                </div>
              </div>
            </div>

            <div className="row" style={{ alignItems: "flex-end" }}>
              <div className="field grow">
                <label>{tr("Foto-Ordner für das Training", "Photo Folder for Training")}</label>
                <input
                  type="text"
                  value={photoFolder}
                  onChange={(e) => setPhotoFolder(e.target.value)}
                  placeholder={tr("z. B. E:\\bilder\\bootsschaeden", "e.g. E:\\images\\boat_damage")}
                />
              </div>
              <button
                type="button"
                className="btn"
                onClick={() => pickFolder(photoFolder, setPhotoFolder)}
              >
                <FolderOpen size={14} color="#fbbf24" /> {tr("Durchsuchen...", "Browse...")}
              </button>
              <button type="button" className="btn btn-primary" onClick={handleScanPhotos}>
                <ImageIcon size={14} /> {tr("Fotos laden", "Load Photos")}
              </button>
            </div>

            <div className="grid-2" style={{ gap: 16 }}>
              {/* Left: Photo Thumbnails Grid */}
              <div
                style={{
                  minHeight: 320,
                  maxHeight: 460,
                  overflowY: "auto",
                  borderRadius: 10,
                  border: "1px solid var(--border)",
                  background: "var(--bg-input)",
                  padding: 10,
                }}
              >
                {photos.length === 0 ? (
                  <div className="muted" style={{ textAlign: "center", paddingTop: 120 }}>
                    {tr("Noch kein Foto-Ordner geladen.", "No photo folder loaded yet.")}
                  </div>
                ) : (
                  <div
                    style={{
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fill, minmax(115px, 1fr))",
                      gap: 8,
                    }}
                  >
                    {photos.map((p) => {
                      const isSel = selectedPhoto?.path === p.path;
                      return (
                        <div
                          key={p.path}
                          onClick={() => selectPhoto(p)}
                          style={{
                            cursor: "pointer",
                            borderRadius: 8,
                            overflow: "hidden",
                            border: isSel
                              ? "2px solid var(--accent)"
                              : p.annotated
                                ? "1px solid rgba(16,185,129,0.6)"
                                : "1px solid var(--border)",
                            background: "#060a14",
                          }}
                        >
                          <img
                            src={`/api/vlm/image?path=${encodeURIComponent(p.path)}`}
                            alt={p.name}
                            style={{ width: "100%", height: 84, objectFit: "cover", display: "block" }}
                          />
                          <div
                            style={{
                              padding: "4px 6px",
                              fontSize: 10.5,
                              display: "flex",
                              justifyContent: "space-between",
                              alignItems: "center",
                              gap: 4,
                            }}
                          >
                            <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                              {p.name}
                            </span>
                            {p.annotated ? <CheckCircle2 size={12} color="#10b981" /> : null}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              {/* Right: Preview + Question + AI Draft + Save */}
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div
                  style={{
                    height: 175,
                    borderRadius: 10,
                    border: "1px solid var(--border)",
                    background: "var(--bg-input)",
                    display: "grid",
                    placeItems: "center",
                    overflow: "hidden",
                  }}
                >
                  {selectedPhoto ? (
                    <img
                      src={`/api/vlm/image?path=${encodeURIComponent(selectedPhoto.path)}`}
                      alt={selectedPhoto.name}
                      style={{ maxWidth: "100%", maxHeight: "100%", objectFit: "contain" }}
                    />
                  ) : (
                    <span className="muted">{tr("Wähle links ein Foto aus, um das Trainingsbeispiel zu erstellen.", "Select a photo on the left to create a training example.")}</span>
                  )}
                </div>

                <div className="field">
                  <label>{tr("Trainingsfrage zum Foto", "Training Prompt for Photo")}</label>
                  <input
                    type="text"
                    value={userPrompt}
                    onChange={(e) => setUserPrompt(e.target.value)}
                    placeholder={tr("Analysiere diesen Schaden vollständig...", "Analyze this damage in detail...")}
                  />
                </div>

                <div className="row" style={{ gap: 6 }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setAssistantText(currentUc?.response_template || "")}
                  >
                    <FileText size={12} /> {tr("Vorlage einfügen", "Insert Template")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-primary"
                    disabled={drafting || !selectedPhoto}
                    onClick={handleGenerateDraft}
                  >
                    <Sparkles size={12} /> {drafting ? tr("Erzeuge...", "Generating...") : tr("KI-Entwurf erzeugen", "Generate AI Draft")}
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    disabled={!selectedPhoto}
                    onClick={handleDeleteAnnotation}
                  >
                    <Trash2 size={12} /> {tr("Entfernen", "Remove")}
                  </button>
                </div>

                <div className="field">
                  <label>{tr("Gewünschte Modellantwort (Trainingsziel)", "Desired Model Response (Training Target)")}</label>
                  <textarea
                    rows={5}
                    value={assistantText}
                    onChange={(e) => setAssistantText(e.target.value)}
                    placeholder={tr("Was ist beschädigt, wie ist es passiert, was muss repariert werden, geschätzte Kosten...", "What is damaged, how it happened, required repairs, estimated cost...")}
                  />
                </div>

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!selectedPhoto}
                  onClick={handleSaveAnnotation}
                >
                  <Save size={14} /> {tr("Als Trainingsbeispiel speichern", "Save as Training Example")}
                </button>
              </div>
            </div>
          </div>

          {/* Bottom 2-Column: 2. Train VLM Model & 3. Test Trained Model */}
          <div style={{ display: "grid", gridTemplateColumns: "370px minmax(0, 1fr)", gap: 16, alignItems: "start" }}>
            {/* 2. VLM Training Config */}
            <div className="card">
              <div className="card-header">
                <h3>{tr("2. VLM-Modell trainieren (QLoRA)", "2. Train VLM Model (QLoRA)")}</h3>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setVlmQuant("4bit_nf4");
                    setVlmEpochs(3);
                    setVlmLr(0.00015);
                    setVlmGradAccum(4);
                    setVlmLoraR(16);
                    setVlmLoraAlpha(32);
                    setVlmMaxImg(512);
                    notify(tr("VLM Best-Practice-Werte gesetzt.", "VLM best-practice values applied."), "info");
                  }}
                >
                  <Sparkles size={12} /> Best Practice
                </button>
              </div>

              <div className="field">
                <label>
                  {tr("Bildmodell-Katalog (Gemma 4, Qwen VL, Ministral)", "Vision Model Catalog (Gemma 4, Qwen VL, Ministral)")}
                  <HelpTip text={tr("Multimodale Vision-Language-Modelle verstehen Fotos und erzeugen strukturierte Fachberichte.", "Multimodal vision-language models understand photos and generate structured technical reports.")} />
                </label>
                <select value={vlmModel} onChange={(e) => setVlmModel(e.target.value)}>
                  {vlmCatalog.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="field">
                <label>{tr("Oder beliebige Hugging-Face VLM-ID (optional)", "Or any Hugging Face VLM ID (optional)")}</label>
                <input
                  type="text"
                  value={vlmCustomModel}
                  onChange={(e) => setVlmCustomModel(e.target.value)}
                  placeholder={tr("z. B. google/gemma-4-E2B-it oder Qwen/Qwen2.5-VL-7B-Instruct", "e.g. google/gemma-4-E2B-it or Qwen/Qwen2.5-VL-7B-Instruct")}
                />
              </div>

              <div className="field">
                <label>{tr("Name des VLM-Adapters", "VLM Adapter Name")}</label>
                <input
                  type="text"
                  value={vlmAdapterName}
                  onChange={(e) => setVlmAdapterName(e.target.value)}
                />
              </div>

              <div className="grid-2" style={{ gap: 8 }}>
                <div className="field">
                  <label>{tr("Epochen", "Epochs")}</label>
                  <input type="number" min={1} max={20} value={vlmEpochs} onChange={(e) => setVlmEpochs(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>{tr("Lernrate", "Learning Rate")}</label>
                  <input type="number" step="0.00005" value={vlmLr} onChange={(e) => setVlmLr(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>LoRA r</label>
                  <input type="number" min={4} max={64} value={vlmLoraR} onChange={(e) => setVlmLoraR(Number(e.target.value))} />
                </div>
                <div className="field">
                  <label>{tr("Max Bildgröße (px)", "Max Image Size (px)")}</label>
                  <select value={vlmMaxImg} onChange={(e) => setVlmMaxImg(Number(e.target.value))}>
                    <option value={384}>{tr("384 px (schnell)", "384 px (fast)")}</option>
                    <option value={512}>{tr("512 px (Empfohlen)", "512 px (Recommended)")}</option>
                    <option value={768}>{tr("768 px (Details)", "768 px (Details)")}</option>
                  </select>
                </div>
              </div>

              <div className="row">
                <button
                  type="button"
                  className="btn btn-primary grow"
                  disabled={vlmRunning}
                  onClick={handleStartVlmTrain}
                >
                  <Play size={14} /> {tr("VLM-Training starten", "Start VLM Training")}
                </button>
                {vlmRunning ? (
                  <button
                    type="button"
                    className="btn btn-danger"
                    onClick={() => apiFetch("/api/vlm/train/stop", { method: "POST" })}
                  >
                    <Square size={13} /> {tr("Stopp", "Stop")}
                  </button>
                ) : null}
              </div>

              {vlmStatus && (vlmRunning || (vlmStatus.logs?.length ?? 0) > 0) ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="badge accent">{(vlmStatus.status || "idle").toUpperCase()}</span>
                    <span className="muted">
                      Step {vlmStatus.current_step || 0}/{vlmStatus.total_steps || 0}
                    </span>
                  </div>
                  <div className="console-box" style={{ maxHeight: 130 }}>
                    {(vlmStatus.logs || []).slice(-12).join("\n")}
                  </div>
                </div>
              ) : null}
            </div>

            {/* 3. Test Trained VLM Model */}
            <div className="card">
              <div className="card-header">
                <div>
                  <h3>{tr("3. 🔍 Trainiertes Modell testen (Foto hochladen)", "3. 🔍 Test Trained Model (Upload Photo)")}</h3>
                  <div className="muted">
                    {tr("Prüfe dein trainiertes VLM-Modell direkt an einem neuen Foto.", "Test your trained VLM model directly on a new photo.")}
                  </div>
                </div>
                <button type="button" className="btn btn-sm" onClick={loadVlmAdapters}>
                  <RefreshCw size={12} />
                </button>
              </div>

              <div className="row" style={{ alignItems: "flex-end" }}>
                <div className="field grow">
                  <label>{tr("Trainierter VLM-Adapter", "Trained VLM Adapter")}</label>
                  <select value={testAdapterPath} onChange={(e) => setTestAdapterPath(e.target.value)}>
                    <option value="">{tr("(Kein VLM-Adapter – nur gewähltes Basismodell)", "(No VLM adapter – selected base model only)")}</option>
                    {vlmAdapters.map((a) => (
                      <option key={a.name} value={a.path}>
                        ✨ {a.name} {a.base_model ? `(${a.base_model})` : ""}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field grow">
                  <label>{tr("Testfoto", "Test Photo")}</label>
                  <input
                    type="file"
                    accept="image/*"
                    onChange={(e) => setTestFile(e.target.files?.[0] || null)}
                  />
                </div>
              </div>

              <div className="field">
                <label>{tr("Frage / Zusatzinfos zum Foto (optional)", "Question / Additional Notes for Photo (optional)")}</label>
                <textarea
                  rows={2}
                  value={testPrompt}
                  onChange={(e) => setTestPrompt(e.target.value)}
                />
              </div>

              <button
                type="button"
                className="btn btn-primary"
                disabled={testing || !testFile}
                onClick={handleAnalyzePhoto}
              >
                <Search size={14} /> {testing ? tr("Analysiere Foto...", "Analyzing photo...") : tr("Foto jetzt analysieren", "Analyze Photo Now")}
              </button>

              <div
                className="entry-card"
                style={{ minHeight: 170, whiteSpace: "pre-wrap", fontSize: 13 }}
              >
                {testResult || (
                  <span className="muted">
                    {tr(
                      "Lade oben ein Testfoto hoch und klicke auf „Foto jetzt analysieren“.",
                      'Upload a test photo above and click "Analyze Photo Now".'
                    )}
                  </span>
                )}
              </div>
            </div>
          </div>
        </div>
      ) : (
        /* Sub-Tab 2: Image Classification */
        <div className="grid-2">
          <div className="card">
            <div className="card-header">
              <h3>{tr("1. Bild-Klassifikation trainieren", "1. Train Image Classification")}</h3>
              <button
                type="button"
                className="btn btn-sm"
                onClick={async () => {
                  try {
                    const res = await apiFetch<{ folder_path?: string }>("/api/vision/demo", {
                      method: "POST",
                    });
                    if (res.folder_path) setClsFolder(res.folder_path);
                    notify(tr("Demo-Bilddatensatz erstellt!", "Demo image dataset created!"), "success");
                  } catch (e) {
                    notify(String(e), "error");
                  }
                }}
              >
                {tr("✨ Demo-Datensatz", "✨ Demo Dataset")}
              </button>
            </div>

            <div className="row" style={{ alignItems: "flex-end" }}>
              <div className="field grow">
                <label>{tr("Bild-Ordner (Unterordner = Klassen)", "Image Folder (Subfolders = Classes)")}</label>
                <input
                  type="text"
                  value={clsFolder}
                  onChange={(e) => setClsFolder(e.target.value)}
                  placeholder={tr("z. B. C:\\AI\\training\\vision_daten", "e.g. C:\\AI\\training\\vision_data")}
                />
              </div>
              <button
                type="button"
                className="btn"
                onClick={() => pickFolder(clsFolder, setClsFolder)}
              >
                <FolderOpen size={14} color="#fbbf24" />
              </button>
              <button
                type="button"
                className="btn"
                onClick={async () => {
                  try {
                    const res = await apiFetch<{ total_images?: number; classes?: Record<string, number> }>(
                      "/api/vision/scan",
                      { method: "POST", body: JSON.stringify({ folder_path: clsFolder }) }
                    );
                    setClsScanInfo(res);
                    notify(tr(`${res.total_images || 0} Bilder gefunden.`, `${res.total_images || 0} images found.`), "success");
                  } catch (e) {
                    notify(String(e), "error");
                  }
                }}
              >
                {tr("Scannen", "Scan")}
              </button>
            </div>

            {clsScanInfo ? (
              <div className="muted">
                ✅ {clsScanInfo.total_images} {tr("Bilder · Klassen:", "Images · Classes:")}{" "}
                {Object.entries(clsScanInfo.classes || {})
                  .map(([k, v]) => `${k} (${v})`)
                  .join(", ")}
              </div>
            ) : null}

            <div className="grid-2" style={{ gap: 8 }}>
              <div className="field">
                <label>{tr("Modellname", "Model Name")}</label>
                <input type="text" value={clsModelName} onChange={(e) => setClsModelName(e.target.value)} />
              </div>
              <div className="field">
                <label>{tr("Architektur", "Architecture")}</label>
                <select value={clsArch} onChange={(e) => setClsArch(e.target.value)}>
                  {(systemInfo?.vision_architectures || [
                    { id: "resnet18", label: tr("ResNet-18 (Schnell)", "ResNet-18 (Fast)") },
                    { id: "efficientnet_b0", label: tr("EfficientNet-B0 (Genau)", "EfficientNet-B0 (Accurate)") },
                    { id: "mobilenet_v3_small", label: tr("MobileNetV3 (Ultra-kompakt)", "MobileNetV3 (Ultra-compact)") },
                  ]).map((a) => (
                    <option key={a.id} value={a.id}>
                      {a.label}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label>{tr("Epochen", "Epochs")}</label>
                <input type="number" min={1} max={100} value={clsEpochs} onChange={(e) => setClsEpochs(Number(e.target.value))} />
              </div>
            </div>

            <button
              type="button"
              className="btn btn-primary"
              onClick={async () => {
                try {
                  await apiFetch("/api/vision/train/start", {
                    method: "POST",
                    body: JSON.stringify({
                      folder_path: clsFolder,
                      model_name: clsModelName,
                      arch: clsArch,
                      epochs: clsEpochs,
                    }),
                  });
                  notify(tr("Klassifikations-Training gestartet!", "Classification training started!"), "success");
                  loadClsModels();
                } catch (e) {
                  notify(String(e), "error");
                }
              }}
            >
              <Play size={14} /> {tr("Klassifikation trainieren", "Train Classification")}
            </button>

            {clsStatus && (clsStatus.logs?.length ?? 0) > 0 ? (
              <div className="console-box" style={{ maxHeight: 140 }}>
                {(clsStatus.logs || []).slice(-10).join("\n")}
              </div>
            ) : null}
          </div>

          <div className="card">
            <div className="card-header">
              <h3>{tr("2. Gespeicherte Modelle & Live-Test", "2. Saved Models & Live Test")} ({clsModels.length})</h3>
              <button type="button" className="btn btn-sm" onClick={loadClsModels}>
                <RefreshCw size={12} />
              </button>
            </div>
            <div className="row">
              <select
                className="grow"
                value={clsTestModel}
                onChange={(e) => setClsTestModel(e.target.value)}
              >
                {clsModels.map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name} ({m.arch || "CNN"})
                  </option>
                ))}
              </select>
              <input
                type="file"
                accept="image/*"
                onChange={(e) => setClsTestFile(e.target.files?.[0] || null)}
              />
            </div>
            <button
              type="button"
              className="btn btn-primary"
              disabled={!clsTestModel || !clsTestFile}
              onClick={async () => {
                if (!clsTestFile) return;
                try {
                  const fd = new FormData();
                  fd.append("file", clsTestFile);
                  fd.append("model_name", clsTestModel);
                  const res = await apiFetch<Record<string, unknown>>("/api/vision/predict", {
                    method: "POST",
                    body: fd,
                  });
                  setClsTestResult(JSON.stringify(res, null, 2));
                } catch (e) {
                  notify(String(e), "error");
                }
              }}
            >
              <Upload size={14} /> {tr("Bild klassifizieren", "Classify Image")}
            </button>
            <div className="console-box" style={{ minHeight: 140 }}>
              {clsTestResult || tr("Noch keine Klassifikation ausgeführt.", "No classification run yet.")}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
