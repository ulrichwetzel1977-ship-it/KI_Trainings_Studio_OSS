import React, { useEffect, useState } from "react";
import {
  CheckCircle2,
  Download,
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
import type { SystemInfoResponse, WorkerNode } from "../api/types";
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

interface StructuredDamageFields {
  location?: string;
  damage_indicators?: string;
  parts?: string;
  work_done?: string;
  cost_estimate?: string;
}

interface ScannedPhoto {
  path: string;
  name: string;
  annotated?: boolean;
  user?: string;
  user_prompt?: string;
  assistant?: string;
  case_id?: string;
  case_title?: string;
  structured_fields?: StructuredDamageFields;
  source_report?: string;
}

interface VlmCaseItem {
  case_id: string;
  case_title: string;
  source_report?: string;
  photo_count: number;
  updated?: string;
  photos: ScannedPhoto[];
}

interface ReportImportStatus {
  status: string;
  case_id?: string;
  total_pages?: number;
  processed_items?: number;
  total_items?: number;
  vlm_examples_created?: number;
  text_examples_created?: number;
  extracted_photos?: number;
  output_text_dataset?: string;
  message?: string;
  error?: string | null;
  logs?: string[];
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
  current_epoch?: number;
  total_epochs?: number;
  latest_loss?: number | null;
  message?: string;
  error?: string | null;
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
  const [caseId, setCaseId] = useState("");
  const [fldLocation, setFldLocation] = useState("");
  const [fldIndicators, setFldIndicators] = useState("");
  const [fldParts, setFldParts] = useState("");
  const [fldWork, setFldWork] = useState("");
  const [fldCost, setFldCost] = useState("");
  const [cases, setCases] = useState<VlmCaseItem[]>([]);
  const [drafting, setDrafting] = useState(false);

  // --- Bulk Report Import (100+ page PDF/DOCX/TXT/MD + 30-40 photos) ---
  const [showReportImport, setShowReportImport] = useState(false);
  const [impCaseTitle, setImpCaseTitle] = useState("");
  const [impReportPath, setImpReportPath] = useState("");
  const [impReportFile, setImpReportFile] = useState<File | null>(null);
  const [impPhotoFolder, setImpPhotoFolder] = useState("");
  const [impExtractImgs, setImpExtractImgs] = useState(true);
  const [impAlsoTextDs, setImpAlsoTextDs] = useState(true);
  const [impUseLlm, setImpUseLlm] = useState(false);
  const [impLlmEndpoint, setImpLlmEndpoint] = useState("http://127.0.0.1:11434/v1");
  const [impLlmModel, setImpLlmModel] = useState("qwen3:8b");
  const [impStatus, setImpStatus] = useState<ReportImportStatus | null>(null);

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
  const [gpuWorkers, setGpuWorkers] = useState<WorkerNode[]>([]);
  const [vlmTarget, setVlmTarget] = useState<string>("local");
  const [vlmForwardHfToken, setVlmForwardHfToken] = useState(false);
  const [remoteVlmStatus, setRemoteVlmStatus] = useState<VlmTrainStatus | null>(null);
  const [pullingVlmAdapter, setPullingVlmAdapter] = useState(false);

  const [vlmAdapters, setVlmAdapters] = useState<VlmAdapter[]>([]);
  const [testAdapterPath, setTestAdapterPath] = useState("");
  const [testFiles, setTestFiles] = useState<File[]>([]);
  const [testConsolidate, setTestConsolidate] = useState(true);
  const [testPrompt, setTestPrompt] = useState("");
  const [testResult, setTestResult] = useState("");
  const [testPerPhoto, setTestPerPhoto] = useState<{ index: string; name: string; analysis: string }[]>([]);
  const [testing, setTesting] = useState(false);
  const [followupHistory, setFollowupHistory] = useState<{ role: "user" | "assistant"; content: string }[]>([]);
  const [followupInput, setFollowupInput] = useState("");
  const [followupBusy, setFollowupBusy] = useState(false);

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

  const loadCases = async (ucId?: string) => {
    const target = ucId || selectedUcId || "bootsschaden_gutachter";
    try {
      const res = await apiFetch<{ cases?: VlmCaseItem[] }>(`/api/vlm/cases?use_case_id=${encodeURIComponent(target)}`);
      setCases(Array.isArray(res.cases) ? res.cases : []);
    } catch {
      // ignore
    }
  };

  const loadGpuWorkers = async () => {
    try {
      const res = await apiFetch<WorkerNode[] | { workers?: WorkerNode[] }>("/api/workers");
      const raw = Array.isArray(res) ? res : res?.workers || [];
      setGpuWorkers(raw.filter((w) => !w.server_type || w.server_type === "studio_gpu"));
    } catch {
      // ignore
    }
  };

  useEffect(() => {
    loadUseCases();
    loadVlmAdapters();
    loadClsModels();
    loadCases();
    loadGpuWorkers();
    const poll = () => {
      apiFetch<VlmTrainStatus>("/api/vlm/train/status").then(setVlmStatus).catch(() => {});
      apiFetch<VlmTrainStatus>("/api/vision/train/status").then(setClsStatus).catch(() => {});
      apiFetch<ReportImportStatus>("/api/vlm/report-import/status").then(setImpStatus).catch(() => {});
    };
    poll();
    const t = window.setInterval(poll, 2500);
    return () => window.clearInterval(t);
  }, []);

  useEffect(() => {
    if (vlmTarget === "local") {
      setRemoteVlmStatus(null);
      return;
    }
    const pollRemote = () => {
      apiFetch<VlmTrainStatus>(`/api/workers/${encodeURIComponent(vlmTarget)}/vlm/train/status`)
        .then(setRemoteVlmStatus)
        .catch(() => {});
    };
    pollRemote();
    const t = window.setInterval(pollRemote, 2500);
    return () => window.clearInterval(t);
  }, [vlmTarget]);

  const currentUc = useCases.find((u) => u.id === selectedUcId);
  const effectiveVlmModel = vlmCustomModel.trim() || vlmModel;

  const handleSelectUc = (id: string) => {
    setSelectedUcId(id);
    loadCases(id);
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
      const res = await apiFetch<{ photos?: ScannedPhoto[]; images?: ScannedPhoto[] }>("/api/vlm/scan", {
        method: "POST",
        body: JSON.stringify({
          folder_path: photoFolder.trim(),
          use_case_id: selectedUcId || "bootsschaden_gutachter",
        }),
      });
      const list = res.photos || res.images || [];
      setPhotos(list);
      if (list.length > 0) {
        selectPhoto(list[0]);
      }
      loadCases();
      notify(tr(`${list.length} Fotos geladen.`, `${list.length} photos loaded.`), "success");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const selectPhoto = (p: ScannedPhoto) => {
    setSelectedPhoto(p);
    setUserPrompt(p.user || p.user_prompt || currentUc?.default_prompt || "");
    setAssistantText(p.assistant || "");
    setCaseId(p.case_title || p.case_id || "");
    const sf = p.structured_fields || {};
    setFldLocation(sf.location || "");
    setFldIndicators(sf.damage_indicators || "");
    setFldParts(sf.parts || "");
    setFldWork(sf.work_done || "");
    setFldCost(sf.cost_estimate || "");
  };

  const applyStructuredFieldsToText = () => {
    const blocks = [
      `### 1. Betroffenes Bauteil & Position\n${fldLocation.trim() || "–"}`,
      `### 2. Schadensbild & Indikatoren\n${fldIndicators.trim() || "–"}`,
      `### 3. Betroffene / ersetzte Teile\n${fldParts.trim() || "–"}`,
      `### 4. Durchgeführte / erforderliche Arbeiten\n${fldWork.trim() || "–"}`,
      `### 5. Kosten & Bewertung\n${fldCost.trim() || "–"}`,
    ];
    setAssistantText(blocks.join("\n\n"));
  };

  const handleStartReportImport = async () => {
    if (!impReportFile && !impReportPath.trim()) {
      return notify(
        tr("Bitte eine Gutachten-Datei (PDF/DOCX/TXT/MD) hochladen oder den Dateipfad angeben.", "Please upload a report file (PDF/DOCX/TXT/MD) or enter a file path."),
        "error"
      );
    }
    try {
      const uc = selectedUcId || "bootsschaden_gutachter";
      if (impReportFile) {
        const fd = new FormData();
        fd.append("file", impReportFile);
        fd.append("use_case_id", uc);
        fd.append("case_id", impCaseTitle.trim() || impReportFile.name.replace(/\.[^.]+$/, ""));
        fd.append("case_title", impCaseTitle.trim() || impReportFile.name.replace(/\.[^.]+$/, ""));
        fd.append("photo_folder", impPhotoFolder.trim() || photoFolder.trim());
        fd.append("extract_embedded_images", String(impExtractImgs));
        fd.append("also_create_text_dataset", String(impAlsoTextDs));
        fd.append("use_llm_refine", String(impUseLlm));
        fd.append("llm_endpoint", impLlmEndpoint.trim());
        fd.append("llm_model", impLlmModel.trim());
        fd.append("system_prompt", currentUc?.system_prompt || "");
        await apiFetch("/api/vlm/report-import/upload", { method: "POST", body: fd });
      } else {
        await apiFetch("/api/vlm/report-import/start", {
          method: "POST",
          body: JSON.stringify({
            use_case_id: uc,
            case_id: impCaseTitle.trim(),
            case_title: impCaseTitle.trim(),
            report_path: impReportPath.trim(),
            photo_folder: impPhotoFolder.trim() || photoFolder.trim(),
            extract_embedded_images: impExtractImgs,
            also_create_text_dataset: impAlsoTextDs,
            use_llm_refine: impUseLlm,
            llm_endpoint: impLlmEndpoint.trim(),
            llm_model: impLlmModel.trim(),
            system_prompt: currentUc?.system_prompt || "",
          }),
        });
      }
      notify(tr("Gutachten-Import gestartet – Live-Fortschritt siehe Protokoll unten!", "Report import started – see live log below!"), "success");
    } catch (e) {
      notify(String(e), "error");
    }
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
    let finalAssistant = assistantText.trim();
    if (!finalAssistant && (fldLocation || fldIndicators || fldParts || fldWork || fldCost)) {
      finalAssistant = [
        `### 1. Betroffenes Bauteil & Position\n${fldLocation.trim() || "–"}`,
        `### 2. Schadensbild & Indikatoren\n${fldIndicators.trim() || "–"}`,
        `### 3. Betroffene / ersetzte Teile\n${fldParts.trim() || "–"}`,
        `### 4. Durchgeführte / erforderliche Arbeiten\n${fldWork.trim() || "–"}`,
        `### 5. Kosten & Bewertung\n${fldCost.trim() || "–"}`,
      ].join("\n\n");
      setAssistantText(finalAssistant);
    }
    if (!selectedPhoto || !finalAssistant) {
      return notify(tr("Bitte ein Foto wählen und Schadensdetails oder Gutachten-Antwort eingeben.", "Please select a photo and enter damage details or report answer."), "error");
    }
    const sf: StructuredDamageFields = {
      location: fldLocation.trim(),
      damage_indicators: fldIndicators.trim(),
      parts: fldParts.trim(),
      work_done: fldWork.trim(),
      cost_estimate: fldCost.trim(),
    };
    try {
      await apiFetch("/api/vlm/annotations", {
        method: "POST",
        body: JSON.stringify({
          use_case_id: selectedUcId || "bootsschaden_gutachter",
          image_path: selectedPhoto.path,
          user_prompt: userPrompt.trim() || currentUc?.default_prompt || tr("Analysiere dieses Bild.", "Analyze this image."),
          assistant: finalAssistant,
          system_prompt: currentUc?.system_prompt || "",
          case_id: caseId.trim(),
          case_title: caseId.trim(),
          structured_fields: sf,
        }),
      });
      setPhotos((prev) =>
        prev.map((x) =>
          x.path === selectedPhoto.path
            ? { ...x, annotated: true, user: userPrompt, user_prompt: userPrompt, assistant: finalAssistant, case_id: caseId.trim(), case_title: caseId.trim(), structured_fields: sf }
            : x
        )
      );
      loadUseCases();
      loadCases();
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
    const payload = {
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
      forward_hf_token: vlmTarget !== "local" ? vlmForwardHfToken : false,
    };
    try {
      if (vlmTarget === "local") {
        await apiFetch("/api/vlm/train/start", {
          method: "POST",
          body: JSON.stringify(payload),
        });
        notify(tr("Lokales VLM-Training gestartet!", "Local VLM training started!"), "success");
        loadVlmAdapters();
      } else {
        const w = gpuWorkers.find((x) => x.id === vlmTarget);
        notify(
          tr(`Übertrage Fotos & starte VLM-Training auf ${w?.name || "GPU-Server"}...`, `Uploading photos & starting VLM training on ${w?.name || "GPU server"}...`),
          "info"
        );
        const res = await apiFetch<{ status?: VlmTrainStatus }>(
          `/api/workers/${encodeURIComponent(vlmTarget)}/vlm/train/start`,
          {
            method: "POST",
            body: JSON.stringify(payload),
          }
        );
        if (res?.status) setRemoteVlmStatus(res.status);
        notify(
          tr(`Remote-VLM-Training auf ${w?.name || "GPU-Server"} gestartet!`, `Remote VLM training started on ${w?.name || "GPU server"}!`),
          "success"
        );
      }
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleStopVlmTrain = async () => {
    try {
      if (vlmTarget === "local") {
        await apiFetch("/api/vlm/train/stop", { method: "POST" });
      } else {
        await apiFetch(`/api/workers/${encodeURIComponent(vlmTarget)}/vlm/train/stop`, { method: "POST" });
      }
      notify(tr("Stopp-Signal gesendet.", "Stop signal sent."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handlePullRemoteVlmAdapter = async () => {
    if (vlmTarget === "local") return;
    const name = vlmAdapterName.trim() || "vlm_adapter_v1";
    setPullingVlmAdapter(true);
    try {
      await apiFetch(`/api/workers/${encodeURIComponent(vlmTarget)}/vlm/adapters/${encodeURIComponent(name)}/pull`, {
        method: "POST",
      });
      await loadVlmAdapters();
      notify(
        tr(`VLM-Adapter '${name}' vom GPU-Server heruntergeladen! Jetzt unter „3. Testen“ auswählbar.`, `VLM adapter '${name}' downloaded from GPU server! Now selectable under "3. Test".`),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setPullingVlmAdapter(false);
    }
  };

  const handleAnalyzePhoto = async () => {
    if (testFiles.length === 0) return notify(tr("Bitte mindestens ein Testfoto auswählen (auch 30–40 Fotos möglich).", "Please select at least one test photo (up to 40 photos supported)."), "error");
    setTesting(true);
    setFollowupHistory([]);
    try {
      const fd = new FormData();
      testFiles.forEach((f) => fd.append("files", f));
      fd.append("base_model", effectiveVlmModel);
      if (testAdapterPath) fd.append("adapter_path", testAdapterPath);
      fd.append("prompt", testPrompt.trim() || currentUc?.default_prompt || tr("Analysiere dieses Schadensfoto detailliert: Bauteil, Position, Schadensindikatoren, betroffene Teile, erforderliche Arbeiten und Kosten.", "Analyze this damage photo in detail: part, location, indicators, affected parts, required work, and cost."));
      fd.append("system_prompt", currentUc?.system_prompt || "");
      fd.append("consolidate", String(testConsolidate));
      const res = await apiFetch<{
        reply?: string;
        consolidated_report?: string;
        per_photo?: { index: string; name: string; analysis: string }[];
      }>("/api/vlm/analyze-multi", { method: "POST", body: fd });
      setTestResult(res.consolidated_report || res.reply || "");
      setTestPerPhoto(res.per_photo || []);
      notify(
        tr(`${testFiles.length} Foto(s) analysiert – du kannst jetzt direkt Rückfragen stellen!`, `${testFiles.length} photo(s) analyzed – you can now ask follow-up questions!`),
        "success"
      );
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setTesting(false);
    }
  };

  const handleFollowup = async () => {
    const q = followupInput.trim();
    if (!q || !testResult) return;
    setFollowupBusy(true);
    setFollowupInput("");
    const fullContext = [
      testResult,
      ...testPerPhoto.map((p) => `### Foto ${p.index} (${p.name})\n${p.analysis}`),
    ].join("\n\n");
    const nextHist = [...followupHistory, { role: "user" as const, content: q }];
    setFollowupHistory(nextHist);
    try {
      const res = await apiFetch<{ reply?: string }>("/api/vlm/followup", {
        method: "POST",
        body: JSON.stringify({
          base_model: effectiveVlmModel,
          adapter_path: testAdapterPath,
          report_context: fullContext,
          history: followupHistory,
          question: q,
          system_prompt: currentUc?.system_prompt || "",
        }),
      });
      setFollowupHistory([...nextHist, { role: "assistant", content: res.reply || "" }]);
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setFollowupBusy(false);
    }
  };

  const activeVlmStatus = vlmTarget === "local" ? vlmStatus : remoteVlmStatus;
  const vlmRunning = Boolean(
    activeVlmStatus && ["loading", "training", "saving"].includes(activeVlmStatus.status || "")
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

          {/* 1A. Bulk Import for 100-500+ Page Damage Reports (PDF/DOCX/TXT/MD) + 30-40 Case Photos */}
          <div className="card">
            <div className="card-header">
              <div>
                <h3>{tr("📄 Langes Gutachten & Schadensfall importieren (PDF / DOCX / TXT / MD · 100+ Seiten)", "📄 Import Long Expert Report & Damage Case (PDF / DOCX / TXT / MD · 100+ Pages)")}</h3>
                <div className="muted">
                  {tr(
                    "Zerlegt mehrhundertseitige Gutachten automatisch in Abschnitte, extrahiert eingebettete Fotos (oder ordnet 30–40 Fotos aus einem Ordner zu) und erzeugt fertige VLM- & Text-LLM-Trainingsdaten.",
                    "Automatically chunks 100+ page reports, extracts embedded photos (or pairs 30–40 photos from a folder), and generates ready-to-train VLM & Text-LLM datasets."
                  )}
                </div>
              </div>
              <button
                type="button"
                className="btn btn-sm btn-primary"
                onClick={() => setShowReportImport((v) => !v)}
              >
                <Upload size={13} /> {showReportImport ? tr("Zuklappen", "Hide") : tr("Gutachten importieren", "Import Report")}
              </button>
            </div>

            {showReportImport ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div className="grid-2" style={{ gap: 10 }}>
                  <div className="field">
                    <label>{tr("Fall-Name / Schadensfall-ID (gruppiert alle 30–40 Fotos)", "Case Name / ID (groups all 30–40 photos)")}</label>
                    <input
                      type="text"
                      value={impCaseTitle}
                      onChange={(e) => setImpCaseTitle(e.target.value)}
                      placeholder={tr("z. B. Fall_2026_01_Bootsschaden_Steuerbord", "e.g. Case_2026_01_Hull_Damage")}
                    />
                  </div>
                  <div className="field">
                    <label>{tr("Gutachten-Datei hochladen (PDF, DOCX, TXT, MD)", "Upload Report File (PDF, DOCX, TXT, MD)")}</label>
                    <input
                      type="file"
                      accept=".pdf,.docx,.txt,.md,.markdown"
                      onChange={(e) => setImpReportFile(e.target.files?.[0] || null)}
                    />
                  </div>
                </div>

                <div className="grid-2" style={{ gap: 10 }}>
                  <div className="field">
                    <label>{tr("Oder lokaler Dateipfad (ideal für sehr große 300-Seiten-PDFs)", "Or Local File Path (ideal for huge 300-page PDFs)")}</label>
                    <input
                      type="text"
                      value={impReportPath}
                      onChange={(e) => setImpReportPath(e.target.value)}
                      placeholder={tr("z. B. E:\\Gutachten\\Schadensgutachten_2026.pdf", "e.g. C:\\Reports\\Damage_Report_2026.pdf")}
                    />
                  </div>
                  <div className="row" style={{ alignItems: "flex-end", gap: 6 }}>
                    <div className="field grow">
                      <label>{tr("Zugehöriger Foto-Ordner (optional, z. B. 30–40 Schadensfotos)", "Associated Photo Folder (optional, e.g. 30–40 photos)")}</label>
                      <input
                        type="text"
                        value={impPhotoFolder}
                        onChange={(e) => setImpPhotoFolder(e.target.value)}
                        placeholder={tr("Leer = nur eingebettete Fotos oder Ordner unten", "Empty = embedded photos or folder below")}
                      />
                    </div>
                    <button type="button" className="btn btn-sm" onClick={() => pickFolder(impPhotoFolder, setImpPhotoFolder)}>
                      <FolderOpen size={13} color="#fbbf24" />
                    </button>
                  </div>
                </div>

                <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
                  <label className="checkbox-row">
                    <input type="checkbox" checked={impExtractImgs} onChange={(e) => setImpExtractImgs(e.target.checked)} />
                    <span>{tr("Eingebettete Fotos aus PDF/DOCX automatisch extrahieren", "Auto-extract embedded photos from PDF/DOCX")}</span>
                  </label>
                  <label className="checkbox-row">
                    <input type="checkbox" checked={impAlsoTextDs} onChange={(e) => setImpAlsoTextDs(e.target.checked)} />
                    <span>{tr("Zusätzlich komplettes Gutachten als Text-LLM-Datensatz (.jsonl) erzeugen", "Also create full text-report dataset (.jsonl) for Text-LLM")}</span>
                  </label>
                  <label className="checkbox-row">
                    <input type="checkbox" checked={impUseLlm} onChange={(e) => setImpUseLlm(e.target.checked)} />
                    <span>{tr("Abschnitte per lokalem LLM (Ollama / LM Studio) verfeinern", "Refine chunks using local LLM (Ollama / LM Studio)")}</span>
                  </label>
                </div>

                {impUseLlm ? (
                  <div className="grid-2" style={{ gap: 10 }}>
                    <div className="field">
                      <label>LLM Endpoint (Ollama / LM Studio)</label>
                      <input type="text" value={impLlmEndpoint} onChange={(e) => setImpLlmEndpoint(e.target.value)} />
                    </div>
                    <div className="field">
                      <label>{tr("LLM Modell-ID", "LLM Model ID")}</label>
                      <input type="text" value={impLlmModel} onChange={(e) => setImpLlmModel(e.target.value)} />
                    </div>
                  </div>
                ) : null}

                <div className="row">
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={impStatus?.status === "running"}
                    onClick={handleStartReportImport}
                  >
                    <Play size={14} /> {impStatus?.status === "running" ? tr("Import läuft...", "Importing...") : tr("Gutachten & Fotos jetzt importieren", "Import Report & Photos Now")}
                  </button>
                  {impStatus?.status === "running" ? (
                    <button
                      type="button"
                      className="btn btn-danger btn-sm"
                      onClick={() => apiFetch("/api/vlm/report-import/stop", { method: "POST" })}
                    >
                      <Square size={12} /> {tr("Stopp", "Stop")}
                    </button>
                  ) : null}
                  {impStatus && impStatus.status !== "idle" ? (
                    <span className="muted" style={{ fontSize: 12 }}>
                      {impStatus.total_pages || 0} {tr("Seiten", "pages")} · {impStatus.vlm_examples_created || 0} VLM · {impStatus.text_examples_created || 0} Text
                      {impStatus.output_text_dataset ? ` (${impStatus.output_text_dataset})` : ""}
                    </span>
                  ) : null}
                </div>

                {impStatus && (impStatus.logs?.length ?? 0) > 0 ? (
                  <div className="console-box" style={{ maxHeight: 140 }}>
                    {(impStatus.logs || []).slice(-18).join("\n")}
                  </div>
                ) : null}
              </div>
            ) : null}

            {/* Saved Damage Cases Overview */}
            {cases.length > 0 ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 4 }}>
                <div className="muted" style={{ fontSize: 12, fontWeight: 600 }}>
                  {tr("Gespeicherte Schadensfälle (Klick lädt alle Fotos des Falls in den Editor):", "Saved Damage Cases (click to load all case photos into editor):")}
                </div>
                <div className="chip-grid">
                  {cases.map((c) => (
                    <button
                      key={c.case_id}
                      type="button"
                      className="btn btn-sm"
                      onClick={() => {
                        setPhotos(c.photos || []);
                        if (c.photos?.length > 0) selectPhoto(c.photos[0]);
                        notify(tr(`Fall „${c.case_title}“ (${c.photo_count} Fotos) geladen.`, `Case "${c.case_title}" (${c.photo_count} photos) loaded.`), "info");
                      }}
                    >
                      📁 {c.case_title} ({c.photo_count} {tr("Fotos", "photos")})
                    </button>
                  ))}
                </div>
              </div>
            ) : null}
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

                <div className="grid-2" style={{ gap: 8 }}>
                  <div className="field">
                    <label>{tr("Schadensfall / Gutachten-ID (für 30–40 Fotos)", "Damage Case / Report ID (for 30–40 photos)")}</label>
                    <input
                      type="text"
                      value={caseId}
                      onChange={(e) => setCaseId(e.target.value)}
                      placeholder={tr("z. B. Fall_2026_01_Steuerbord", "e.g. Case_2026_01_Hull")}
                    />
                  </div>
                  <div className="field">
                    <label>{tr("Wo ist der Schaden? (Bauteil & Position)", "Where is the damage? (Part & Location)")}</label>
                    <input
                      type="text"
                      value={fldLocation}
                      onChange={(e) => setFldLocation(e.target.value)}
                      placeholder={tr("z. B. Steuerbord-Rumpf, Bugbereich unten", "e.g. Starboard hull, lower bow")}
                    />
                  </div>
                </div>

                <div className="grid-2" style={{ gap: 8 }}>
                  <div className="field">
                    <label>{tr("Schadensbild & Indikatoren", "Damage Pattern & Indicators")}</label>
                    <input
                      type="text"
                      value={fldIndicators}
                      onChange={(e) => setFldIndicators(e.target.value)}
                      placeholder={tr("z. B. Gelcoat-Riss 25 cm, Delamination, Feuchtigkeit", "e.g. 25 cm gelcoat crack, delamination")}
                    />
                  </div>
                  <div className="field">
                    <label>{tr("Betroffene / ersetzte Teile", "Affected / Replaced Parts")}</label>
                    <input
                      type="text"
                      value={fldParts}
                      onChange={(e) => setFldParts(e.target.value)}
                      placeholder={tr("z. B. GFK-Laminat, Relingstütze, Dichtung", "e.g. fiberglass mat, stanchion, seal")}
                    />
                  </div>
                </div>

                <div className="grid-2" style={{ gap: 8 }}>
                  <div className="field">
                    <label>{tr("Durchgeführte / erforderliche Arbeiten", "Work Performed / Required Repairs")}</label>
                    <input
                      type="text"
                      value={fldWork}
                      onChange={(e) => setFldWork(e.target.value)}
                      placeholder={tr("z. B. Ausschleifen, 3 Lagen laminieren, Gelcoat-Finish", "e.g. grind out, laminate 3 layers, gelcoat finish")}
                    />
                  </div>
                  <div className="field">
                    <label>{tr("Kosten / Aufwand / Bewertung", "Cost / Effort / Assessment")}</label>
                    <input
                      type="text"
                      value={fldCost}
                      onChange={(e) => setFldCost(e.target.value)}
                      placeholder={tr("z. B. 1.800 – 2.400 €, ca. 14 Std.", "e.g. €1,800 – €2,400, approx. 14 hrs")}
                    />
                  </div>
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

                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={applyStructuredFieldsToText}
                  >
                    📝 {tr("Struktur übernehmen", "Apply Structure")}
                  </button>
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
                <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
                  <label style={{ marginBottom: 0 }}>
                    {tr("Ziel-GPU / Server", "Target GPU / Server")}
                    <HelpTip
                      text={tr(
                        "Wähle zwischen deiner lokalen GPU oder einem entfernten KI GPU-Node im Netzwerk. Fotos und Annotationen werden automatisch verschlüsselt/per Token an den Server übertragen.",
                        "Choose between your local GPU or a remote KI GPU-Node on your network. Photos and annotations are transferred automatically to the server."
                      )}
                    />
                  </label>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={loadGpuWorkers}
                    title={tr("GPU-Server-Liste aktualisieren", "Refresh GPU server list")}
                  >
                    <RefreshCw size={11} />
                  </button>
                </div>
                <select value={vlmTarget} onChange={(e) => setVlmTarget(e.target.value)}>
                  <option value="local">🖥️ {tr("Lokal (Dieser PC)", "Local (This PC)")}</option>
                  {gpuWorkers.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.online ? "🟢" : "🔴"} {w.name}
                      {w.gpu_name ? ` (${w.gpu_name}${w.vram_total_gb ? ` · ${w.vram_total_gb} GB` : ""})` : ""}
                    </option>
                  ))}
                </select>
                {vlmTarget !== "local" ? (
                  <label className="row" style={{ gap: 6, marginTop: 6, fontSize: 12, cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={vlmForwardHfToken}
                      onChange={(e) => setVlmForwardHfToken(e.target.checked)}
                    />
                    <span>
                      {tr(
                        "HF-Token an GPU-Server mitübertragen (Opt-in – wird dort nicht gespeichert)",
                        "Forward HF token to GPU server (opt-in – not persisted there)"
                      )}
                    </span>
                  </label>
                ) : null}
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
                    onClick={handleStopVlmTrain}
                  >
                    <Square size={13} /> {tr("Stopp", "Stop")}
                  </button>
                ) : null}
              </div>

              {vlmTarget !== "local" && activeVlmStatus?.status && ["completed", "stopped"].includes(activeVlmStatus.status) ? (
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={pullingVlmAdapter}
                  onClick={handlePullRemoteVlmAdapter}
                >
                  <Download size={13} />{" "}
                  {pullingVlmAdapter
                    ? tr("Lade VLM-Adapter herunter...", "Downloading VLM adapter...")
                    : tr("Fertigen VLM-Adapter vom GPU-Server abholen", "Download finished VLM adapter from GPU server")}
                </button>
              ) : null}

              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className={`badge ${activeVlmStatus?.status === "error" ? "red" : vlmRunning ? "green" : "accent"}`}>
                    {(activeVlmStatus?.status || "idle").toUpperCase()}
                    {vlmTarget !== "local" ? " · REMOTE" : ""}
                  </span>
                  <span className="muted">
                    Step {activeVlmStatus?.current_step || 0}/{activeVlmStatus?.total_steps || 0}
                    {activeVlmStatus?.latest_loss != null ? ` · Loss ${activeVlmStatus.latest_loss}` : ""}
                  </span>
                </div>
                {activeVlmStatus?.error ? (
                  <div style={{ color: "#fca5a5", fontSize: 12 }}>{activeVlmStatus.error}</div>
                ) : null}
                <div className="console-box" style={{ maxHeight: 160, minHeight: 80 }}>
                  {(activeVlmStatus?.logs && activeVlmStatus.logs.length > 0)
                    ? activeVlmStatus.logs.slice(-20).join("\n")
                    : tr("Noch keine VLM-Trainingsprotokolle in dieser Sitzung.", "No VLM training logs yet in this session.")}
                </div>
              </div>
            </div>

            {/* 3. Test Trained VLM Model (Multi-Photo + Follow-up Q&A) */}
            <div className="card">
              <div className="card-header">
                <div>
                  <h3>{tr("3. 🔍 Trainiertes Modell testen (1–40 Fotos & Nachfragen)", "3. 🔍 Test Trained Model (1–40 Photos & Follow-up Q&A)")}</h3>
                  <div className="muted">
                    {tr("Lade ein oder mehrere Schadensfotos hoch, erstelle ein Gesamt-Gutachten und stelle gezielte Rückfragen an die KI.", "Upload one or multiple damage photos, generate a consolidated report, and ask targeted follow-up questions.")}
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
                  <label>{tr(`Testfotos (${testFiles.length} gewählt · bis 40 möglich)`, `Test Photos (${testFiles.length} selected · up to 40)`)}</label>
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    onChange={(e) => setTestFiles(Array.from(e.target.files || []).slice(0, 40))}
                  />
                </div>
              </div>

              <label className="checkbox-row">
                <input type="checkbox" checked={testConsolidate} onChange={(e) => setTestConsolidate(e.target.checked)} />
                <span>{tr("Bei mehreren Fotos automatisch ein konsolidiertes Gesamt-Gutachten erstellen", "Automatically synthesize a consolidated expert report for multiple photos")}</span>
              </label>

              <div className="field">
                <label>{tr("Frage / Prüfanweisung zu den Fotos", "Question / Inspection Prompt for Photos")}</label>
                <textarea
                  rows={2}
                  value={testPrompt}
                  onChange={(e) => setTestPrompt(e.target.value)}
                />
              </div>

              <button
                type="button"
                className="btn btn-primary"
                disabled={testing || testFiles.length === 0}
                onClick={handleAnalyzePhoto}
              >
                <Search size={14} />{" "}
                {testing
                  ? tr(`Analysiere ${testFiles.length} Foto(s)...`, `Analyzing ${testFiles.length} photo(s)...`)
                  : tr(`${testFiles.length || 1} Foto(s) jetzt analysieren`, `Analyze ${testFiles.length || 1} Photo(s) Now`)}
              </button>

              <div
                className="entry-card"
                style={{ minHeight: 160, maxHeight: 340, overflowY: "auto", whiteSpace: "pre-wrap", fontSize: 13 }}
              >
                {testResult || (
                  <span className="muted">
                    {tr(
                      "Lade oben 1 bis 40 Testfotos hoch und klicke auf „Foto(s) jetzt analysieren“.",
                      'Upload 1 to 40 test photos above and click "Analyze Photo(s) Now".'
                    )}
                  </span>
                )}
              </div>

              {testPerPhoto.length > 1 ? (
                <details style={{ marginTop: 4 }}>
                  <summary style={{ cursor: "pointer", fontSize: 12.5, fontWeight: 600 }}>
                    {tr(`Einzelbefunde je Foto anzeigen (${testPerPhoto.length} Fotos)`, `Show per-photo findings (${testPerPhoto.length} photos)`)}
                  </summary>
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 8, maxHeight: 260, overflowY: "auto" }}>
                    {testPerPhoto.map((p) => (
                      <div key={p.index} className="entry-card" style={{ fontSize: 12, whiteSpace: "pre-wrap" }}>
                        <strong>Foto {p.index}: {p.name}</strong>
                        <div style={{ marginTop: 4 }}>{p.analysis}</div>
                      </div>
                    ))}
                  </div>
                </details>
              ) : null}

              {/* Interactive Follow-up Q&A to verify if the model really recognized details */}
              {testResult ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 8, marginTop: 6, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                  <strong style={{ fontSize: 12.5 }}>
                    💬 {tr("Direkt nachfragen (Prüf-Chat zum erkannten Schaden)", "Ask Follow-up Questions (Verify Model Recognition)")}
                  </strong>
                  {followupHistory.length > 0 ? (
                    <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 200, overflowY: "auto" }}>
                      {followupHistory.map((m, i) => (
                        <div
                          key={i}
                          className="entry-card"
                          style={{
                            fontSize: 12.5,
                            whiteSpace: "pre-wrap",
                            borderColor: m.role === "user" ? "rgba(99,102,241,0.45)" : "rgba(16,185,129,0.4)",
                          }}
                        >
                          <strong>{m.role === "user" ? tr("Du", "You") : tr("KI-Modell", "AI Model")}:</strong> {m.content}
                        </div>
                      ))}
                    </div>
                  ) : null}
                  <div className="row">
                    <input
                      type="text"
                      className="grow"
                      value={followupInput}
                      onChange={(e) => setFollowupInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && !e.shiftKey) {
                          e.preventDefault();
                          handleFollowup();
                        }
                      }}
                      placeholder={tr("z. B. Erkennst du den Riss auf Foto 3? Welche Ersatzteile & Arbeiten fehlen?", "e.g. Do you see the crack in photo 3? Which parts & repairs are missing?")}
                    />
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      disabled={followupBusy || !followupInput.trim()}
                      onClick={handleFollowup}
                    >
                      {followupBusy ? "..." : tr("Fragen", "Ask")}
                    </button>
                  </div>
                </div>
              ) : null}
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
                  placeholder={tr("z. B. E:\\KI\\training\\vision_daten", "e.g. E:\\AI\\training\\vision_data")}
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
