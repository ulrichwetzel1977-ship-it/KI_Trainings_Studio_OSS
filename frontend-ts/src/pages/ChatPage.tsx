import React, { useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Cpu,
  Send,
  Square,
  Trash2,
} from "lucide-react";
import { apiFetch } from "../api/client";
import type {
  AdapterItem,
  DatasetInfo,
  DatasetQueryResponse,
  LocalModelItem,
  SystemInfoResponse,
} from "../api/types";
import { useToast } from "../components/ToastProvider";
import { PageHelpButton } from "../components/HelpSystem";
import { useI18n } from "../i18n/I18nProvider";

interface ChatTurn {
  id: number;
  question: string;
  reply: string;
  baseReply?: string | null;
  hasAdapter?: boolean;
  contextCount?: number;
  contextDataset?: string;
}

interface ChatPageProps {
  adapters: AdapterItem[];
  datasets: DatasetInfo[];
  localModels: LocalModelItem[];
  systemInfo?: SystemInfoResponse;
}

export const ChatPage: React.FC<ChatPageProps> = ({
  adapters,
  datasets,
  localModels,
  systemInfo,
}) => {
  const { notify } = useToast();
  const { t, tr } = useI18n();
  const [adapterPath, setAdapterPath] = useState("");
  const [baseModel, setBaseModel] = useState("");
  const [temperature, setTemperature] = useState(0.3);
  const [maxTokens, setMaxTokens] = useState(300);
  const [compareBase, setCompareBase] = useState(true);
  const [knowledgeDataset, setKnowledgeDataset] = useState("");
  const [systemPrompt, setSystemPrompt] = useState("");

  const [input, setInput] = useState("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadedInfo, setLoadedInfo] = useState<{
    loaded?: boolean;
    base_model?: string;
  } | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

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
  const allBaseOptions = [
    ...localModels.map((lm) => ({ id: lm.id, label: `💾 ${lm.id} (${lm.size_gb} GB)` })),
    ...presetModels
      .filter((pm) => !localIdSet.has(pm.id))
      .map((m) => ({ id: m.id, label: m.label })),
  ];

  useEffect(() => {
    if (!baseModel && allBaseOptions.length > 0) {
      setBaseModel(allBaseOptions[0].id);
    }
  }, [allBaseOptions.length, baseModel]);

  useEffect(() => {
    apiFetch<{ loaded?: boolean; base_model?: string }>("/api/chat/status")
      .then(setLoadedInfo)
      .catch(() => {});
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns, loading]);

  const handleSelectAdapter = (path: string) => {
    setAdapterPath(path);
    const found = adapters.find((a) => a.path === path);
    if (found?.base_model) {
      setBaseModel(found.base_model);
    }
  };

  const handleSend = async () => {
    const q = input.trim();
    if (!q || loading) return;
    if (!baseModel) {
      notify(tr("Bitte zuerst ein Basismodell auswählen.", "Please select a base model first."), "error");
      return;
    }

    setInput("");
    setLoading(true);
    try {
      // Optional: retrieve top 3 matching knowledge entries from assigned dataset
      let contextBlock = "";
      let contextCount = 0;
      if (knowledgeDataset) {
        try {
          const qs = new URLSearchParams({
            q: q.split(/\s+/).slice(0, 6).join(" "),
            field: "all",
            page: "1",
            page_size: "3",
          });
          const res = await apiFetch<DatasetQueryResponse>(
            `/api/datasets/${encodeURIComponent(knowledgeDataset)}/query?${qs.toString()}`
          );
          if (res.rows && res.rows.length > 0) {
            contextCount = res.rows.length;
            contextBlock =
              tr(
                `Nutze diese relevanten Wissenselemente aus '${knowledgeDataset}' zur Beantwortung:\n\n`,
                `Use these relevant knowledge entries from '${knowledgeDataset}' to answer:\n\n`
              ) +
              res.rows
                .map(
                  (r, i) =>
                    tr(
                      `[Wissen ${i + 1}]\nFrage: ${r.user.slice(0, 280)}\nAntwort: ${r.assistant.slice(0, 650)}`,
                      `[Knowledge ${i + 1}]\nQuestion: ${r.user.slice(0, 280)}\nAnswer: ${r.assistant.slice(0, 650)}`
                    )
                )
                .join("\n\n");
          }
        } catch {
          // ignore retrieval error
        }
      }

      const messages: { role: string; content: string }[] = [];
      const sysParts = [systemPrompt.trim(), contextBlock].filter(Boolean);
      if (sysParts.length > 0) {
        messages.push({ role: "system", content: sysParts.join("\n\n") });
      }
      for (const t of turns.slice(-4)) {
        messages.push({ role: "user", content: t.question });
        messages.push({ role: "assistant", content: t.reply });
      }
      messages.push({ role: "user", content: q });

      const res = await apiFetch<{
        reply: string;
        base_reply?: string | null;
        has_adapter?: boolean;
        cancelled?: boolean;
      }>("/api/chat/send", {
        method: "POST",
        body: JSON.stringify({
          base_model: baseModel,
          adapter_path: adapterPath || null,
          messages,
          compare_base: compareBase && Boolean(adapterPath),
          max_new_tokens: maxTokens,
          temperature,
        }),
      });

      if (!res.cancelled) {
        setTurns((prev) => [
          ...prev,
          {
            id: Date.now(),
            question: q,
            reply: res.reply || tr("(Keine Antwort)", "(No response)"),
            baseReply: res.base_reply,
            hasAdapter: res.has_adapter,
            contextCount,
            contextDataset: knowledgeDataset || undefined,
          },
        ]);
      }
      apiFetch<{ loaded?: boolean; base_model?: string }>("/api/chat/status")
        .then(setLoadedInfo)
        .catch(() => {});
    } catch (e) {
      notify(String(e), "error");
    } finally {
      setLoading(false);
    }
  };

  const handleUnload = async () => {
    try {
      await apiFetch("/api/chat/unload", { method: "POST" });
      setLoadedInfo({ loaded: false });
      notify(tr("Modell aus VRAM entladen.", "Model unloaded from VRAM."), "info");
    } catch (e) {
      notify(String(e), "error");
    }
  };

  const handleCancel = async () => {
    try {
      await apiFetch("/api/chat/cancel", { method: "POST" });
      notify(tr("Generierung wird abgebrochen...", "Cancelling generation..."), "info");
    } catch {
      // ignore
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "calc(100vh - 70px)", gap: 12 }}>
      <div className="page-header" style={{ marginBottom: 0 }}>
        <div>
          <h1>{t("chat.title")}</h1>
          <p className="subtitle">{t("chat.subtitle")}</p>
        </div>
        <div className="row">
          <PageHelpButton section="chat" />
          {loadedInfo?.loaded ? (
            <button type="button" className="btn btn-sm" onClick={handleUnload}>
              <Cpu size={13} /> {t("chat.unload")}
            </button>
          ) : null}
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setTurns([])}
          >
            <Trash2 size={13} /> {t("chat.clear")}
          </button>
        </div>
      </div>

      {/* Top Config Bar (1:1 matching Classic Chat + Knowledge Assignment) */}
      <div className="card" style={{ padding: "12px 14px", gap: 10 }}>
        <div className="row" style={{ alignItems: "flex-end" }}>
          <div className="field grow" style={{ minWidth: 210 }}>
            <label>{tr("Trainierter LoRA-Adapter", "Trained LoRA Adapter")}</label>
            <select
              value={adapterPath}
              onChange={(e) => handleSelectAdapter(e.target.value)}
            >
              <option value="">{tr("(Kein Adapter – nur Basismodell)", "(No adapter – base model only)")}</option>
              {adapters.map((a) => (
                <option key={a.name} value={a.path}>
                  ✨ {a.name} {a.base_model ? `(${a.base_model})` : ""}
                </option>
              ))}
            </select>
          </div>

          <div className="field grow" style={{ minWidth: 240 }}>
            <label>{tr("Basismodell", "Base Model")}</label>
            <select
              value={baseModel}
              onChange={(e) => setBaseModel(e.target.value)}
            >
              {localModels.length > 0 ? (
                <optgroup
                  label={tr(
                    `💾 Lokal geladen – sofort bereit (${localModels.length})`,
                    `💾 Loaded locally – ready immediately (${localModels.length})`
                  )}
                >
                  {localModels.map((lm) => (
                    <option key={`local-${lm.id}`} value={lm.id}>
                      💾 {lm.id} ({lm.size_gb} GB · {tr("lokal", "local")})
                    </option>
                  ))}
                </optgroup>
              ) : null}
              {groupedModels.map(([family, items]) => (
                <optgroup key={family} label={`☁️ ${family}`}>
                  {items.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.label}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </div>

          <div className="field" style={{ width: 95 }}>
            <label>{tr("Temperatur", "Temperature")}</label>
            <input
              type="number"
              step="0.1"
              min={0}
              max={2}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
            />
          </div>

          <div className="field" style={{ width: 105 }}>
            <label>Max Tokens</label>
            <input
              type="number"
              step={50}
              min={32}
              max={4096}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
            />
          </div>

          <label className="chip-check" style={{ marginBottom: 2 }}>
            <input
              type="checkbox"
              checked={compareBase}
              onChange={(e) => setCompareBase(e.target.checked)}
            />
            {tr("Vergleich mit Basismodell", "Compare with base model")}
          </label>
        </div>

        {/* Assign Knowledge Elements (Datasets) & System Prompt to Model */}
        <div className="row" style={{ alignItems: "flex-end" }}>
          <div className="field grow" style={{ minWidth: 240 }}>
            <label>
              <BookOpen size={11} style={{ marginRight: 4 }} />
              {tr(
                "Wissenselemente dem Modell zuordnen (optionaler Live-Kontext aus Datensatz)",
                "Assign knowledge entries to model (optional live context from dataset)"
              )}
            </label>
            <select
              value={knowledgeDataset}
              onChange={(e) => setKnowledgeDataset(e.target.value)}
            >
              <option value="">
                {tr(
                  "– Keine zusätzlichen Wissenselemente (nur Modellwissen) –",
                  "– No extra knowledge entries (model knowledge only) –"
                )}
              </option>
              {datasets.map((d) => (
                <option key={d.name} value={d.name}>
                  📚 {d.name} ({d.count.toLocaleString(tr("de-DE", "en-US"))} {tr("Einträge", "entries")})
                </option>
              ))}
            </select>
          </div>

          <div className="field grow" style={{ minWidth: 240 }}>
            <label>{tr("Optionaler System-Prompt", "Optional System Prompt")}</label>
            <input
              type="text"
              value={systemPrompt}
              onChange={(e) => setSystemPrompt(e.target.value)}
              placeholder={tr(
                "z. B. Antworte präzise als Fachexperte auf Deutsch.",
                "e.g. Answer concisely as a domain expert in English."
              )}
            />
          </div>
        </div>
      </div>

      {/* Main Chat Transcript Area */}
      <div
        className="card"
        style={{
          flex: 1,
          minHeight: 260,
          overflowY: "auto",
          justifyContent: turns.length === 0 && !loading ? "center" : "flex-start",
        }}
      >
        {turns.length === 0 && !loading ? (
          <div className="muted" style={{ textAlign: "center", fontSize: 13.5 }}>
            {tr(
              "Stelle eine Frage aus deinen Trainingsdaten, deiner Obsidian-Bibliothek oder einem zugeordneten Wissensdatensatz, um das Modell zu testen.",
              "Ask a question from your training data, your Obsidian library, or an assigned knowledge dataset to test the model."
            )}
          </div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            {turns.map((t) => (
              <div key={t.id} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                <div
                  style={{
                    alignSelf: "flex-end",
                    maxWidth: "80%",
                    background: "rgba(99,102,241,0.22)",
                    border: "1px solid rgba(99,102,241,0.45)",
                    borderRadius: 12,
                    padding: "9px 13px",
                  }}
                >
                  <div style={{ fontWeight: 600 }}>{t.question}</div>
                  {t.contextCount ? (
                    <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                      📚 {tr(
                        `${t.contextCount} Wissenselemente aus ${t.contextDataset} zugeordnet`,
                        `${t.contextCount} knowledge entries assigned from ${t.contextDataset}`
                      )}
                    </div>
                  ) : null}
                </div>

                {t.baseReply != null ? (
                  <div className="grid-2" style={{ gap: 10 }}>
                    <div className="entry-card">
                      <span className="badge" style={{ width: "fit-content" }}>
                        {tr("Basismodell (untrainiert)", "Base Model (untrained)")}
                      </span>
                      <div style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>{t.baseReply}</div>
                    </div>
                    <div
                      className="entry-card"
                      style={{ borderColor: "rgba(99,102,241,0.55)" }}
                    >
                      <span className="badge accent" style={{ width: "fit-content" }}>
                        {tr("✨ Trainierter LoRA-Adapter", "✨ Trained LoRA Adapter")}
                      </span>
                      <div style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>{t.reply}</div>
                    </div>
                  </div>
                ) : (
                  <div className="entry-card" style={{ maxWidth: "90%" }}>
                    <span className="badge accent" style={{ width: "fit-content" }}>
                      {t.hasAdapter ? tr("✨ LoRA-Adapter", "✨ LoRA Adapter") : tr("Basismodell", "Base Model")}
                    </span>
                    <div style={{ whiteSpace: "pre-wrap", marginTop: 4 }}>{t.reply}</div>
                  </div>
                )}
              </div>
            ))}
            {loading ? (
              <div className="entry-card">
                <div className="row" style={{ justifyContent: "space-between" }}>
                  <span className="muted">⏳ {tr("Modell generiert Antwort...", "Model generating response...")}</span>
                  <button type="button" className="btn btn-sm btn-danger" onClick={handleCancel}>
                    <Square size={12} /> {tr("Abbrechen", "Cancel")}
                  </button>
                </div>
              </div>
            ) : null}
            <div ref={chatEndRef} />
          </div>
        )}
      </div>

      {/* Bottom Input Bar */}
      <div className="row" style={{ gap: 8 }}>
        <input
          type="text"
          className="grow"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              handleSend();
            }
          }}
          placeholder={tr("Frage eingeben und Enter drücken...", "Type a question and press Enter...")}
          disabled={loading}
        />
        <button
          type="button"
          className="btn btn-primary"
          disabled={loading || !input.trim()}
          onClick={handleSend}
        >
          <Send size={14} /> {tr("Senden", "Send")}
        </button>
      </div>
    </div>
  );
};
