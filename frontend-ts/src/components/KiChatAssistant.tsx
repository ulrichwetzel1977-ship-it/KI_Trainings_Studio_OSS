import React, { useEffect, useRef, useState } from "react";
import { Lock } from "lucide-react";
import { apiFetch } from "../api/client";
import type { TabId } from "../api/types";
import { useI18n } from "../i18n/I18nProvider";

export interface AssistantSettings {
  enabled: boolean;
  language: string;
  theme: string;
  position: "bottom-right" | "bottom-left";
  show_in_all_areas: boolean;
  disable_local_llm_during_local_training: boolean;
}

export interface AssistantStatus {
  enabled: boolean;
  running: boolean;
  kit_version?: string;
  url: string;
  popup_url: string;
  native_url: string;
  embed_script_url: string;
  error: string;
  effective_provider: string;
  effective_provider_label?: string;
  effective_model?: string;
  is_local_llm: boolean;
  local_training_active: boolean;
  remote_training_active: boolean;
  blocked_by_local_training: boolean;
  block_reason: string;
  active_for_ui: boolean;
  settings: AssistantSettings;
}

interface KiChatEmbedHandle {
  open: () => void;
  close: () => void;
  toggle: () => void;
  destroy: () => void;
}

declare global {
  interface Window {
    KiChatEmbed?: {
      popup: (opts: {
        url: string;
        position?: "bottom-right" | "bottom-left";
        width?: number;
        height?: number;
        label?: string;
        storageKey?: string;
      }) => KiChatEmbedHandle;
    };
  }
}

function loadEmbedScript(src: string): Promise<void> {
  return new Promise((resolve, reject) => {
    if (window.KiChatEmbed) {
      resolve();
      return;
    }
    const existing = document.querySelector<HTMLScriptElement>(`script[data-kichat-embed="${src}"]`);
    if (existing) {
      existing.addEventListener("load", () => resolve(), { once: true });
      existing.addEventListener("error", () => reject(new Error("embed.js load failed")), { once: true });
      return;
    }
    const s = document.createElement("script");
    s.src = src;
    s.async = true;
    s.dataset.kichatEmbed = src;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error("embed.js load failed"));
    document.head.appendChild(s);
  });
}

interface Props {
  activeTab: TabId;
  trainingActive: boolean;
}

export const KiChatAssistant: React.FC<Props> = ({ activeTab, trainingActive }) => {
  const { tr } = useI18n();
  const [status, setStatus] = useState<AssistantStatus | null>(null);
  const handleRef = useRef<KiChatEmbedHandle | null>(null);
  const mountedKeyRef = useRef<string>("");

  // Sync active tab context to backend so studio tools know where the user is
  useEffect(() => {
    apiFetch("/api/assistant/context", {
      method: "POST",
      body: JSON.stringify({ tab: activeTab }),
    }).catch(() => {});
  }, [activeTab]);

  // Poll assistant status (also reacts immediately when trainingActive or settings change)
  useEffect(() => {
    let alive = true;
    const poll = () => {
      apiFetch<AssistantStatus>("/api/assistant/status")
        .then((st) => {
          if (alive) setStatus(st);
        })
        .catch(() => {});
    };
    poll();
    const onSettingsChanged = () => poll();
    window.addEventListener("kichat:settings-changed", onSettingsChanged);
    const id = window.setInterval(poll, 4500);
    return () => {
      alive = false;
      window.removeEventListener("kichat:settings-changed", onSettingsChanged);
      window.clearInterval(id);
    };
  }, [trainingActive]);

  // Mount / destroy KiChatEmbed.popup according to live status & area visibility
  const allowedInArea = Boolean(
    status && (status.settings?.show_in_all_areas || activeTab === "training" || activeTab === "settings")
  );
  const shouldMountPopup = Boolean(status?.active_for_ui && allowedInArea && status.url && status.embed_script_url);
  const position = status?.settings?.position === "bottom-left" ? "bottom-left" : "bottom-right";

  useEffect(() => {
    document.documentElement.style.setProperty("--kichat-accent", "#6366f1");
    document.documentElement.style.setProperty("--kichat-on-accent", "#ffffff");
    document.documentElement.style.setProperty("--kichat-surface", "#0f172a");

    if (!shouldMountPopup || !status) {
      if (handleRef.current) {
        try {
          handleRef.current.destroy();
        } catch {
          // ignore
        }
        handleRef.current = null;
        mountedKeyRef.current = "";
      }
      return;
    }

    const mountKey = `${status.url}|${position}`;
    if (mountedKeyRef.current === mountKey && handleRef.current) {
      return;
    }

    let cancelled = false;
    loadEmbedScript(status.embed_script_url)
      .then(() => {
        if (cancelled || !window.KiChatEmbed) return;
        if (handleRef.current) {
          try {
            handleRef.current.destroy();
          } catch {
            // ignore
          }
        }
        handleRef.current = window.KiChatEmbed.popup({
          url: status.url,
          position,
          width: 440,
          height: 640,
          label: tr("KI-Trainings-Assistent", "AI Training Assistant"),
          storageKey: "ki_studio_kichat_popup_size",
        });
        mountedKeyRef.current = mountKey;
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [shouldMountPopup, status?.url, status?.embed_script_url, position, tr]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (handleRef.current) {
        try {
          handleRef.current.destroy();
        } catch {
          // ignore
        }
        handleRef.current = null;
      }
    };
  }, []);

  // Allow any page (e.g. TrainingPage) to open the assistant via CustomEvent("kichat:open")
  useEffect(() => {
    const onOpen = () => {
      handleRef.current?.open();
    };
    window.addEventListener("kichat:open", onOpen);
    return () => window.removeEventListener("kichat:open", onOpen);
  }, []);

  // When blocked by local training (Ollama / LM Studio VRAM protection), show a subtle status pill
  if (status?.blocked_by_local_training && allowedInArea) {
    return (
      <div
        title={status.block_reason}
        style={{
          position: "fixed",
          bottom: 20,
          [position === "bottom-left" ? "left" : "right"]: 20,
          zIndex: 9000,
          display: "flex",
          alignItems: "center",
          gap: 8,
          padding: "8px 13px",
          borderRadius: 999,
          background: "rgba(15, 23, 42, 0.94)",
          border: "1px solid rgba(245, 158, 11, 0.55)",
          color: "#fde68a",
          fontSize: 12,
          fontWeight: 500,
          boxShadow: "0 6px 20px rgba(0,0,0,0.35)",
          maxWidth: 340,
        }}
      >
        <Lock size={14} style={{ flexShrink: 0 }} />
        <span>
          {tr(
            `KI-Chat (${status.effective_provider.toUpperCase()}) pausiert · Lokales Training aktiv`,
            `AI Chat (${status.effective_provider.toUpperCase()}) paused · Local training active`
          )}
        </span>
      </div>
    );
  }

  return null;
};
