import React, { useEffect, useState } from "react";
import { FileText, X } from "lucide-react";
import { apiFetch } from "../api/client";
import { useI18n } from "../i18n/I18nProvider";

interface DocPreviewData {
  name: string;
  path: string;
  ext: string;
  chars: number;
  truncated: boolean;
  content: string;
}

export const DocPreviewModal: React.FC<{
  filePath: string | null;
  onClose: () => void;
}> = ({ filePath, onClose }) => {
  const { lang, tr } = useI18n();
  const [data, setData] = useState<DocPreviewData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!filePath) return;
    setLoading(true);
    setError(null);
    setData(null);
    apiFetch<DocPreviewData>("/api/topic-research/read-doc", {
      method: "POST",
      body: JSON.stringify({ docs_path: filePath }),
    })
      .then(setData)
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [filePath]);

  if (!filePath) return null;

  return (
    <div
      onClick={onClose}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(3, 7, 18, 0.78)",
        backdropFilter: "blur(3px)",
        zIndex: 9500,
        display: "grid",
        placeItems: "center",
        padding: 20,
      }}
    >
      <div
        className="card"
        onClick={(e) => e.stopPropagation()}
        style={{
          maxWidth: 860,
          width: "100%",
          maxHeight: "85vh",
          borderColor: "rgba(99,102,241,0.55)",
          boxShadow: "0 20px 60px rgba(0,0,0,0.65)",
          display: "flex",
          flexDirection: "column",
        }}
      >
        <div className="card-header">
          <div style={{ minWidth: 0 }}>
            <h3 style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <FileText size={16} color="#818cf8" />
              {data?.name || filePath.split(/[\\/]/).pop()}
            </h3>
            <div className="muted" style={{ fontSize: 11.5, wordBreak: "break-all" }}>
              {filePath}
              {data
                ? ` · ${data.chars.toLocaleString(lang === "en" ? "en-US" : "de-DE")} ${tr("Zeichen", "characters")}`
                : ""}
              {data?.truncated
                ? tr(
                    " (Vorschau auf 30.000 Zeichen gekürzt)",
                    " (Preview truncated to 30,000 characters)"
                  )
                : ""}
            </div>
          </div>
          <button type="button" className="btn btn-sm" onClick={onClose}>
            <X size={13} /> {tr("Schließen", "Close")}
          </button>
        </div>

        <div
          style={{
            flex: 1,
            overflowY: "auto",
            background: "#060b16",
            border: "1px solid var(--border)",
            borderRadius: 10,
            padding: "14px 16px",
            whiteSpace: "pre-wrap",
            fontFamily: "inherit",
            fontSize: 13.5,
            lineHeight: 1.6,
            color: "#e2e8f0",
          }}
        >
          {loading ? (
            <span className="muted">{tr("Lade Dokument...", "Loading document...")}</span>
          ) : error ? (
            <span style={{ color: "#fca5a5" }}>
              {tr("Fehler beim Lesen:", "Failed to read:")} {error}
            </span>
          ) : data?.content ? (
            data.content
          ) : (
            <span className="muted">
              {tr(
                "(Dokument ist leer oder enthält keinen extrahierbaren Text.)",
                "(Document is empty or contains no extractable text.)"
              )}
            </span>
          )}
        </div>
      </div>
    </div>
  );
};
