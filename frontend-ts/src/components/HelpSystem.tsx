import React, { useState } from "react";
import { BookOpen, HelpCircle, Info, X } from "lucide-react";
import { useI18n } from "../i18n/I18nProvider";

export const HelpTip: React.FC<{ text: string }> = ({ text }) => {
  const [open, setOpen] = useState(false);
  return (
    <span style={{ position: "relative", display: "inline-flex", alignItems: "center", marginLeft: 5 }}>
      <button
        type="button"
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        title={text}
        style={{
          background: "transparent",
          border: "none",
          padding: 0,
          color: "#818cf8",
          cursor: "pointer",
          display: "inline-flex",
          alignItems: "center",
        }}
      >
        <Info size={13} />
      </button>
      {open ? (
        <div
          onClick={(e) => e.stopPropagation()}
          style={{
            position: "absolute",
            left: 0,
            top: 20,
            zIndex: 200,
            width: 280,
            padding: "9px 11px",
            borderRadius: 9,
            background: "#0f172a",
            border: "1px solid rgba(99,102,241,0.55)",
            color: "#e2e8f0",
            fontSize: 12,
            lineHeight: 1.45,
            boxShadow: "0 12px 28px rgba(0,0,0,0.55)",
            fontWeight: 400,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 4 }}>
            <strong style={{ color: "#a5b4fc", fontSize: 11.5 }}>Info</strong>
            <button
              type="button"
              onClick={() => setOpen(false)}
              style={{
                background: "transparent",
                border: "none",
                color: "#94a3b8",
                cursor: "pointer",
                padding: 0,
              }}
            >
              <X size={12} />
            </button>
          </div>
          {text}
        </div>
      ) : null}
    </span>
  );
};

export const PageHelpButton: React.FC<{ section: string }> = ({ section }) => {
  const { t, tList } = useI18n();
  const [open, setOpen] = useState(false);

  const title = t(`${section}.helpTitle`, t("common.help"));
  const bullets = tList(`${section}.helpBody`);

  return (
    <>
      <button type="button" className="btn btn-sm" onClick={() => setOpen(true)}>
        <HelpCircle size={14} /> {t("common.help")}
      </button>

      {open ? (
        <div
          onClick={() => setOpen(false)}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(3, 7, 18, 0.72)",
            backdropFilter: "blur(3px)",
            zIndex: 9000,
            display: "grid",
            placeItems: "center",
            padding: 20,
          }}
        >
          <div
            className="card"
            onClick={(e) => e.stopPropagation()}
            style={{
              maxWidth: 620,
              width: "100%",
              borderColor: "rgba(99,102,241,0.55)",
              boxShadow: "0 20px 50px rgba(0,0,0,0.6)",
            }}
          >
            <div className="card-header">
              <h3 style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <BookOpen size={17} color="#818cf8" />
                {title}
              </h3>
              <button type="button" className="btn btn-sm" onClick={() => setOpen(false)}>
                <X size={13} /> {t("common.close")}
              </button>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 13.5, lineHeight: 1.55 }}>
              {bullets.map((line, i) => (
                <div
                  key={i}
                  style={{
                    padding: "9px 12px",
                    borderRadius: 9,
                    background: "var(--bg-input)",
                    border: "1px solid var(--border)",
                  }}
                >
                  {line}
                </div>
              ))}
            </div>
          </div>
        </div>
      ) : null}
    </>
  );
};
