import React, { createContext, useCallback, useContext, useEffect, useState } from "react";
import deFallback from "../../../locales/de.json";
import enFallback from "../../../locales/en.json";

export type LocaleCode = string;
type Dict = Record<string, unknown>;

const BUILTIN_FALLBACKS: Record<string, Dict> = {
  de: deFallback as unknown as Dict,
  en: enFallback as unknown as Dict,
};

interface I18nCtx {
  lang: LocaleCode;
  available: { code: string; name: string }[];
  setLang: (code: LocaleCode) => void;
  reloadLocales: () => Promise<void>;
  t: (path: string, fallback?: string) => string;
  tList: (path: string) => string[];
  tr: (de: string, en: string) => string;
}

function getByPath(obj: Dict | undefined, path: string): unknown {
  if (!obj) return undefined;
  return path.split(".").reduce<unknown>((acc, key) => {
    if (acc && typeof acc === "object" && key in (acc as Dict)) {
      return (acc as Dict)[key];
    }
    return undefined;
  }, obj);
}

const Ctx = createContext<I18nCtx>({
  lang: "de",
  available: [
    { code: "de", name: "Deutsch" },
    { code: "en", name: "English" },
  ],
  setLang: () => {},
  reloadLocales: async () => {},
  t: (p, fb) => fb || p,
  tList: () => [],
  tr: (de) => de,
});

export const useI18n = () => useContext(Ctx);

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<string>(
    () => window.localStorage.getItem("ki_studio_lang") || "de"
  );
  const [dict, setDict] = useState<Dict>(
    () => BUILTIN_FALLBACKS[window.localStorage.getItem("ki_studio_lang") || "de"] || BUILTIN_FALLBACKS.de
  );
  const [available, setAvailable] = useState<{ code: string; name: string }[]>([
    { code: "de", name: "Deutsch" },
    { code: "en", name: "English" },
  ]);

  const loadLocale = useCallback(async (code: string) => {
    // Load live editable file from /api/locales/{code} first, fallback to bundled JSON
    try {
      const resp = await fetch(`/api/locales/${encodeURIComponent(code)}`, { cache: "no-store" });
      if (resp.ok) {
        const remote = (await resp.json()) as Dict;
        setDict(remote);
        return;
      }
    } catch {
      // fallback below
    }
    setDict(BUILTIN_FALLBACKS[code] || BUILTIN_FALLBACKS.de);
  }, []);

  const reloadLocales = useCallback(async () => {
    try {
      const r = await fetch("/api/locales", { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      if (data?.locales && Array.isArray(data.locales) && data.locales.length > 0) {
        setAvailable(data.locales);
      }
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    reloadLocales();
  }, [reloadLocales]);

  useEffect(() => {
    document.documentElement.lang = lang;
    loadLocale(lang);
  }, [lang, loadLocale]);

  const setLang = useCallback((code: string) => {
    window.localStorage.setItem("ki_studio_lang", code);
    setLangState(code);
  }, []);

  const t = useCallback(
    (path: string, fallback?: string): string => {
      const val = getByPath(dict, path) ?? getByPath(BUILTIN_FALLBACKS.de, path);
      if (typeof val === "string") return val;
      return fallback ?? path;
    },
    [dict]
  );

  const tList = useCallback(
    (path: string): string[] => {
      const val = getByPath(dict, path) ?? getByPath(BUILTIN_FALLBACKS.de, path);
      return Array.isArray(val) ? val.map(String) : [];
    },
    [dict]
  );

  const tr = useCallback(
    (de: string, en: string): string => {
      const stringsMap = dict?.strings;
      if (stringsMap && typeof stringsMap === "object") {
        const map = stringsMap as Record<string, unknown>;
        const byDe = map[de];
        if (typeof byDe === "string" && byDe.length > 0) return byDe;
        const byEn = map[en];
        if (typeof byEn === "string" && byEn.length > 0) return byEn;
      }
      if (lang.toLowerCase().startsWith("de")) return de;
      return en;
    },
    [dict, lang]
  );

  return (
    <Ctx.Provider value={{ lang, available, setLang, reloadLocales, t, tList, tr }}>
      {children}
    </Ctx.Provider>
  );
};
