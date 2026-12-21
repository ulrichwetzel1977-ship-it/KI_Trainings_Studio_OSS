import React, { useCallback, useEffect, useRef, useState } from "react";
import { apiFetch } from "./api/client";
import type {
  AdapterItem,
  DatasetInfo,
  GpuStatus,
  LocalModelItem,
  SystemInfoResponse,
  TabId,
  TrainingStatus,
} from "./api/types";
import { LiveBanner } from "./components/LiveBanner";
import { KiChatAssistant } from "./components/KiChatAssistant";
import { Sidebar } from "./components/Sidebar";
import { ToastProvider } from "./components/ToastProvider";
import { I18nProvider } from "./i18n/I18nProvider";
import { ChatPage } from "./pages/ChatPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { HubPage } from "./pages/HubPage";
import { SettingsPage } from "./pages/SettingsPage";
import { SourcesPage } from "./pages/SourcesPage";
import { TrainingPage } from "./pages/TrainingPage";
import { VisionPage } from "./pages/VisionPage";

const VALID_TABS: TabId[] = [
  "sources",
  "datasets",
  "hub",
  "training",
  "chat",
  "vision",
  "settings",
];

function getInitialTab(): TabId {
  const hash = window.location.hash.replace(/^#\/?/, "") as TabId;
  if (VALID_TABS.includes(hash)) return hash;
  return "sources";
}

class PageErrorBoundary extends React.Component<
  { tabKey: string; children: React.ReactNode },
  { error: string | null }
> {
  constructor(props: { tabKey: string; children: React.ReactNode }) {
    super(props);
    this.state = { error: null };
  }
  static getDerivedStateFromError(err: Error) {
    return { error: err?.message || String(err) };
  }
  componentDidUpdate(prevProps: { tabKey: string }) {
    if (prevProps.tabKey !== this.props.tabKey && this.state.error) {
      this.setState({ error: null });
    }
  }
  render() {
    if (this.state.error) {
      return (
        <div className="card" style={{ borderColor: "rgba(239,68,68,0.5)" }}>
          <h3>Ansicht konnte nicht gerendert werden</h3>
          <div className="muted">{this.state.error}</div>
          <button
            type="button"
            className="btn btn-primary"
            style={{ width: "fit-content" }}
            onClick={() => this.setState({ error: null })}
          >
            Erneut versuchen
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

const Shell: React.FC = () => {
  const [activeTab, setActiveTab] = useState<TabId>(getInitialTab);
  const [datasets, setDatasets] = useState<DatasetInfo[]>([]);
  const [localModels, setLocalModels] = useState<LocalModelItem[]>([]);
  const [adapters, setAdapters] = useState<AdapterItem[]>([]);
  const [gpu, setGpu] = useState<GpuStatus | undefined>();
  const [training, setTraining] = useState<TrainingStatus | undefined>();
  const [systemInfo, setSystemInfo] = useState<SystemInfoResponse | undefined>();
  const [preselectedModel, setPreselectedModel] = useState<string>("");
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const navigate = useCallback((tab: TabId) => {
    setActiveTab(tab);
    if (window.location.hash !== `#${tab}`) {
      window.history.pushState(null, "", `#${tab}`);
    }
    scrollRef.current?.scrollTo({ top: 0 });
  }, []);

  useEffect(() => {
    const onHash = () => {
      const h = window.location.hash.replace(/^#\/?/, "") as TabId;
      if (VALID_TABS.includes(h)) {
        setActiveTab(h);
        scrollRef.current?.scrollTo({ top: 0 });
      }
    };
    window.addEventListener("hashchange", onHash);
    window.addEventListener("popstate", onHash);
    return () => {
      window.removeEventListener("hashchange", onHash);
      window.removeEventListener("popstate", onHash);
    };
  }, []);

  const refreshDatasets = useCallback(async () => {
    try {
      const list = await apiFetch<DatasetInfo[]>("/api/datasets");
      setDatasets(Array.isArray(list) ? list : []);
    } catch {
      // ignore
    }
  }, []);

  const refreshLocalModels = useCallback(async () => {
    try {
      const res = await apiFetch<{ models?: LocalModelItem[] } | LocalModelItem[]>(
        "/api/hub/local"
      );
      setLocalModels(Array.isArray(res) ? res : res.models || []);
    } catch {
      // ignore
    }
  }, []);

  const refreshAdapters = useCallback(async () => {
    try {
      const res = await apiFetch<{ adapters?: AdapterItem[] } | AdapterItem[]>(
        "/api/adapters"
      );
      setAdapters(Array.isArray(res) ? res : res.adapters || []);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    refreshDatasets();
    refreshLocalModels();
    refreshAdapters();
    apiFetch<SystemInfoResponse>("/api/system/info")
      .then(setSystemInfo)
      .catch(() => {});

    const pollLive = () => {
      apiFetch<GpuStatus>("/api/gpu")
        .then(setGpu)
        .catch(() => {});
      apiFetch<TrainingStatus>("/api/training/status")
        .then(setTraining)
        .catch(() => {});
    };
    pollLive();
    const timer = window.setInterval(pollLive, 2200);
    return () => window.clearInterval(timer);
  }, [refreshAdapters, refreshDatasets, refreshLocalModels]);

  const trainingActive = Boolean(
    training && ["loading", "training", "saving"].includes(training.status || "")
  );

  return (
    <div className="app-layout">
      <Sidebar
        activeTab={activeTab}
        onSelect={navigate}
        gpu={gpu}
        trainingActive={trainingActive}
        counts={{
          datasets: datasets.length,
          models: localModels.length,
          adapters: adapters.length,
        }}
        version={systemInfo?.version || "2.0.0"}
      />

      <main className="main-area">
        <LiveBanner
          training={training}
          activeTab={activeTab}
          onGoTraining={() => navigate("training")}
        />
        <div className="main-scroll" ref={scrollRef}>
          <PageErrorBoundary tabKey={activeTab}>
            {activeTab === "sources" && (
              <SourcesPage onDatasetsChanged={refreshDatasets} />
            )}
            {activeTab === "datasets" && (
              <DatasetsPage datasets={datasets} onRefresh={refreshDatasets} />
            )}
            {activeTab === "hub" && (
              <HubPage
                localModels={localModels}
                hfHome={systemInfo?.hf_home}
                gpu={gpu}
                onRefreshLocal={refreshLocalModels}
                onUseInTraining={(repoId) => {
                  setPreselectedModel(repoId);
                  navigate("training");
                }}
              />
            )}
            {activeTab === "training" && (
              <TrainingPage
                datasets={datasets}
                localModels={localModels}
                adapters={adapters}
                gpu={gpu}
                training={training}
                systemInfo={systemInfo}
                preselectedModel={preselectedModel}
                onRefreshAdapters={refreshAdapters}
              />
            )}
            {activeTab === "chat" && (
              <ChatPage
                adapters={adapters}
                datasets={datasets}
                localModels={localModels}
                systemInfo={systemInfo}
              />
            )}
            {activeTab === "vision" && <VisionPage systemInfo={systemInfo} />}
            {activeTab === "settings" && (
              <SettingsPage systemInfo={systemInfo} gpu={gpu} />
            )}
          </PageErrorBoundary>
        </div>
      </main>
      <KiChatAssistant activeTab={activeTab} trainingActive={trainingActive} />
    </div>
  );
};

export const App: React.FC = () => (
  <I18nProvider>
    <ToastProvider>
      <Shell />
    </ToastProvider>
  </I18nProvider>
);
