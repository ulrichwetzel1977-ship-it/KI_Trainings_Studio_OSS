export type TabId =
  | "sources"
  | "datasets"
  | "hub"
  | "training"
  | "chat"
  | "vision"
  | "settings";

export interface CpuMetrics {
  percent: number;
  cores: number;
  ram_used_gb: number;
  ram_total_gb: number;
  ram_percent: number;
}

export interface DiskMetrics {
  drive: string;
  used_gb: number;
  free_gb: number;
  total_gb: number;
  percent: number;
}

export interface PowerMetrics {
  gpu_w: number;
  gpu_limit_w: number;
  cpu_est_w: number;
  base_sys_w: number;
  system_w: number;
  price_eur_kwh: number;
}

export interface GpuStatus {
  available: boolean;
  backend?: string;
  vendor?: string;
  name?: string;
  vram_used_mb?: number;
  vram_total_mb?: number;
  vram_percent?: number;
  gpu_util_percent?: number;
  temperature_c?: number;
  cpu?: CpuMetrics;
  disks?: DiskMetrics[];
  power?: PowerMetrics;
}

export interface TrainingEnergy {
  gpu_kwh?: number;
  system_kwh?: number;
  cost_eur?: number;
  gpu_w?: number;
  system_w?: number;
}

export interface TrainingStatus {
  status: string;
  model_id?: string;
  dataset?: string;
  adapter_name?: string;
  current_step?: number;
  total_steps?: number;
  current_epoch?: number;
  total_epochs?: number;
  latest_loss?: number | null;
  learning_rate?: number | null;
  loss_history?: { step: number; loss: number }[];
  started_at?: string;
  elapsed_sec?: number;
  energy?: TrainingEnergy;
  message?: string;
  error?: string | null;
  logs?: string[];
}

export interface MonitorStatus {
  gpu?: GpuStatus;
  training?: TrainingStatus;
  sleep?: {
    sleep_when_done?: boolean;
    status?: string;
  };
  lan_url?: string;
}

export interface DatasetInfo {
  name: string;
  count: number;
  size_kb: number;
  modified: string;
  path?: string;
}

export interface DatasetRow {
  id: number;
  system: string;
  user: string;
  assistant: string;
  meta: Record<string, unknown>;
  category: string;
  subtag: string;
  user_len: number;
  assistant_len: number;
}

export interface DatasetQueryResponse {
  name: string;
  total: number;
  filtered: number;
  page: number;
  page_size: number;
  total_pages: number;
  avg_chars: number;
  query_ms: number;
  facets?: {
    categories?: { name: string; count: number }[];
    subtags?: { name: string; count: number }[];
  };
  categories?: { name: string; count: number }[];
  subtags?: { name: string; count: number }[];
  rows: DatasetRow[];
}

export interface MergeDatasetsResponse {
  name: string;
  path: string;
  written: number;
  total_input: number;
  duplicates_removed: number;
  shuffled: boolean;
  sources: { name: string; total: number; kept: number }[];
}

export interface TranslateStatus {
  status: string;
  source_dataset?: string;
  target_dataset?: string;
  target_languages?: string[];
  total_tasks?: number;
  completed_tasks?: number;
  written_entries?: number;
  message?: string;
  error?: string | null;
  logs?: string[];
}

export interface TaskTypeItem {
  id: string;
  label: string;
  category: "fach" | "docs" | "software" | "custom";
  prompt: string;
  builtin?: boolean;
}

export interface TaskMixItem {
  id: string;
  name: string;
  description: string;
  task_types: string[];
  default_system_prompt: string;
  custom_instructions: string;
  builtin?: boolean;
}

export interface TopicMixesResponse {
  task_types: TaskTypeItem[];
  mixes: TaskMixItem[];
}

export interface TopicResearchStatus {
  status: string;
  mode: string;
  provider_label: string;
  topic: string;
  total_subtopics: number;
  processed_subtopics: number;
  generated_pairs: number;
  current_subtopic: string;
  dataset_name: string;
  message: string;
  error?: string | null;
  paused_reason?: string;
  logs: string[];
  checkpoint?: {
    topic: string;
    dataset_name: string;
    remaining_subtopics: { title: string; focus: string }[];
    total_count: number;
    saved_at: string;
    reason?: string;
  } | null;
}

export interface ScanDocsResponse {
  exists: boolean;
  count: number;
  by_ext: Record<string, number>;
  sample_files: string[];
  files?: { name: string; path: string; ext: string; size_kb: number }[];
  pdf_supported: boolean;
}

export interface HubModelItem {
  id: string;
  org?: string;
  provider?: string;
  downloads?: number;
  likes?: number;
  last_modified?: string;
  pipeline_tag?: string;
  gated?: boolean | string;
  downloaded?: boolean;
  local_size_gb?: number | null;
}

export interface LocalModelItem {
  id: string;
  org?: string;
  path: string;
  size_gb: number;
  last_modified?: string;
}

export interface DownloadStatus {
  status: string;
  repo_id?: string;
  downloaded_gb?: number;
  total_gb?: number;
  percent?: number;
  message?: string;
  error?: string | null;
}

export interface AdapterItem {
  name: string;
  path: string;
  base_model?: string;
  created_at?: string;
  size_mb?: number;
  dataset?: string;
  latest_loss?: number | null;
}

export interface ResumableCheckpoint {
  adapter_name: string;
  checkpoint_name: string;
  step: number;
  base_model?: string;
  dataset?: string;
  modified?: string;
}

export interface ExportItem {
  name: string;
  folder?: string;
  path?: string;
  gguf_file?: string;
  size_gb?: number;
  size_mb?: number;
  base_model?: string;
  created?: string;
  created_at?: string;
  export_format?: string;
  has_gguf?: boolean;
  has_mlx?: boolean;
  has_openvino?: boolean;
  has_modelfile?: boolean;
  formats?: string[];
}

export interface WorkerNode {
  id: string;
  name: string;
  url: string;
  server_type: string;
  online?: boolean;
  gpu_name?: string;
  vram_total_gb?: number;
  vram_free_gb?: number;
  status?: string;
  error?: string;
}

export interface CompatibilityCheckItem {
  id: string;
  name: string;
  compatible: boolean;
  reason: string;
  vram_gb?: number;
  required_vram_gb?: number;
}

export interface ComputeSettings {
  execution_mode: "auto" | "local" | "remote" | "cluster";
  default_worker_id: string;
  controller_only: boolean;
}

export interface PresetModel {
  id: string;
  family?: string;
  label: string;
  vram_hint?: string;
  gated?: boolean;
  recommended?: boolean;
}

export interface SystemInfoResponse {
  version?: string;
  python?: string;
  platform?: string;
  lan_ip?: string;
  lan_status_url?: string;
  hf_token_set?: boolean;
  hf_home?: string;
  exports_dir?: string;
  available_models?: PresetModel[];
  vlm_models?: PresetModel[];
  vision_architectures?: { id: string; label: string }[];
  models?: PresetModel[];
  compute_settings?: ComputeSettings;
  gpu?: GpuStatus;
}

export interface UpdateStatus {
  installed_version?: string;
  latest_version?: string | null;
  update_available?: boolean;
  status?: string;
  message?: string;
  release_notes?: string;
  channel?: string;
}
