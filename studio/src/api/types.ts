// Types mirroring the StrataOCR REST API v1 (strataocr/api/app.py) and the OCRResult
// contract (strataocr/pipeline/schema.py). Keep in sync with docs/api/README.md.

export type Role = "admin" | "operator" | "reviewer" | "readonly";
export type JobStatus = "queued" | "running" | "succeeded" | "failed" | "cancelled";
export type DocumentStatus = "uploaded" | JobStatus;
/** Whole-document export formats. "table_csv" exports a single table (see ApiClient.exportTable). */
export type ExportFormat = "json" | "txt" | "md" | "csv" | "html" | "table_csv";

export interface Pagination {
  limit: number;
  offset: number;
  total?: number;
}

export interface Meta {
  request_id: string | null;
  api_version: string;
  pagination?: Pagination;
  idempotent_replay?: boolean;
}

export interface ErrorBody {
  code: string;
  message: string;
}

export interface Envelope<T> {
  data: T | null;
  meta: Meta;
  error: ErrorBody | null;
}

export interface Identity {
  key_id: string;
  name: string;
  role: Role;
  permissions: string[];
}

export interface HealthLive {
  status: "live";
  version: string;
}

export interface HealthReady {
  status: "ready";
  models: Record<string, { version: string; status: string }>;
  workers: number;
  queue_depth: number;
  max_queue: number;
}

export interface Limits {
  max_upload_bytes: number;
  max_pixels: number;
  max_side: number;
  min_side: number;
  max_pdf_pages: number;
  pdf_dpi: number;
  preview_max_bytes: number;
  preview_max_pages: number;
  max_queue: number;
  job_timeout_s: number;
  rate_limit_per_minute: number;
}

export interface Backend {
  requested: string;
  selected: string | null;
  reason: string;
  [key: string]: unknown;
}

export interface Capabilities {
  api_version: string;
  export_formats: ExportFormat[];
  input_mime_types: string[];
  limits: Limits;
  languages: { code: string; script: string; status: string }[];
  backend: Backend;
  features: Record<string, boolean>;
}

export interface SystemInfo {
  version: string;
  cpu: { count: number | null; percent: number };
  memory: { total_bytes: number; available_bytes: number; percent: number };
  disk: { data_dir_free_bytes: number; data_dir_total_bytes: number };
  backend: Backend;
  jobs: { workers: number; alive_workers: number; queue_depth: number; max_queue: number };
  metadata_schema_version: number;
}

export interface ModelFamily {
  family: string;
  task: string;
  active_version: string | null;
  active_status: string | null;
  version_count: number;
}

export interface ModelVersion {
  family: string;
  version: string;
  task: string;
  status: string;
  checkpoint_sha256: string;
  registered_at: number;
  updated_at: number;
  active: boolean;
}

export interface ProvenanceDataset {
  id: string;
  version: string;
  manifest_sha256: string;
  splits_used?: Record<string, string>;
  license_purpose?: string;
  license_allowed?: boolean;
  research_only?: boolean;
}

export interface Provenance {
  model_name?: string;
  model_family?: string;
  model_version?: string;
  task?: string;
  track?: string;
  architecture?: string;
  architecture_version?: string;
  initialization_method?: string;
  initialization_detail?: string;
  pretrained_weights_used?: boolean;
  parent_checkpoint_sha256?: string | null;
  external_weights_source?: string | null;
  datasets?: ProvenanceDataset[];
  training_config_sha256?: string;
  git_commit?: string;
  seed?: number;
  tokenizer_sha256?: string;
  checkpoint_file?: string;
  checkpoint_sha256?: string;
  parameter_count?: number;
  created_at?: string;
  training_summary?: Record<string, unknown>;
  evaluation?: Record<string, unknown> | null;
  research_only?: boolean;
  smoke_test?: boolean;
  [key: string]: unknown;
}

export interface ModelVersionDetail extends Omit<ModelVersion, "active"> {
  provenance: Provenance;
}

export interface DocumentInfo {
  id: string;
  filename: string;
  mime: string;
  bytes: number;
  sha256: string;
  pages: number | null;
  created_at: string;
  status: DocumentStatus;
}

export interface Job {
  id: string;
  document_id: string;
  status: JobStatus;
  error: ErrorBody | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  progress: { stage: JobStatus; fraction: number | null };
  cancel_requested: boolean;
  result_available: boolean;
  idempotency_key: string | null;
}

export interface ExperimentRun {
  run_id: string;
  name: string;
  task: string;
  status: string;
  created_at: number;
  updated_at: number;
  config_sha256?: string;
  device?: string;
  git_commit?: string;
  summary?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface MetricPoint {
  step: number;
  key: string;
  value: number;
  ts: number;
}

export interface DatasetInfo {
  id: string | null;
  name: string | null;
  version: string | null;
  origin: string | null;
  license: {
    spdx: string | null;
    commercial_use: string | null;
    redistribution: string | null;
    verified: boolean | null;
  };
  tasks: string[];
  languages: string[];
  splits: Record<string, number | null>;
}

export interface ApiKeyInfo {
  id: string;
  name: string;
  role: Role;
  prefix: string;
  created_at: string;
  revoked_at: string | null;
  last_used_at: string | null;
}

export interface CreatedApiKey extends ApiKeyInfo {
  key: string;
  warning: string;
}

// ---------------------------------------------------------------- OCRResult (schema 1.0)
export type Point = [number, number];

export interface OcrWarning {
  code: string;
  message: string;
}

export interface ModelRef {
  family: string;
  version: string;
  checkpoint_sha256: string;
  status: string;
  smoke_test: boolean;
  track: string;
}

export interface Word {
  polygon: Point[];
  text: string;
  score: number;
  detection_score: number;
  script: string | null;
}

export interface Line {
  id: string;
  polygon: Point[];
  text: string;
  words: Word[];
  reading_order: number;
  script: string | null;
  language_hints: string[];
  direction: "ltr" | "rtl";
  score: number;
  low_confidence: boolean;
}

/** Reference to a source word: `pages[].blocks[].lines[id=line_id].words[word_index]`. */
export interface WordRef {
  line_id: string;
  word_index: number;
}

export interface TableCell {
  row: number;
  col: number;
  row_span?: number;
  col_span?: number;
  polygon: Point[];
  text: string;
  /** Source words, for provenance. */
  words?: WordRef[];
}

export interface Table {
  structure_version: string;
  n_rows: number;
  n_cols: number;
  ruled: boolean;
  /** False when merged cells or stray words would make CSV misleading (server refuses table_csv export). */
  csv_valid: boolean;
  cells: TableCell[];
  warnings?: string[];
}

/**
 * Known layout classes. "text" is used when no layout model is active or the line lies outside
 * every layout region. The server may add classes, so `Block.type` stays a plain string.
 */
export type KnownBlockType =
  | "title"
  | "heading"
  | "paragraph"
  | "list"
  | "table"
  | "figure"
  | "caption"
  | "header"
  | "page_number"
  | "form_field"
  | "text";

export interface Block {
  id: string;
  /** Layout class (see KnownBlockType); older results omit it, meaning "text". */
  type?: string;
  /** Raw layout region score, not calibrated. Null/absent without a layout model. */
  layout_score?: number | null;
  polygon: Point[];
  reading_order: number;
  /** May be empty (e.g. figure blocks). */
  lines: Line[];
  table?: Table | null;
}

export interface Page {
  index: number;
  width: number;
  height: number;
  rotation_applied: number;
  quality: { blur_variance: number; contrast: number; skew_degrees: number };
  blocks: Block[];
  text: string;
  warnings: OcrWarning[];
  timings_ms: Record<string, number>;
  error: OcrWarning | null;
}

export interface OCRResult {
  schema_version: string;
  request_id: string;
  document_id: string | null;
  created_at: string;
  source: Record<string, unknown>;
  models: Record<string, ModelRef>;
  preprocessing_version: string;
  pages: Page[];
  warnings: OcrWarning[];
  timings_ms: Record<string, number>;
  /** Document-level analysis (classification + fields). Absent in older results. */
  document?: DocumentAnalysis | null;
}

export interface SourceWords {
  refs: WordRef[];
  /** Word polygons, parallel to `refs` (original page pixels). */
  polygons: Point[][];
  /** Minimum raw recognizer score of the source words (not calibrated). */
  min_score: number;
}

export interface KeyValue {
  key: string;
  value: string | null;
  key_source: SourceWords;
  value_source: SourceWords | null;
  block_id: string;
  ambiguous?: boolean;
}

export interface Entity {
  type: string;
  text: string;
  normalized?: string | null;
  source: SourceWords;
}

export interface DocumentFields {
  version: string;
  key_values: KeyValue[];
  entities: Entity[];
  warnings: string[];
}

export interface DocumentClass {
  label: string;
  /** Raw softmax score of a synthetic-trained classifier; not calibrated. */
  score: number;
  alternatives: [string, number][];
  model: ModelRef;
}

export interface DocumentAnalysis {
  classification?: DocumentClass | null;
  fields?: DocumentFields | null;
}
