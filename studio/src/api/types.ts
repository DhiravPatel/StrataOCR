// Types mirroring the StrataOCR REST API v1 (strataocr/api/app.py) and the OCRResult
// contract (strataocr/pipeline/schema.py). Keep in sync with docs/api/README.md.

export type Role = "admin" | "operator" | "reviewer" | "readonly";
/** `partial`: some pages failed; the result exists and failed pages carry `error` (REQ-BAT-001). */
export type JobStatus = "queued" | "running" | "succeeded" | "partial" | "failed" | "cancelled";
/** Pipeline profile (spec §14.2), listed with descriptions in `/capabilities`. */
export type ProfileName = "fast" | "balanced" | "accurate";
export type DocumentStatus = "uploaded" | JobStatus;
/** Whole-document export formats. "table_csv" exports a single table (see ApiClient.exportTable). */
export type ExportFormat = "json" | "txt" | "best_txt" | "md" | "csv" | "html" | "table_csv" | "alto" | "hocr";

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

export type AuthMode = "session" | "api_key";

/** GET /me. `key_id` is null for browser sessions; `user_id` is null for API keys. */
export interface Identity {
  key_id: string | null;
  user_id?: string | null;
  name: string;
  role: Role;
  auth?: AuthMode;
  permissions: string[];
}

/** A Studio user account (password hashes are never returned). */
export interface UserInfo {
  id: string;
  username: string;
  display_name: string;
  role: Role;
  created_at: string;
  password_changed_at: string | null;
  disabled_at: string | null;
  last_login_at: string | null;
  locked_until: string | null;
  active: boolean;
  /** Two-factor authentication (TOTP) is enabled for this account. */
  mfa_enabled: boolean;
}

/** Returned when the server generated a password: shown once, never stored by Studio. */
export interface OneTimePassword {
  password?: string;
  warning?: string;
}

export type CreatedUser = UserInfo & OneTimePassword;
export type PasswordResetResult = UserInfo & OneTimePassword & { sessions_revoked: number };

/** POST /auth/login, GET /auth/session, POST /auth/password. */
export interface SessionInfo {
  user: UserInfo;
  csrf_token: string;
  expires_at: string;
  idle_timeout_s: number;
}

// ------------------------------------------------------------------ two-factor authentication (TOTP)
/** POST /auth/login when the password was right but a second factor is still owed: no cookie, no CSRF token. */
export interface MfaChallenge {
  mfa_required: true;
  next: "mfa_verify" | "mfa_enroll";
  /** Single-use, short-lived bearer for the next step. Kept in component memory only, never stored. */
  challenge: string;
  expires_at: string;
}

export type LoginResponse = SessionInfo | MfaChallenge;

/** POST /auth/mfa/enroll/start. The secret is shown once and held only in component state. */
export interface MfaEnrollment {
  secret: string;
  otpauth_uri: string;
  digits: number;
  period: number;
  warning: string;
}

/** Single-use recovery codes, shown once. */
export interface RecoveryCodes {
  recovery_codes: string[];
  warning: string;
}

/** POST /auth/mfa/enroll/confirm: a fresh session (new CSRF token) plus the recovery codes. */
export type MfaEnrolledSession = SessionInfo & RecoveryCodes;

/** GET /auth/mfa (browser sessions only). */
export interface MfaStatus {
  enabled: boolean;
  enabled_at: string | null;
  recovery_codes_left: number;
  required_by_policy: boolean;
}

export type MfaPolicyValue = "none" | "admin" | "all";

/** GET/PUT /admin/security/mfa-policy. */
export interface MfaPolicy {
  require_mfa_for: MfaPolicyValue;
  choices: MfaPolicyValue[];
}

export type MfaResetResult = UserInfo & { sessions_revoked: number };

export interface AuditEvent {
  id: number;
  ts: string;
  key_id: string | null;
  user_id: string | null;
  username: string | null;
  key_name: string | null;
  action: string;
  target: string | null;
  request_id: string | null;
  detail: Record<string, unknown> | null;
}

export interface AuditQuery {
  limit?: number;
  offset?: number;
  action?: string;
  actor?: string;
  since?: string;
  until?: string;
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

/** Per-language evidence from `/capabilities` (spec §24). Older servers send only code, script and status. */
export interface LanguageCapability {
  code: string;
  script: string;
  /** "supported" only when the owner's quality target is met on real held-out data; otherwise "experimental". */
  status: string;
  /** "alpha" when the served models have a comparable real held-out test report; otherwise "experimental". */
  maturity?: string;
  real_test?: {
    dataset: string;
    split: string;
    page_cer: number | null;
    page_cer_ci95: number[] | null;
    page_aer?: number | null;
    books: number | null;
    pages: number | null;
    comparable: boolean;
    report_created_at: string | null;
    scope: string;
  } | null;
  quality_target_max_page_cer?: number | null;
}

export interface Capabilities {
  api_version: string;
  export_formats: ExportFormat[];
  input_mime_types: string[];
  limits: Limits;
  languages: LanguageCapability[];
  /** Absent from servers before profiles. */
  profiles?: ProfileInfo[];
  backend: Backend;
  features: Record<string, boolean>;
}

export interface ProfileInfo {
  name: ProfileName;
  description: string;
  default: boolean;
  settings: Record<string, unknown>;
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

// ------------------------------------------------------------ held-out evaluation & comparison (T-021)
export type DatasetOrigin = "synthetic" | "public" | "internal" | "user_provided";

/** Summary of one held-out evaluation report written by `strataocr evaluate` (no samples, no error examples). */
export interface EvaluationSummary {
  task: string | null;
  dataset: {
    id: string | null;
    version: string | null;
    origin: DatasetOrigin | string | null;
    license: string | null;
    split_annotations_sha256: string | null;
  };
  split: string | null;
  samples: number | null;
  created_at: string | null;
  evaluator_git_commit: string | null;
  metrics: Record<string, number>;
  primary_metric: string | null;
}

export type MetricChange = "better" | "worse" | "equal" | "within_noise" | "untested";

export interface MetricComparison {
  metric: string;
  a: number | null;
  b: number | null;
  /** b - a (null when either side is missing). */
  delta: number | null;
  higher_is_better: boolean;
  n_a: number | null;
  n_b: number | null;
  /** Approximate unpaired 95% noise band for proportion-type metrics; null when not estimable. */
  noise_95: number | null;
  change: MetricChange | null;
  /** Which test decided `change`: a paired bootstrap over per-sample results, or the unpaired band. */
  test?: "paired_bootstrap" | "unpaired_normal_approx" | null;
  /** Present when both reports carry per-sample results for the same samples (report_version 2). */
  paired?: PairedBootstrap;
}

export interface PairedBootstrap {
  delta: number;
  ci95: [number, number];
  p_value: number;
  resamples: number;
  seed: number;
  n: number;
}

export interface PrimaryComparison extends MetricComparison {
  b_at_least_as_good: boolean;
  rule: string;
}

export interface SplitComparison {
  task: string | null;
  dataset: {
    id: string | null;
    version: string | null;
    origin: DatasetOrigin | string | null;
    split: string | null;
    split_annotations_sha256: string | null;
    samples: number | null;
  };
  evaluated_at: { a: string | null; b: string | null };
  /** How changes were decided for this split (paired bootstrap or unpaired approximation). */
  statistics?: string;
  comparable: boolean;
  reasons: string[];
  warnings: string[];
  metrics: MetricComparison[];
  primary: PrimaryComparison | null;
  breakdown: { by: string; metric: string; rows: (MetricComparison & { group: string })[] } | null;
}

export interface VersionComparison {
  family: string;
  a: string;
  b: string;
  comparisons: SplitComparison[];
  only_a: EvaluationSummary[];
  only_b: EvaluationSummary[];
  methodology: string;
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
  /** Absent from servers before profiles; treat as "balanced". */
  profile?: ProfileName;
  /** Runs so far, including retries. */
  attempts?: number;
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
  /** Lowest raw per-character score (result schema 1.1; absent in older results). Not calibrated. */
  min_char_score?: number | null;
  /** Probability the word is correct, only when a calibration for this exact configuration exists (schema 1.3). */
  calibrated_confidence?: number | null;
}

/** Grapheme-cluster offsets into `Line.text` (end exclusive) of characters below the review threshold. */
export interface ScoreSpan {
  start: number;
  end: number;
  score: number;
}

export interface Line {
  id: string;
  polygon: Point[];
  text: string;
  words: Word[];
  reading_order: number;
  script: string | null;
  /** Share of the line's script-bearing characters in `script` (schema 1.1; not a probability). */
  script_score?: number | null;
  language_hints: string[];
  direction: "ltr" | "rtl";
  /** Clockwise turn that makes the line horizontal (schema 1.4); absent in older results. */
  rotation?: 0 | 90 | 270;
  score: number;
  low_confidence: boolean;
  /** Result schema 1.1; absent in older results. Raw scores, not calibrated. */
  min_token_score?: number | null;
  low_confidence_spans?: ScoreSpan[];
  /** Mean calibrated word confidence (schema 1.3); null without an applicable calibration. */
  calibrated_confidence?: number | null;
  /** The whole word when the line's last word goes on in the next line (schema 1.7). */
  whole_word?: string | null;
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
  | "footer"
  | "footnote"
  | "signature"
  | "stamp"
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

/** The PDF page's own text (schema 1.5). Reported next to the OCR result, never mixed into it. */
export interface PdfTextLayer {
  text: string;
  reliable: boolean;
  issues: string[];
  ocr_agreement: number | null;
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
  pdf_text_layer?: PdfTextLayer | null;
}

export interface OCRResult {
  schema_version: string;
  request_id: string;
  document_id: string | null;
  created_at: string;
  source: Record<string, unknown>;
  models: Record<string, ModelRef>;
  preprocessing_version: string;
  /** Pipeline profile; schema 1.2 and later. */
  profile?: ProfileName | null;
  /** The calibration report behind `calibrated_confidence` values (schema 1.3); null when none applies. */
  calibration?: { report_id: string; method: string; target: string } | null;
  /** The word counts the language model used (schema 1.6); null when none are in use. */
  word_counts?: { name: string; sha256: string } | null;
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

// ------------------------------------------------------------------ annotations (T-035)
export type AnnotationStatus = "draft" | "submitted" | "approved" | "rejected";
export type RegionLevel = "word" | "line" | "block";
export type AuthorKind = "session" | "api_key";

/** One annotated region; coordinates are original page pixels, top-left origin (ADR-0006). */
export interface AnnRegion {
  id: string;
  level: RegionLevel;
  polygon: Point[];
  text: string | null;
  language: string | null;
  category: string | null;
  group: string | null;
  order: number | null;
  ignore: boolean;
}

export interface AnnCell {
  row: number;
  col: number;
  row_span: number;
  col_span: number;
  region_id: string;
}

export interface AnnTable {
  id: string;
  region_id: string | null;
  n_rows: number;
  n_cols: number;
  cells: AnnCell[];
}

export interface AnnotationContent {
  schema_version: 1;
  width: number;
  height: number;
  regions: AnnRegion[];
  tables: AnnTable[];
}

/** List row (GET /annotations). `author_id` is the author of the CURRENT revision. */
export interface AnnotationSummary {
  id: string;
  document_id: string;
  page_index: number;
  status: AnnotationStatus;
  current_revision: number;
  source_job_id: string | null;
  created_at: string;
  updated_at: string;
  reviewed_by: string | null;
  reviewed_at: string | null;
  review_comment: string | null;
  author_id: string;
  author_kind: AuthorKind | string;
  filename: string | null;
}

/** GET /annotations/{id}[?revision=n]: summary plus the content of `revision`. */
export interface AnnotationView extends AnnotationSummary {
  revision: number;
  content: AnnotationContent;
}

export type RevisionChanges =
  | { added: number; removed: number; text_changed: number; geometry_changed: number; attributes_changed: number; tables_changed: number }
  | { regions: number; tables: number };

export interface AnnotationRevision {
  revision: number;
  sha256: string;
  bytes: number;
  author_id: string;
  author_kind: AuthorKind | string;
  created_at: string;
  comment: string | null;
  changes: RevisionChanges;
}

export type ExportStatus = "queued" | "running" | "succeeded" | "failed" | "deleted";
export type DatasetSplit = "train" | "validation" | "test";

export interface ExportValidation {
  structure_ok: boolean;
  license_blocked: boolean;
  errors: { code: string; message: string }[];
  stats: Record<string, unknown>;
}

export interface AnnotationExport {
  id: string;
  status: ExportStatus;
  dataset_id: string;
  dataset_version: string;
  split: DatasetSplit;
  created_by: string;
  created_at: string;
  finished_at: string | null;
  error: string | null;
  pages: number | null;
  archive_sha256: string | null;
  archive_bytes: number | null;
  validation: ExportValidation | null;
  annotations: number;
  documents: number;
}

export interface ExportCreate {
  dataset_id: string;
  version?: string;
  split?: DatasetSplit;
  description?: string;
}
