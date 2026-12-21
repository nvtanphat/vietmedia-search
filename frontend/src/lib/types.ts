export type MediaKind = "image" | "video";

export interface Workspace {
  id: string;
  name: string;
  quota_bytes: number;
  role: "owner" | "editor" | "viewer";
  created_at: string;
}

export interface SegmentSummary {
  id: string;
  kind: string;
  start_ms: number | null;
  end_ms: number | null;
  thumbnail_url: string | null;
  feature_state: string;
}

export interface AssetDetail {
  id: string;
  workspace_id: string;
  kind: MediaKind;
  filename: string;
  status: string;
  active_generation: string | null;
  preview_url: string | null;
  mime: string;
  bytes: number;
  duration_ms: number | null;
  has_audio: boolean;
  segments: SegmentSummary[];
  created_at: string;
  updated_at: string;
}

export interface UploadIntentResponse {
  asset_id: string;
  asset_version_id: string;
  status: string;
  blob_key: string;
  upload_url: string;
  expires_in_s: number;
  idempotent_replay: boolean;
}

export interface JobStatus {
  id: string;
  workspace_id: string;
  asset_id: string;
  generation: string;
  job_type: string;
  state: string;
  stage: string;
  progress_pct: number;
  attempt: number;
  retryable: boolean;
  last_error: string | null;
  updated_at: string;
}

export interface SearchResultItem {
  asset_id: string;
  segment_id: string | null;
  filename: string;
  kind: MediaKind;
  start_ms: number | null;
  end_ms: number | null;
  rank: number;
  ranking_score: number;
  thumbnail_url: string | null;
  evidence: Array<{ type: string; segment_id?: string }>;
}

export interface SearchResponse {
  search_run_id: string;
  index_generation: string;
  routed_intent: string;
  degraded: boolean;
  results: SearchResultItem[];
  latency_ms: { total: number; retrieval: number; rerank: number };
}

export interface CitationItem {
  evidence_id: string;
  asset_id: string;
  filename: string;
  kind: MediaKind;
  segment_id: string | null;
  start_ms: number | null;
  end_ms: number | null;
}

export interface QAResponse {
  request_id: string;
  status: "answered" | "insufficient_evidence" | "degraded" | "invalid_output";
  qa_mode: string;
  answer_vi: string;
  citations: CitationItem[];
  schema_valid: boolean | null;
  semantic_claim_support_status: string;
  model_version: string;
  adapter_sha256: string | null;
  latency_ms: number;
}
