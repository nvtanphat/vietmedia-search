export type MediaKind = "image" | "video" | "audio";

export interface UserProfile {
  id: string;
  email: string;
  display_name: string;
}

export interface Workspace {
  id: string;
  name: string;
  quota_bytes: number;
  role: "owner" | "editor" | "viewer";
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in_s: number;
  user: UserProfile;
  workspaces: Workspace[];
}

export interface SegmentSummary {
  id: string;
  kind: string;
  unit_key?: string | null;
  start_ms: number | null;
  end_ms: number | null;
  bbox?: number[] | null;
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
  asset_version_id: string | null;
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

export interface SearchResultItem extends EvidenceRef {
  asset_id: string;
  segment_id: string | null;
  filename: string;
  kind: MediaKind;
  indexing_mode: string;
  segment_kind?: string | null;
  unit_key?: string | null;
  start_ms: number | null;
  end_ms: number | null;
  bbox?: number[] | null;
  matched_modality?: string | null;
  snippet?: string | null;
  rank: number;
  ranking_score: number;
  thumbnail_url: string | null;
  evidence: Array<{ type: string; segment_id?: string; segment_kind?: string; indexing_mode?: string }>;
}

export interface SearchResponse {
  search_run_id: string;
  index_generation: string;
  routed_intent: string;
  routing_uncertainty?: string | null;
  degraded: boolean;
  degraded_reason: string | null;
  lexical_sources: string[];
  results: SearchResultItem[];
  moments?: VideoMoment[];
  latency_ms: { total: number; retrieval: number; rerank: number };
}

export interface EvidenceRef {
  asset_version_id?: string | null;
  generation?: string | null;
  asset_id: string;
  segment_id?: string | null;
  start_ms?: number | null;
  end_ms?: number | null;
  bbox?: number[] | null;
}

export interface VideoMoment extends EvidenceRef {
  segment_id: string;
  anchor_segment_id: string;
  start_ms: number;
  end_ms: number;
  score: number;
  modality: string;
  reranked: boolean;
}

export interface MediaEvidence extends EvidenceRef {
  filename: string;
  kind: MediaKind;
  thumbnail_url: string | null;
  duration_ms?: number | null;
  snippet?: string | null;
  matched_modality?: string | null;
}

export interface CitationItem extends EvidenceRef {
  frame_ms?: number | null;
  evidence_id: string;
  asset_id: string;
  asset_version_id?: string | null;
  filename: string;
  kind: MediaKind;
  media_type?: string | null;
  segment_id: string | null;
  start_ms: number | null;
  end_ms: number | null;
  bbox?: number[] | null;
  audio_events?: string[] | null;
}

export interface QALatencyBreakdown {
  retrieval_ms: number;
  media_load_ms: number;
  queue_wait_ms: number;
  model_load_ms: number;
  rerank_ms: number;
  qa_inference_ms: number;
  selective_verify_ms: number;
  total_ms: number;
}

export interface QAResponse {
  request_id: string;
  status: "answered" | "insufficient_evidence" | "refused" | "invalid_output" | "generation_error";
  qa_mode: string;
  answer_vi: string;
  citations: CitationItem[];
  schema_valid: boolean | null;
  validation_error: string | null;
  numeric_consistency_status?: string;
  semantic_claim_support_status: string;
  model_version: string;
  adapter_sha256: string | null;
  latency_ms: number;
  latency_breakdown_ms?: QALatencyBreakdown;
}
