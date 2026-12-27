import { getStoredToken } from "./storage";
import type {
  AssetDetail,
  AuthTokenResponse,
  EvidenceRef,
  JobStatus,
  QAResponse,
  SearchResponse,
  UploadIntentResponse,
  UserProfile,
  Workspace,
} from "./types";

const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL || "http://localhost:8000").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }
  if (token) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  const res = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const payload = await res.json();
      if (payload?.detail) detail = String(payload.detail);
    } catch {
      // keep HTTP status fallback
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

// A cold rerank and reader swap can each involve a model load. This is a client
// transport guard. The release deadline is evaluated against actual elapsed time.
const INFERENCE_REQUEST_TIMEOUT_MS = 300_000;

function inferenceRequest<T>(path: string, body: object, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(INFERENCE_REQUEST_TIMEOUT_MS);
  return apiFetch<T>(path, { method: "POST", body: JSON.stringify(body), signal: signal ? AbortSignal.any([signal, timeout]) : timeout });
}

export function inferenceError(err: unknown, fallback: string) {
  if (err instanceof DOMException && err.name === "TimeoutError" || err instanceof ApiError && err.status === 504) {
    return "Đã hết thời gian chờ phản hồi từ dịch vụ AI.";
  }
  if (err instanceof ApiError && err.status === 429) return "Dịch vụ AI đang bận. Vui lòng thử lại sau.";
  if (err instanceof ApiError && err.status === 503) return "Dịch vụ AI tạm thời không khả dụng.";
  return err instanceof Error ? err.message : fallback;
}

export const api = {
  healthReady: () => apiFetch<{ status: string; checks: Record<string, string> }>("/health/ready"),
  register: (body: { email: string; password: string; display_name: string; workspace_name?: string }) =>
    apiFetch<AuthTokenResponse>("/v1/auth/register", { method: "POST", body: JSON.stringify(body) }),
  login: (body: { email: string; password: string }) =>
    apiFetch<AuthTokenResponse>("/v1/auth/login", { method: "POST", body: JSON.stringify(body) }),
  me: () => apiFetch<{ user: UserProfile; workspaces: Workspace[] }>("/v1/auth/me"),
  listWorkspaces: () => apiFetch<Workspace[]>("/v1/workspaces"),
  createWorkspace: (name: string) =>
    apiFetch<Workspace>("/v1/workspaces", { method: "POST", body: JSON.stringify({ name }) }),
  listAssets: (workspaceId: string, kind?: string) => {
    const qs = new URLSearchParams({ workspace_id: workspaceId });
    if (kind) qs.set("kind", kind);
    return apiFetch<{ items: AssetDetail[]; count: number }>(`/v1/assets?${qs.toString()}`);
  },
  getAsset: (workspaceId: string, assetId: string) =>
    apiFetch<AssetDetail>(`/v1/assets/${assetId}?workspace_id=${encodeURIComponent(workspaceId)}`),
  createUploadIntent: (body: {
    workspace_id: string;
    filename: string;
    mime: string;
    size_bytes: number;
    sha256: string;
    idempotency_key: string;
  }) => apiFetch<UploadIntentResponse>("/v1/assets/uploads", { method: "POST", body: JSON.stringify(body) }),
  completeUpload: (workspaceId: string, assetId: string) =>
    apiFetch<JobStatus>(`/v1/assets/${assetId}/complete?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "POST",
    }),
  reindexAsset: (workspaceId: string, assetId: string) =>
    apiFetch<JobStatus>(`/v1/assets/${assetId}/reindex?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "POST",
    }),
  deleteAsset: (workspaceId: string, assetId: string) =>
    apiFetch<JobStatus>(`/v1/assets/${assetId}?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "DELETE",
    }),
  getJob: (workspaceId: string, jobId: string) =>
    apiFetch<JobStatus>(`/v1/jobs/${jobId}?workspace_id=${encodeURIComponent(workspaceId)}`),
  retryJob: (workspaceId: string, jobId: string) =>
    apiFetch<JobStatus>(`/v1/jobs/${jobId}/retry?workspace_id=${encodeURIComponent(workspaceId)}`, {
      method: "POST",
    }),
  search: (
    body: {
      workspace_id: string;
      query?: string;
      query_image_b64?: string;
      query_bbox?: number[];
      image_weight?: number;
      target_kind?: "image" | "video" | "audio" | null;
      top_k?: number;
      mode?: "hybrid" | "dense" | "bm25";
      rerank_moments?: boolean;
    },
    signal?: AbortSignal,
  ) => inferenceRequest<SearchResponse>("/v1/search", body, signal),
  askQA: (
    body: { workspace_id: string; question: string; asset_ids?: string[]; evidence_refs?: EvidenceRef[]; top_k?: number },
    signal?: AbortSignal,
  ) => inferenceRequest<QAResponse>("/v1/qa", body, signal),
};

export function putBlobWithProgress(
  uploadUrl: string,
  file: File,
  onProgress: (pct: number) => void,
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("PUT", uploadUrl, true);
    xhr.setRequestHeader("Content-Type", file.type || "application/octet-stream");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) onProgress(Math.round((ev.loaded / ev.total) * 100));
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) resolve();
      else reject(new Error(`Upload failed (${xhr.status})`));
    };
    xhr.onerror = () => reject(new Error("Network error during direct S3 upload"));
    xhr.send(file);
  });
}
