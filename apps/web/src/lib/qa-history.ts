import type { QAResponse } from "@/lib/types";

export interface SavedQaSession {
  id: string;
  workspace_id: string;
  workspace_name: string;
  question: string;
  response: QAResponse;
  created_at: string;
}

const HISTORY_KEY_PREFIX = "vms_qa_history_v1:";
const MAX_SAVED_SESSIONS = 40;

function keyFor(workspaceId: string): string {
  return `${HISTORY_KEY_PREFIX}${workspaceId}`;
}

export function loadQaHistory(workspaceId: string): SavedQaSession[] {
  if (typeof window === "undefined" || !workspaceId) return [];
  try {
    const raw = window.localStorage.getItem(keyFor(workspaceId));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    return Array.isArray(parsed) ? (parsed as SavedQaSession[]) : [];
  } catch {
    return [];
  }
}

function writeQaHistory(workspaceId: string, sessions: SavedQaSession[]): void {
  if (typeof window === "undefined" || !workspaceId) return;
  try {
    window.localStorage.setItem(keyFor(workspaceId), JSON.stringify(sessions.slice(0, MAX_SAVED_SESSIONS)));
  } catch {
    // Ignore storage quota errors cleanly.
  }
}

export function saveQaSession(entry: SavedQaSession): SavedQaSession[] {
  const prev = loadQaHistory(entry.workspace_id).filter((s) => s.id !== entry.id);
  const next = [entry, ...prev].slice(0, MAX_SAVED_SESSIONS);
  writeQaHistory(entry.workspace_id, next);
  return next;
}

export function removeQaSession(workspaceId: string, sessionId: string): SavedQaSession[] {
  const next = loadQaHistory(workspaceId).filter((s) => s.id !== sessionId);
  writeQaHistory(workspaceId, next);
  return next;
}

export function clearQaHistory(workspaceId: string): void {
  if (typeof window === "undefined" || !workspaceId) return;
  window.localStorage.removeItem(keyFor(workspaceId));
}

export function formatShortDateVi(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit", year: "numeric" });
}
