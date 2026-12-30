import type { QAResponse } from "@/lib/types";
import { isHistoryEligible } from "@/lib/qa-status";

export interface SavedQaSession {
  id: string;
  user_id: string;
  workspace_id: string;
  workspace_name: string;
  question: string;
  response: QAResponse;
  created_at: string;
}

const HISTORY_KEY_PREFIX = "vms_qa_history_v2:";
const MAX_SAVED_SESSIONS = 40;

function keyFor(userId: string, workspaceId: string): string {
  return `${HISTORY_KEY_PREFIX}${encodeURIComponent(userId)}:${encodeURIComponent(workspaceId)}`;
}

export function loadQaHistory(userId: string, workspaceId: string): SavedQaSession[] {
  if (typeof window === "undefined" || !userId || !workspaceId) return [];
  try {
    const raw = window.localStorage.getItem(keyFor(userId, workspaceId));
    if (!raw) return [];
    const parsed = JSON.parse(raw) as unknown;
    if (!Array.isArray(parsed)) return [];
    return (parsed as SavedQaSession[]).filter(
      (s) =>
        s != null &&
        s.user_id === userId &&
        s.workspace_id === workspaceId &&
        s.response != null &&
        isHistoryEligible(s.response),
    );
  } catch {
    return [];
  }
}

function writeQaHistory(userId: string, workspaceId: string, sessions: SavedQaSession[]): void {
  if (typeof window === "undefined" || !userId || !workspaceId) return;
  try {
    window.localStorage.setItem(keyFor(userId, workspaceId), JSON.stringify(sessions.slice(0, MAX_SAVED_SESSIONS)));
  } catch {
    // Ignore storage quota errors cleanly.
  }
}

export function saveQaSession(entry: SavedQaSession): SavedQaSession[] {
  if (!entry.user_id || !entry.workspace_id || !entry.response || !isHistoryEligible(entry.response)) return [];
  const prev = loadQaHistory(entry.user_id, entry.workspace_id).filter((s) => s.id !== entry.id);
  const next = [entry, ...prev].slice(0, MAX_SAVED_SESSIONS);
  writeQaHistory(entry.user_id, entry.workspace_id, next);
  return next;
}

export function removeQaSession(userId: string, workspaceId: string, sessionId: string): SavedQaSession[] {
  const next = loadQaHistory(userId, workspaceId).filter((s) => s.id !== sessionId);
  writeQaHistory(userId, workspaceId, next);
  return next;
}

export function clearQaHistory(userId: string, workspaceId: string): void {
  if (typeof window === "undefined" || !userId || !workspaceId) return;
  window.localStorage.removeItem(keyFor(userId, workspaceId));
}

export function formatShortDateVi(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString("vi-VN", { day: "2-digit", month: "2-digit", year: "numeric" });
}
