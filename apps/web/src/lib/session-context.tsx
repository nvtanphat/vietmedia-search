"use client";

import { createContext, useCallback, useContext, useEffect, useState } from "react";
import { api } from "@/lib/api";
import { clearStoredSession, getStoredToken, getStoredWorkspaceId, setStoredWorkspaceId } from "@/lib/storage";
import { evidenceKey, toggleEvidence } from "./evidence";
import type { MediaEvidence, UserProfile, Workspace } from "@/lib/types";

interface SessionContextValue {
  health: "checking" | "ready" | "offline";
  user: UserProfile | null;
  workspaces: Workspace[];
  activeWs: string;
  selectedMedia: MediaEvidence[];
  setAuthSession: (u: UserProfile, wss: Workspace[], wsId: string) => void;
  changeWorkspace: (id: string) => void;
  logout: () => void;
  openAuth: () => void;
  toggleSelectedMedia: (item: MediaEvidence) => void;
  removeSelectedMedia: (assetId: string) => void;
  clearSelectedMedia: () => void;
  addSelectedMedia: (items: MediaEvidence[]) => void;
}

const SessionContext = createContext<SessionContextValue | null>(null);

export function useSession(): SessionContextValue {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used inside SessionProvider");
  return ctx;
}

function useSelectionState() {
  const [selectedMedia, setSelectedMedia] = useState<MediaEvidence[]>([]);
  const toggleSelectedMedia = useCallback((item: MediaEvidence) => {
    setSelectedMedia((prev) => toggleEvidence(prev, item));
  }, []);
  const removeSelectedMedia = useCallback((assetId: string) => {
    setSelectedMedia((prev) => prev.filter((m) => m.asset_id !== assetId));
  }, []);
  const addSelectedMedia = useCallback((items: MediaEvidence[]) => {
    setSelectedMedia((prev) => {
      const unique = new Map(prev.map((m) => [evidenceKey(m), m]));
      for (const item of items) {
        if (!unique.has(evidenceKey(item))) unique.set(evidenceKey(item), item);
      }
      return Array.from(unique.values());
    });
  }, []);
  const clearSelectedMedia = useCallback(() => setSelectedMedia([]), []);
  return { selectedMedia, addSelectedMedia, toggleSelectedMedia, removeSelectedMedia, clearSelectedMedia };
}

function useAuthLifecycle() {
  const [health, setHealth] = useState<"checking" | "ready" | "offline">("checking");
  const [user, setUser] = useState<UserProfile | null>(null);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWs, setActiveWs] = useState("");

  const loadSession = useCallback(async () => {
    const savedWs = getStoredWorkspaceId();
    setActiveWs(savedWs);
    if (!getStoredToken()) { setUser(null); setWorkspaces([]); return; }
    try {
      const me = await api.me();
      setUser(me.user);
      setWorkspaces(me.workspaces);
      if (!savedWs && me.workspaces[0]) { setStoredWorkspaceId(me.workspaces[0].id); setActiveWs(me.workspaces[0].id); }
    } catch { clearStoredSession(); setUser(null); setWorkspaces([]); setActiveWs(""); }
  }, []);

  useEffect(() => {
    void loadSession();
    api.healthReady().then((r) => setHealth(r.status === "ready" ? "ready" : "offline")).catch(() => setHealth("offline"));
  }, [loadSession]);

  return { health, user, workspaces, activeWs, setUser, setWorkspaces, setActiveWs };
}

export function SessionProvider({ children, onOpenAuth }: { children: React.ReactNode; onOpenAuth: () => void }) {
  const auth = useAuthLifecycle();
  const sel = useSelectionState();

  const setAuthSession = useCallback((u: UserProfile, wss: Workspace[], wsId: string) => {
    auth.setUser(u); auth.setWorkspaces(wss); auth.setActiveWs(wsId);
  }, [auth]);

  const changeWorkspace = useCallback((id: string) => {
    setStoredWorkspaceId(id); auth.setActiveWs(id); sel.clearSelectedMedia(); window.location.reload();
  }, [auth, sel]);

  const logout = useCallback(() => {
    clearStoredSession(); auth.setUser(null); auth.setWorkspaces([]); auth.setActiveWs(""); sel.clearSelectedMedia(); window.location.reload();
  }, [auth, sel]);

  return (
    <SessionContext.Provider value={{ ...auth, ...sel, setAuthSession, changeWorkspace, logout, openAuth: onOpenAuth }}>
      {children}
    </SessionContext.Provider>
  );
}
