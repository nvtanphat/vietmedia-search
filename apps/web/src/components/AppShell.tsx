"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { FolderOpen, LogOut, MessageSquareText, Search, UploadCloud, UserRound } from "lucide-react";
import { AuthModal } from "@/components/AuthModal";
import { api } from "@/lib/api";
import { clearStoredSession, getStoredToken, getStoredWorkspaceId, setStoredWorkspaceId } from "@/lib/storage";
import type { UserProfile, Workspace } from "@/lib/types";

const NAV = [
  { href: "/", label: "Tìm kiếm", icon: Search },
  { href: "/library", label: "Kho media", icon: FolderOpen },
  { href: "/upload", label: "Tải lên", icon: UploadCloud },
  { href: "/qa", label: "Hỏi đáp ảnh", icon: MessageSquareText },
];

function HealthIndicator({ health }: { health: "checking" | "ready" | "offline" }) {
  const dotCls = health === "ready" ? "bg-emerald-400" : health === "checking" ? "bg-amber-400" : "bg-rose-500";
  const label = health === "ready" ? "API sẵn sàng" : health === "checking" ? "Đang kiểm tra…" : "Chưa sẵn sàng";
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className={`h-2 w-2 rounded-full ${dotCls}`} />
      <span className="text-ink-300">{label}</span>
    </div>
  );
}

function SidebarNav({ pathname }: { pathname: string }) {
  return (
    <nav className="p-3 space-y-1 flex-1">
      {NAV.map(({ href, label, icon: Icon }) => {
        const cls = pathname === href
          ? "bg-ink-800 text-white border border-ink-700"
          : "text-ink-300 hover:bg-ink-800/60 hover:text-white";
        return (
          <Link key={href} href={href} className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition ${cls}`}>
            <Icon className="w-4 h-4" />
            {label}
          </Link>
        );
      })}
    </nav>
  );
}

function SessionPanel(p: {
  user: UserProfile | null;
  workspaces: Workspace[];
  activeWs: string;
  onWorkspaceChange: (id: string) => void;
  onLogout: () => void;
  onOpenAuth: () => void;
}) {
  if (!p.user) {
    return (
      <button type="button" onClick={p.onOpenAuth} className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2 rounded-lg bg-signal-500 text-ink-950 font-semibold hover:bg-signal-400 transition">
        <UserRound className="w-3.5 h-3.5" />
        Đăng nhập / Đăng ký
      </button>
    );
  }
  return (
    <div className="space-y-2">
      <div className="text-xs text-ink-300 truncate">{p.user.display_name} ({p.user.email})</div>
      {p.workspaces.length > 0 && (
        <select value={p.activeWs} onChange={(e) => p.onWorkspaceChange(e.target.value)} className="w-full rounded-lg bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-xs text-ink-100">
          {p.workspaces.map((ws) => <option key={ws.id} value={ws.id}>{ws.name} ({ws.role})</option>)}
        </select>
      )}
      <button type="button" onClick={p.onLogout} className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2 rounded-lg border border-ink-700 text-ink-300 hover:text-white hover:bg-ink-800 transition">
        <LogOut className="w-3.5 h-3.5" />
        Đăng xuất
      </button>
    </div>
  );
}

function useAppSession() {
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
      setUser(me.user); setWorkspaces(me.workspaces);
      if (!savedWs && me.workspaces[0]) { setStoredWorkspaceId(me.workspaces[0].id); setActiveWs(me.workspaces[0].id); }
    } catch { clearStoredSession(); setUser(null); setWorkspaces([]); setActiveWs(""); }
  }, []);

  useEffect(() => {
    void loadSession();
    api.healthReady().then((r) => setHealth(r.status === "ready" ? "ready" : "offline")).catch(() => setHealth("offline"));
  }, [loadSession]);

  return { health, user, workspaces, activeWs, setUser, setWorkspaces, setActiveWs };
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [authOpen, setAuthOpen] = useState(false);
  const s = useAppSession();

  return (
    <div className="min-h-screen bg-ink-950 text-ink-100 flex">
      <aside className="w-64 shrink-0 border-r border-ink-800 bg-ink-900 flex flex-col">
        <div className="px-5 py-5 border-b border-ink-800">
          <div className="text-sm font-semibold tracking-wide text-signal-400">VIETMEDIA STUDIO</div>
          <div className="text-xs text-ink-500 mt-1">Retrieval & Grounded QA</div>
        </div>
        <SidebarNav pathname={pathname} />
        <div className="p-4 border-t border-ink-800 space-y-3">
          <HealthIndicator health={s.health} />
          <SessionPanel
            user={s.user} workspaces={s.workspaces} activeWs={s.activeWs}
            onWorkspaceChange={(id) => { setStoredWorkspaceId(id); s.setActiveWs(id); window.location.reload(); }}
            onLogout={() => { clearStoredSession(); s.setUser(null); s.setWorkspaces([]); s.setActiveWs(""); window.location.reload(); }}
            onOpenAuth={() => setAuthOpen(true)}
          />
        </div>
      </aside>
      <main className="flex-1 min-w-0 p-6 md:p-8">{children}</main>
      {authOpen && (
        <AuthModal onClose={() => setAuthOpen(false)} onAuthenticated={(u, wss, wsId) => { s.setUser(u); s.setWorkspaces(wss); s.setActiveWs(wsId); setAuthOpen(false); }} />
      )}
    </div>
  );
}
