"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { FolderOpen, LogOut, MessageSquareText, Search, UploadCloud, UserRound } from "lucide-react";
import { api } from "@/lib/api";
import {
  clearStoredSession,
  getStoredToken,
  getStoredWorkspaceId,
  setStoredToken,
  setStoredWorkspaceId,
} from "@/lib/storage";
import type { UserProfile, Workspace } from "@/lib/types";

const NAV = [
  { href: "/", label: "Tìm kiếm", icon: Search },
  { href: "/library", label: "Kho media", icon: FolderOpen },
  { href: "/upload", label: "Tải lên", icon: UploadCloud },
  { href: "/qa", label: "Hỏi đáp ảnh", icon: MessageSquareText },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<"checking" | "ready" | "offline">("checking");
  const [authOpen, setAuthOpen] = useState(false);
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [user, setUser] = useState<UserProfile | null>(null);
  const [workspaces, setWorkspaces] = useState<Workspace[]>([]);
  const [activeWs, setActiveWs] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const loadSession = useCallback(async () => {
    const token = getStoredToken();
    const savedWs = getStoredWorkspaceId();
    setActiveWs(savedWs);
    if (!token) {
      setUser(null);
      setWorkspaces([]);
      return;
    }
    try {
      const me = await api.me();
      setUser(me.user);
      setWorkspaces(me.workspaces);
      if (!savedWs && me.workspaces.length > 0) {
        setStoredWorkspaceId(me.workspaces[0].id);
        setActiveWs(me.workspaces[0].id);
      }
    } catch {
      clearStoredSession();
      setUser(null);
      setWorkspaces([]);
      setActiveWs("");
    }
  }, []);

  useEffect(() => {
    void loadSession();
    api
      .healthReady()
      .then((res) => setHealth(res.status === "ready" ? "ready" : "offline"))
      .catch(() => setHealth("offline"));
  }, [loadSession]);

  const handleAuthSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setAuthError(null);
    try {
      const data =
        authMode === "register"
          ? await api.register({ email, password, display_name: displayName || email.split("@")[0] })
          : await api.login({ email, password });
      setStoredToken(data.access_token);
      if (data.workspaces.length > 0) {
        setStoredWorkspaceId(data.workspaces[0].id);
        setActiveWs(data.workspaces[0].id);
      }
      setUser(data.user);
      setWorkspaces(data.workspaces);
      setAuthOpen(false);
      setPassword("");
      window.location.reload();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Đăng nhập thất bại.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleLogout = () => {
    clearStoredSession();
    setUser(null);
    setWorkspaces([]);
    setActiveWs("");
    window.location.reload();
  };

  const handleWorkspaceChange = (wsId: string) => {
    setStoredWorkspaceId(wsId);
    setActiveWs(wsId);
    window.location.reload();
  };

  return (
    <div className="min-h-screen bg-ink-950 text-ink-100 flex">
      <aside className="w-64 shrink-0 border-r border-ink-800 bg-ink-900 flex flex-col">
        <div className="px-5 py-5 border-b border-ink-800">
          <div className="text-sm font-semibold tracking-wide text-signal-400">VIETMEDIA STUDIO</div>
          <div className="text-xs text-ink-500 mt-1">Retrieval & Grounded QA</div>
        </div>
        <nav className="p-3 space-y-1 flex-1">
          {NAV.map(({ href, label, icon: Icon }) => {
            const active = pathname === href;
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm transition ${
                  active
                    ? "bg-ink-800 text-white border border-ink-700"
                    : "text-ink-300 hover:bg-ink-800/60 hover:text-white"
                }`}
              >
                <Icon className="w-4 h-4" />
                {label}
              </Link>
            );
          })}
        </nav>
        <div className="p-4 border-t border-ink-800 space-y-3">
          <div className="flex items-center gap-2 text-xs">
            <span
              className={`h-2 w-2 rounded-full ${
                health === "ready"
                  ? "bg-emerald-400"
                  : health === "checking"
                    ? "bg-amber-400"
                    : "bg-rose-500"
              }`}
            />
            <span className="text-ink-300">
              {health === "ready" ? "API sẵn sàng" : health === "checking" ? "Đang kiểm tra…" : "Chưa sẵn sàng"}
            </span>
          </div>

          {user ? (
            <div className="space-y-2">
              <div className="text-xs text-ink-300 truncate">{user.display_name} ({user.email})</div>
              {workspaces.length > 0 && (
                <select
                  value={activeWs}
                  onChange={(e) => handleWorkspaceChange(e.target.value)}
                  className="w-full rounded-lg bg-ink-950 border border-ink-700 px-2.5 py-1.5 text-xs text-ink-100"
                >
                  {workspaces.map((ws) => (
                    <option key={ws.id} value={ws.id}>
                      {ws.name} ({ws.role})
                    </option>
                  ))}
                </select>
              )}
              <button
                type="button"
                onClick={handleLogout}
                className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2 rounded-lg border border-ink-700 text-ink-300 hover:text-white hover:bg-ink-800 transition"
              >
                <LogOut className="w-3.5 h-3.5" />
                Đăng xuất
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => setAuthOpen(true)}
              className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2 rounded-lg bg-signal-500 text-ink-950 font-semibold hover:bg-signal-400 transition"
            >
              <UserRound className="w-3.5 h-3.5" />
              Đăng nhập / Đăng ký
            </button>
          )}
        </div>
      </aside>

      <main className="flex-1 min-w-0 p-6 md:p-8">{children}</main>

      {authOpen && (
        <div className="fixed inset-0 bg-black/70 flex items-center justify-center p-4 z-50">
          <form
            onSubmit={handleAuthSubmit}
            className="w-full max-w-md rounded-xl bg-ink-900 border border-ink-700 p-5 space-y-4"
          >
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold">
                {authMode === "login" ? "Đăng nhập VietMedia Studio" : "Tạo tài khoản mới"}
              </h2>
              <button
                type="button"
                onClick={() => {
                  setAuthMode(authMode === "login" ? "register" : "login");
                  setAuthError(null);
                }}
                className="text-xs text-signal-400 hover:underline"
              >
                {authMode === "login" ? "Chưa có tài khoản?" : "Đã có tài khoản?"}
              </button>
            </div>
            {authMode === "register" && (
              <label className="block text-xs text-ink-300 space-y-1">
                <span>Tên hiển thị</span>
                <input
                  required
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
                />
              </label>
            )}
            <label className="block text-xs text-ink-300 space-y-1">
              <span>Email</span>
              <input
                required
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
              />
            </label>
            <label className="block text-xs text-ink-300 space-y-1">
              <span>Mật khẩu</span>
              <input
                required
                type="password"
                minLength={authMode === "register" ? 8 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
              />
            </label>
            {authError && <p className="text-xs text-rose-300">{authError}</p>}
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setAuthOpen(false)}
                className="px-3 py-1.5 text-sm rounded-lg border border-ink-700 text-ink-300 hover:bg-ink-800"
              >
                Hủy
              </button>
              <button
                type="submit"
                disabled={submitting}
                className="px-4 py-1.5 text-sm rounded-lg bg-signal-500 text-ink-950 font-semibold hover:bg-signal-400 disabled:opacity-50"
              >
                {submitting ? "Đang xử lý…" : authMode === "login" ? "Đăng nhập" : "Đăng ký"}
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}
