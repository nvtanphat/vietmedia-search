"use client";

import { useState } from "react";
import { X } from "lucide-react";
import { api } from "@/lib/api";
import { setStoredToken, setStoredWorkspaceId } from "@/lib/storage";
import type { UserProfile, Workspace } from "@/lib/types";

interface AuthModalProps {
  onClose: () => void;
  onAuthenticated: (user: UserProfile, workspaces: Workspace[], activeWs: string) => void;
}

const INPUT_CLS = "w-full rounded-xl bg-canvas-50 border border-canvas-300 px-3.5 py-2.5 text-sm text-ink-950 focus:outline-none focus:border-brand-600";

function ModeTabs({ mode, onChange }: { mode: "login" | "register"; onChange: (m: "login" | "register") => void }) {
  const btnCls = (active: boolean) =>
    active ? "bg-brand-600 text-white" : "bg-canvas-100 text-ink-700 hover:bg-canvas-200";
  return (
    <div className="grid grid-cols-2 gap-2 text-xs font-semibold">
      <button type="button" onClick={() => onChange("login")} className={`py-2 rounded-xl transition ${btnCls(mode === "login")}`}>Đăng nhập</button>
      <button type="button" onClick={() => onChange("register")} className={`py-2 rounded-xl transition ${btnCls(mode === "register")}`}>Đăng ký</button>
    </div>
  );
}

function AuthFields(p: {
  mode: "login" | "register";
  email: string;
  password: string;
  displayName: string;
  workspaceName: string;
  onEmail: (v: string) => void;
  onPassword: (v: string) => void;
  onDisplayName: (v: string) => void;
  onWorkspaceName: (v: string) => void;
}) {
  return (
    <>
      {p.mode === "register" && (
        <>
          <input required value={p.displayName} onChange={(e) => p.onDisplayName(e.target.value)} placeholder="Tên hiển thị (VD: Minh Anh)" className={INPUT_CLS} />
          <input value={p.workspaceName} onChange={(e) => p.onWorkspaceName(e.target.value)} placeholder="Tên workspace (tùy chọn)" className={INPUT_CLS} />
        </>
      )}
      <input type="email" required value={p.email} onChange={(e) => p.onEmail(e.target.value)} placeholder="Email" className={INPUT_CLS} />
      <input type="password" required minLength={8} value={p.password} onChange={(e) => p.onPassword(e.target.value)} placeholder="Mật khẩu (>= 8 ký tự)" className={INPUT_CLS} />
    </>
  );
}

function useAuthForm(onAuthenticated: AuthModalProps["onAuthenticated"]) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [workspaceName, setWorkspaceName] = useState("Thư viện của tôi");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true); setError(null);
    try {
      const resp = mode === "login"
        ? await api.login({ email, password })
        : await api.register({ email, password, display_name: displayName, workspace_name: workspaceName || undefined });
      const wsId = resp.workspaces[0]?.id ?? "";
      setStoredToken(resp.access_token);
      if (wsId) setStoredWorkspaceId(wsId);
      onAuthenticated(resp.user, resp.workspaces, wsId);
    } catch (err) { setError(err instanceof Error ? err.message : "Xác thực thất bại."); }
    finally { setLoading(false); }
  };

  return { mode, setMode, email, setEmail, password, setPassword, displayName, setDisplayName, workspaceName, setWorkspaceName, loading, error, submit };
}

export function AuthModal({ onClose, onAuthenticated }: AuthModalProps) {
  const f = useAuthForm(onAuthenticated);
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-[1px] p-4">
      <div className="w-full max-w-md rounded-2xl border border-canvas-300 bg-white p-6 space-y-4 shadow-xl">
        <div className="flex items-center justify-between">
          <h2 className="text-base font-bold text-ink-950">{f.mode === "login" ? "Đăng nhập VietMedia" : "Tạo tài khoản mới"}</h2>
          <button type="button" onClick={onClose} className="p-1.5 rounded-lg text-ink-500 hover:bg-canvas-100"><X className="w-4 h-4" /></button>
        </div>
        <ModeTabs mode={f.mode} onChange={f.setMode} />
        <form onSubmit={f.submit} className="space-y-3">
          <AuthFields mode={f.mode} email={f.email} password={f.password} displayName={f.displayName} workspaceName={f.workspaceName} onEmail={f.setEmail} onPassword={f.setPassword} onDisplayName={f.setDisplayName} onWorkspaceName={f.setWorkspaceName} />
          {f.error && <div className="rounded-xl bg-rose-50 border border-rose-200 px-3 py-2 text-xs text-rose-700">{f.error}</div>}
          <button type="submit" disabled={f.loading} className="w-full py-2.5 rounded-xl bg-brand-600 text-white font-semibold text-sm hover:bg-brand-700 disabled:opacity-50 transition">
            {f.loading ? "Đang xử lý…" : f.mode === "login" ? "Đăng nhập" : "Tạo tài khoản"}
          </button>
        </form>
      </div>
    </div>
  );
}
