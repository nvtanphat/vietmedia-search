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

const INPUT_CLS = "w-full rounded bg-surface-container-lowest border border-outline-variant px-3.5 py-2.5 font-body text-[14px] text-on-surface focus:border-primary";

function ModeTabs({ mode, onChange }: { mode: "login" | "register"; onChange: (m: "login" | "register") => void }) {
  const cls = (active: boolean) =>
    active ? "border-b-2 border-primary text-on-background font-medium" : "border-b-2 border-transparent text-on-surface-variant hover:text-on-background";
  return (
    <div className="grid grid-cols-2 border-b border-outline-variant font-label text-[13px]">
      <button type="button" onClick={() => onChange("login")} className={`pb-2.5 transition-colors duration-state-change ${cls(mode === "login")}`}>Đăng nhập</button>
      <button type="button" onClick={() => onChange("register")} className={`pb-2.5 transition-colors duration-state-change ${cls(mode === "register")}`}>Đăng ký</button>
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
          <input value={p.workspaceName} onChange={(e) => p.onWorkspaceName(e.target.value)} placeholder="Tên kho lưu trữ (tùy chọn)" className={INPUT_CLS} />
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
  const [workspaceName, setWorkspaceName] = useState("Kho demo");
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
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-sidebar/60 p-4">
      <div className="w-full max-w-md rounded-lg border border-outline-variant bg-background p-6 space-y-5">
        <div className="flex items-center justify-between">
          <h2 className="font-headline text-[24px] font-bold text-on-background">
            {f.mode === "login" ? "Đăng nhập vietmedia." : "Tạo tài khoản mới"}
          </h2>
          <button type="button" onClick={onClose} aria-label="Đóng" className="p-1.5 rounded text-on-surface-variant hover:bg-surface-container-low">
            <X className="w-4 h-4" />
          </button>
        </div>
        <ModeTabs mode={f.mode} onChange={f.setMode} />
        <form onSubmit={f.submit} className="space-y-3">
          <AuthFields mode={f.mode} email={f.email} password={f.password} displayName={f.displayName} workspaceName={f.workspaceName} onEmail={f.setEmail} onPassword={f.setPassword} onDisplayName={f.setDisplayName} onWorkspaceName={f.setWorkspaceName} />
          {f.error && <div className="rounded border border-error/40 bg-surface-container px-3 py-2 font-body text-[12px] text-error">{f.error}</div>}
          <button type="submit" disabled={f.loading} className="w-full py-2.5 rounded bg-primary text-on-primary font-label text-[13px] font-medium hover:opacity-90 disabled:opacity-50 transition-opacity duration-state-change">
            {f.loading ? "Đang xử lý…" : f.mode === "login" ? "Đăng nhập" : "Tạo tài khoản"}
          </button>
        </form>
      </div>
    </div>
  );
}
