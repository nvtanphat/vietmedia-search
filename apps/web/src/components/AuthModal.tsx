"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { setStoredToken, setStoredWorkspaceId } from "@/lib/storage";
import type { UserProfile, Workspace } from "@/lib/types";

interface AuthModalProps {
  onClose: () => void;
  onAuthenticated: (user: UserProfile, workspaces: Workspace[], activeWs: string) => void;
}

export function AuthModal({ onClose, onAuthenticated }: AuthModalProps) {
  const [authMode, setAuthMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setAuthError(null);
    try {
      const name = displayName || email.split("@")[0];
      const data = authMode === "register" ? await api.register({ email, password, display_name: name }) : await api.login({ email, password });
      setStoredToken(data.access_token);
      const firstWs = data.workspaces[0]?.id ?? "";
      if (firstWs) setStoredWorkspaceId(firstWs);
      onAuthenticated(data.user, data.workspaces, firstWs);
      window.location.reload();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Đăng nhập thất bại.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 bg-black/70 flex items-center justify-center p-4 z-50">
      <AuthFormCard
        authMode={authMode} email={email} password={password} displayName={displayName}
        authError={authError} submitting={submitting}
        onToggleMode={() => { setAuthMode(authMode === "login" ? "register" : "login"); setAuthError(null); }}
        onEmailChange={setEmail} onPasswordChange={setPassword} onDisplayNameChange={setDisplayName}
        onClose={onClose} onSubmit={handleSubmit}
      />
    </div>
  );
}

interface AuthFormCardProps {
  authMode: "login" | "register";
  email: string;
  password: string;
  displayName: string;
  authError: string | null;
  submitting: boolean;
  onToggleMode: () => void;
  onEmailChange: (v: string) => void;
  onPasswordChange: (v: string) => void;
  onDisplayNameChange: (v: string) => void;
  onClose: () => void;
  onSubmit: (e: React.FormEvent) => void;
}

function AuthFormCard(p: AuthFormCardProps) {
  const submitLabel = p.submitting ? "Đang xử lý…" : p.authMode === "login" ? "Đăng nhập" : "Đăng ký";
  return (
    <form onSubmit={p.onSubmit} className="w-full max-w-md rounded-xl bg-ink-900 border border-ink-700 p-5 space-y-4">
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold">{p.authMode === "login" ? "Đăng nhập VietMedia Studio" : "Tạo tài khoản mới"}</h2>
        <button type="button" onClick={p.onToggleMode} className="text-xs text-signal-400 hover:underline">
          {p.authMode === "login" ? "Chưa có tài khoản?" : "Đã có tài khoản?"}
        </button>
      </div>
      {p.authMode === "register" && <AuthField label="Tên hiển thị" value={p.displayName} onChange={p.onDisplayNameChange} />}
      <AuthField label="Email" type="email" value={p.email} onChange={p.onEmailChange} />
      <AuthField label="Mật khẩu" type="password" minLength={p.authMode === "register" ? 8 : 1} value={p.password} onChange={p.onPasswordChange} />
      {p.authError && <p className="text-xs text-rose-300">{p.authError}</p>}
      <div className="flex justify-end gap-2 pt-2">
        <button type="button" onClick={p.onClose} className="px-3 py-1.5 text-sm rounded-lg border border-ink-700 text-ink-300 hover:bg-ink-800">Hủy</button>
        <button type="submit" disabled={p.submitting} className="px-4 py-1.5 text-sm rounded-lg bg-signal-500 text-ink-950 font-semibold hover:bg-signal-400 disabled:opacity-50">{submitLabel}</button>
      </div>
    </form>
  );
}

function AuthField({ label, type = "text", minLength, value, onChange }: { label: string; type?: string; minLength?: number; value: string; onChange: (v: string) => void }) {
  return (
    <label className="block text-xs text-ink-300 space-y-1">
      <span>{label}</span>
      <input
        required
        type={type}
        minLength={minLength}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
      />
    </label>
  );
}
