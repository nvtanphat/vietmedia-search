"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { FolderOpen, KeyRound, MessageSquareText, Search, UploadCloud } from "lucide-react";
import { api, getStoredToken, getStoredWorkspaceId, setStoredToken, setStoredWorkspaceId } from "@/lib/api";

const NAV = [
  { href: "/", label: "Tìm kiếm", icon: Search },
  { href: "/library", label: "Kho media", icon: FolderOpen },
  { href: "/upload", label: "Tải lên", icon: UploadCloud },
  { href: "/qa", label: "Hỏi đáp ảnh", icon: MessageSquareText },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [health, setHealth] = useState<"checking" | "ready" | "offline">("checking");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [token, setToken] = useState("");
  const [wsId, setWsId] = useState("");

  useEffect(() => {
    setToken(getStoredToken());
    setWsId(getStoredWorkspaceId());
    api
      .healthReady()
      .then((res) => setHealth(res.status === "ready" ? "ready" : "offline"))
      .catch(() => setHealth("offline"));
  }, []);

  const saveSettings = () => {
    setStoredToken(token);
    setStoredWorkspaceId(wsId);
    setSettingsOpen(false);
    window.location.reload();
  };

  return (
    <div className="min-h-screen bg-ink-950 text-ink-100 flex">
      <aside className="w-60 shrink-0 border-r border-ink-800 bg-ink-900 flex flex-col">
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
              {health === "ready" ? "API sẵn sàng" : health === "checking" ? "Đang kiểm tra…" : "Chưa kết nối API"}
            </span>
          </div>
          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2 rounded-lg border border-ink-700 text-ink-300 hover:text-white hover:bg-ink-800 transition"
          >
            <KeyRound className="w-3.5 h-3.5" />
            Phiên làm việc
          </button>
        </div>
      </aside>

      <main className="flex-1 min-w-0 p-6 md:p-8">{children}</main>

      {settingsOpen && (
        <div className="fixed inset-0 bg-black/70 flex items-center justify-center p-4 z-50">
          <div className="w-full max-w-md rounded-xl bg-ink-900 border border-ink-700 p-5 space-y-4">
            <h2 className="text-base font-semibold">Cấu hình Workspace & JWT</h2>
            <label className="block text-xs text-ink-300 space-y-1">
              <span>Workspace ID</span>
              <input
                value={wsId}
                onChange={(e) => setWsId(e.target.value)}
                placeholder="UUID workspace"
                className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
              />
            </label>
            <label className="block text-xs text-ink-300 space-y-1">
              <span>Bearer JWT Token</span>
              <input
                type="password"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="eyJ..."
                className="w-full rounded-lg bg-ink-950 border border-ink-700 px-3 py-2 text-sm text-white focus:outline-none focus:border-signal-500"
              />
            </label>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setSettingsOpen(false)}
                className="px-3 py-1.5 text-sm rounded-lg border border-ink-700 text-ink-300 hover:bg-ink-800"
              >
                Hủy
              </button>
              <button
                type="button"
                onClick={saveSettings}
                className="px-4 py-1.5 text-sm rounded-lg bg-signal-500 text-ink-950 font-medium hover:bg-signal-400"
              >
                Lưu
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
