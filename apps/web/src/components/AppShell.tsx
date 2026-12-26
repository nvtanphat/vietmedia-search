"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import {
  CircleUserRound,
  Folder,
  Layers,
  LogOut,
  MessageSquareMore,
  Search,
  Upload,
} from "lucide-react";
import { AuthModal } from "@/components/AuthModal";
import { SessionProvider, useSession } from "@/lib/session-context";

const NAV = [
  { href: "/", label: "Tìm kiếm media", icon: Search },
  { href: "/library", label: "Thư mục lưu trữ", icon: Folder },
  { href: "/upload", label: "Tải lên media", icon: Upload },
  { href: "/qa", label: "Lịch sử hỏi đáp", icon: MessageSquareMore },
];

function BrandGlyph() {
  return (
    <Link
      href="/"
      aria-label="VietMedia Search"
      className="w-10 h-10 flex items-center justify-center text-on-sidebar rounded focus-visible:outline focus-visible:outline-2 focus-visible:outline-selection-accent"
    >
      <svg width="24" height="22" viewBox="0 0 24 22" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
        <path d="M1.5 2H7.4L12.1 13.6L16.8 2H22.5L14.2 20H9.8L1.5 2Z" fill="currentColor" />
      </svg>
    </Link>
  );
}

function RailNav({ pathname }: { pathname: string }) {
  return (
    <nav aria-label="Chức năng" className="flex lg:flex-col items-center gap-2 lg:gap-4">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = pathname === href;
        const cls = active
          ? "bg-selection-accent text-on-selection-accent"
          : "text-sidebar-muted hover:text-on-sidebar";
        return (
          <Link
            key={href}
            href={href}
            title={label}
            aria-label={label}
            aria-current={active ? "page" : undefined}
            className={`w-10 h-10 rounded flex items-center justify-center transition-colors duration-state-change focus-visible:outline focus-visible:outline-2 focus-visible:outline-selection-accent ${cls}`}
          >
            <Icon className="w-[1.125rem] h-[1.125rem]" strokeWidth={active ? 2.2 : 1.75} />
          </Link>
        );
      })}
    </nav>
  );
}

function WorkspacePopover({ onClose }: { onClose: () => void }) {
  const { workspaces, activeWs, changeWorkspace, openAuth, user } = useSession();
  return (
    <div className="fixed lg:absolute left-4 lg:left-14 bottom-16 lg:bottom-0 w-56 rounded border border-outline-variant bg-surface-container-lowest p-2 z-50 text-on-surface">
      <div className="px-2 py-1.5 text-[11px] font-medium text-on-surface-variant border-b border-outline-variant">
        Kho lưu trữ
      </div>
      {!user ? (
        <button
          type="button"
          onClick={() => { onClose(); openAuth(); }}
          className="w-full text-left px-2 py-2 mt-1 rounded text-[13px] text-on-surface hover:bg-surface-container-low"
        >
          Đăng nhập để chọn kho
        </button>
      ) : (
        <div className="py-1 space-y-0.5">
          {workspaces.map((ws) => (
            <button
              key={ws.id}
              type="button"
              onClick={() => { onClose(); if (ws.id !== activeWs) changeWorkspace(ws.id); }}
              className={`w-full text-left px-2 py-1.5 rounded text-[13px] flex items-center justify-between ${ws.id === activeWs ? "bg-selection-accent text-on-selection-accent font-medium" : "text-on-surface hover:bg-surface-container-low"}`}
            >
              <span className="truncate">{ws.name}</span>
              <span className="text-[11px] opacity-70 ml-2">{ws.role}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function HealthRow({ health }: { health: "checking" | "ready" | "offline" }) {
  const dotCls = health === "ready" ? "bg-emerald-600" : health === "checking" ? "bg-amber-500" : "bg-error";
  const label = health === "ready" ? "API sẵn sàng" : health === "checking" ? "Đang kết nối…" : "API ngoại tuyến";
  return (
    <div className="flex items-center gap-2 text-[12px] text-on-surface-variant">
      <span className={`w-2 h-2 rounded-full ${dotCls}`} />
      <span>{label}</span>
    </div>
  );
}

function AccountPopover({ onClose }: { onClose: () => void }) {
  const { user, health, logout, openAuth } = useSession();
  return (
    <div className="fixed lg:absolute right-4 lg:right-auto lg:left-14 bottom-16 lg:bottom-0 w-56 rounded border border-outline-variant bg-surface-container-lowest p-2.5 z-50 text-on-surface space-y-2">
      {user && (
        <div className="border-b border-outline-variant pb-2">
          <div className="text-[13px] font-medium text-on-surface truncate">{user.display_name}</div>
          <div className="text-[12px] text-on-surface-variant truncate">{user.email}</div>
        </div>
      )}
      <HealthRow health={health} />
      {user ? (
        <button type="button" onClick={() => { onClose(); logout(); }} className="w-full flex items-center gap-2 px-2 py-1.5 rounded text-[13px] text-error hover:bg-surface-container-low transition-colors duration-state-change">
          <LogOut className="w-3.5 h-3.5" />Đăng xuất
        </button>
      ) : (
        <button type="button" onClick={() => { onClose(); openAuth(); }} className="w-full py-2 rounded bg-primary text-on-primary text-[13px] font-medium hover:opacity-90 transition-opacity duration-state-change">
          Đăng nhập / Đăng ký
        </button>
      )}
    </div>
  );
}

function RailUtilities() {
  const [openMenu, setOpenMenu] = useState<"ws" | "acct" | null>(null);
  return (
    <div className="flex lg:flex-col items-center gap-2 lg:gap-4 relative">
      <div className="relative">
        <button
          type="button"
          title="Kho lưu trữ"
          aria-label="Kho lưu trữ"
          onClick={() => setOpenMenu((m) => (m === "ws" ? null : "ws"))}
          className="w-10 h-10 rounded flex items-center justify-center text-sidebar-muted hover:text-on-sidebar transition-colors duration-state-change"
        >
          <Layers className="w-[1.125rem] h-[1.125rem]" strokeWidth={1.75} />
        </button>
        {openMenu === "ws" && <WorkspacePopover onClose={() => setOpenMenu(null)} />}
      </div>
      <div className="relative">
        <button
          type="button"
          title="Tài khoản"
          aria-label="Tài khoản"
          onClick={() => setOpenMenu((m) => (m === "acct" ? null : "acct"))}
          className="w-10 h-10 rounded flex items-center justify-center text-sidebar-muted hover:text-on-sidebar transition-colors duration-state-change"
        >
          <CircleUserRound className="w-[1.125rem] h-[1.125rem]" strokeWidth={1.75} />
        </button>
        {openMenu === "acct" && <AccountPopover onClose={() => setOpenMenu(null)} />}
      </div>
    </div>
  );
}

function ShellInner({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  return (
    <div className="min-h-screen grid grid-cols-1 lg:grid-cols-[4rem_1fr] bg-background text-on-background">
      <aside
        aria-label="Điều hướng chính"
        className="bg-sidebar text-on-sidebar lg:sticky lg:top-0 lg:h-screen flex lg:flex-col items-center justify-between px-4 py-2 lg:px-0 lg:py-6 z-30"
      >
        <div className="flex lg:flex-col items-center gap-3 lg:gap-6">
          <BrandGlyph />
          <RailNav pathname={pathname} />
        </div>
        <RailUtilities />
      </aside>
      <main className="min-w-0 flex flex-col">{children}</main>
    </div>
  );
}

function AuthModalWrapper({ onClose }: { onClose: () => void }) {
  const { setAuthSession } = useSession();
  return (
    <AuthModal
      onClose={onClose}
      onAuthenticated={(u, wss, wsId) => {
        setAuthSession(u, wss, wsId);
        onClose();
      }}
    />
  );
}

export function AppShell({ children }: { children: React.ReactNode }) {
  const [authOpen, setAuthOpen] = useState(false);
  return (
    <SessionProvider onOpenAuth={() => setAuthOpen(true)}>
      <ShellInner>{children}</ShellInner>
      {authOpen && <AuthModalWrapper onClose={() => setAuthOpen(false)} />}
    </SessionProvider>
  );
}
