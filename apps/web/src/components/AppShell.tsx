"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";
import { ChevronDown, Compass, FolderOpen, LogOut, Menu, MessageSquareText, UploadCloud, UserRound, X } from "lucide-react";
import { AuthModal } from "@/components/AuthModal";
import { SessionProvider, useSession } from "@/lib/session-context";

const NAV = [
  { href: "/", label: "Khám phá", icon: Compass },
  { href: "/library", label: "Thư viện", icon: FolderOpen },
  { href: "/upload", label: "Tải lên", icon: UploadCloud },
  { href: "/qa", label: "Hỏi đáp AI", icon: MessageSquareText },
];

function BrandMark() {
  return (
    <Link href="/" className="flex items-center gap-2.5">
      <span className="w-8 h-8 rounded-xl bg-brand-600 flex items-center justify-center shadow-sm">
        <svg viewBox="0 0 24 24" className="w-4 h-4 text-white fill-current" aria-hidden="true">
          <path d="M7 5.5v13l11-6.5-11-6.5z" />
        </svg>
      </span>
      <span className="text-[19px] font-bold tracking-tight text-ink-950">VietMedia</span>
    </Link>
  );
}

function SidebarNav({ pathname, onNavigate }: { pathname: string; onNavigate?: () => void }) {
  return (
    <nav className="px-3 space-y-1 flex-1">
      {NAV.map(({ href, label, icon: Icon }) => {
        const active = pathname === href;
        const cls = active
          ? "bg-brand-100 text-brand-700 font-semibold"
          : "text-ink-700 hover:bg-canvas-200/70 hover:text-ink-950";
        return (
          <Link key={href} href={href} onClick={onNavigate} className={`flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm transition ${cls}`}>
            <Icon className={`w-4 h-4 ${active ? "text-brand-600" : "text-ink-500"}`} />
            {label}
          </Link>
        );
      })}
    </nav>
  );
}

function WorkspaceSection() {
  const { workspaces, activeWs, changeWorkspace } = useSession();
  if (workspaces.length <= 1) {
    return <div className="px-5 pt-4 pb-2 text-xs font-semibold text-ink-500 tracking-wide">Thư viện của tôi</div>;
  }
  return (
    <div className="px-4 pt-3 pb-2">
      <label className="block text-[11px] font-semibold text-ink-500 mb-1">Workspace</label>
      <select value={activeWs} onChange={(e) => changeWorkspace(e.target.value)} className="w-full rounded-lg bg-white border border-canvas-300 px-2.5 py-1.5 text-xs text-ink-900 focus:outline-none focus:border-brand-600">
        {workspaces.map((ws) => <option key={ws.id} value={ws.id}>{ws.name} ({ws.role})</option>)}
      </select>
    </div>
  );
}

function UserMenu({ email, health, onLogout }: { email: string; health: "checking" | "ready" | "offline"; onLogout: () => void }) {
  const dotCls = health === "ready" ? "bg-emerald-500" : health === "checking" ? "bg-amber-400" : "bg-rose-500";
  return (
    <div className="mb-2 rounded-xl border border-canvas-300 bg-white p-2 shadow-sm space-y-1">
      <div className="px-2 py-1 text-[11px] text-ink-500 truncate">{email}</div>
      <div className="px-2 py-1 flex items-center gap-1.5 text-[11px] text-ink-500">
        <span className={`h-1.5 w-1.5 rounded-full ${dotCls}`} />
        <span>{health === "ready" ? "API sẵn sàng" : "API ngoại tuyến"}</span>
      </div>
      <button type="button" onClick={onLogout} className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-rose-600 hover:bg-rose-50 transition">
        <LogOut className="w-3.5 h-3.5" />
        Đăng xuất
      </button>
    </div>
  );
}

function GuestFooter({ health, onOpenAuth }: { health: "checking" | "ready" | "offline"; onOpenAuth: () => void }) {
  const dotCls = health === "ready" ? "bg-emerald-500" : health === "checking" ? "bg-amber-400" : "bg-rose-500";
  return (
    <div className="p-3 border-t border-canvas-300 space-y-2">
      <button type="button" onClick={onOpenAuth} className="w-full flex items-center justify-center gap-2 text-xs px-3 py-2.5 rounded-xl bg-brand-600 text-white font-semibold hover:bg-brand-700 transition">
        <UserRound className="w-3.5 h-3.5" />
        Đăng nhập / Đăng ký
      </button>
      <div className="flex items-center justify-center gap-1.5 text-[11px] text-ink-500">
        <span className={`h-1.5 w-1.5 rounded-full ${dotCls}`} />
        <span>{health === "ready" ? "API sẵn sàng" : health === "checking" ? "Đang kết nối…" : "API ngoại tuyến"}</span>
      </div>
    </div>
  );
}

function UserFooter() {
  const { health, user, logout, openAuth } = useSession();
  const [menuOpen, setMenuOpen] = useState(false);
  if (!user) return <GuestFooter health={health} onOpenAuth={openAuth} />;
  const initial = user.display_name.trim().charAt(0).toUpperCase() || "U";

  return (
    <div className="p-3 border-t border-canvas-300 relative">
      {menuOpen && <UserMenu email={user.email} health={health} onLogout={logout} />}
      <button type="button" onClick={() => setMenuOpen((v) => !v)} className="w-full flex items-center gap-2.5 px-2 py-1.5 rounded-xl hover:bg-canvas-200/70 transition">
        <span className="w-8 h-8 rounded-full bg-brand-100 text-brand-700 font-semibold text-xs flex items-center justify-center shrink-0">{initial}</span>
        <span className="text-sm font-medium text-ink-900 truncate flex-1 text-left">{user.display_name}</span>
        <ChevronDown className="w-4 h-4 text-ink-500 shrink-0" />
      </button>
    </div>
  );
}

function SidebarContent({ pathname, onNavigate }: { pathname: string; onNavigate?: () => void }) {
  return (
    <div className="flex flex-col h-full bg-canvas-100 border-r border-canvas-300">
      <div className="px-5 pt-5 pb-3"><BrandMark /></div>
      <WorkspaceSection />
      <SidebarNav pathname={pathname} onNavigate={onNavigate} />
      <UserFooter />
    </div>
  );
}

function ShellInner({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [mobileNav, setMobileNav] = useState(false);

  return (
    <div className="min-h-screen bg-canvas-50 text-ink-950 flex flex-col lg:flex-row">
      <header className="lg:hidden flex items-center justify-between px-4 py-3 bg-canvas-100 border-b border-canvas-300">
        <BrandMark />
        <button type="button" onClick={() => setMobileNav((v) => !v)} aria-label="Mở menu" className="p-2 rounded-lg border border-canvas-300 bg-white text-ink-700">
          {mobileNav ? <X className="w-4 h-4" /> : <Menu className="w-4 h-4" />}
        </button>
      </header>
      {mobileNav && (
        <div className="lg:hidden fixed inset-0 z-40 flex">
          <div className="w-64 h-full shadow-xl"><SidebarContent pathname={pathname} onNavigate={() => setMobileNav(false)} /></div>
          <button type="button" aria-label="Đóng menu" className="flex-1 bg-black/30" onClick={() => setMobileNav(false)} />
        </div>
      )}
      <aside className="hidden lg:block w-56 shrink-0 sticky top-0 h-screen">
        <SidebarContent pathname={pathname} />
      </aside>
      <main className="flex-1 min-w-0 flex flex-col">{children}</main>
    </div>
  );
}

function AuthGate({ children }: { children: React.ReactNode }) {
  const [authOpen, setAuthOpen] = useState(false);
  return (
    <SessionProvider onOpenAuth={() => setAuthOpen(true)}>
      <ShellInner>{children}</ShellInner>
      {authOpen && <AuthModalWrapper onClose={() => setAuthOpen(false)} />}
    </SessionProvider>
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
  return <AuthGate>{children}</AuthGate>;
}
