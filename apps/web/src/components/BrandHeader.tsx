import Link from "next/link";

export function BrandHeader({ className = "" }: { className?: string }) {
  return (
    <header className={`flex items-baseline gap-4 ${className}`}>
      <Link href="/" className="font-title text-[1.125rem] font-bold tracking-[-0.012em] text-on-background hover:opacity-80 transition-opacity duration-state-change">
        vietmedia.
      </Link>
      <span className="h-4 w-px bg-outline-variant self-center" aria-hidden="true" />
      <span className="font-headline italic text-[1rem] font-semibold text-on-surface-variant">
        Evidence Studio
      </span>
    </header>
  );
}
