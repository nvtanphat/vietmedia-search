"use client";

import { useRef } from "react";
import { Image as ImageIcon, X } from "lucide-react";

const REGION_PRESETS: Array<{ id: string; label: string; bbox: number[] | null }> = [
  { id: "full", label: "Toàn ảnh", bbox: null },
  { id: "tl", label: "Góc trái trên", bbox: [0, 0, 0.5, 0.5] },
  { id: "tr", label: "Góc phải trên", bbox: [0.5, 0, 1, 0.5] },
  { id: "bl", label: "Góc trái dưới", bbox: [0, 0.5, 0.5, 1] },
  { id: "br", label: "Góc phải dưới", bbox: [0.5, 0.5, 1, 1] },
  { id: "center", label: "Trung tâm", bbox: [0.2, 0.2, 0.8, 0.8] },
];

export interface ImageQueryState {
  b64: string;
  name: string;
  regionId: string;
}

export function getRegionBbox(regionId: string): number[] | undefined {
  const found = REGION_PRESETS.find((r) => r.id === regionId);
  return found?.bbox ?? undefined;
}

function readImageFileAsBase64(file: File | undefined, onLoaded: (next: ImageQueryState) => void, onError: (msg: string) => void) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    onError("Chỉ hỗ trợ tệp hình ảnh cho tìm kiếm bằng ảnh.");
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    const raw = typeof reader.result === "string" ? reader.result : "";
    const b64 = raw.includes(",") ? raw.split(",", 2)[1] : raw;
    if (!b64) onError("Không đọc được nội dung ảnh tham chiếu.");
    else onLoaded({ b64, name: file.name, regionId: "full" });
  };
  reader.onerror = () => onError("Không đọc được tệp ảnh tham chiếu.");
  reader.readAsDataURL(file);
}

export function ImageQueryButton({ onChange, onError }: { onChange: (next: ImageQueryState | null) => void; onError: (msg: string) => void }) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <>
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        className="hidden"
        onChange={(e) => { readImageFileAsBase64(e.target.files?.[0], onChange, onError); e.target.value = ""; }}
      />
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="inline-flex items-center gap-1.5 bg-surface-container-lowest border border-outline-variant rounded px-3 py-1.5 font-label text-[12px] font-medium text-on-surface hover:bg-surface-container-low transition-colors duration-state-change shrink-0"
      >
        <ImageIcon className="w-3.5 h-3.5 text-on-surface-variant" strokeWidth={1.75} />
        Tìm bằng ảnh
      </button>
    </>
  );
}

export function ImageQueryAttachment({ value, onChange }: { value: ImageQueryState | null; onChange: (next: ImageQueryState | null) => void }) {
  if (!value) return null;
  return (
    <div className="flex flex-wrap items-center gap-2">
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-sm bg-selection-accent text-on-selection-accent font-mono text-[12px] max-w-[240px]">
        <span className="truncate">{value.name}</span>
        <button type="button" onClick={() => onChange(null)} aria-label="Xóa ảnh tìm kiếm" className="hover:opacity-70">
          <X className="w-3.5 h-3.5" />
        </button>
      </span>
      <select
        value={value.regionId}
        onChange={(e) => onChange({ ...value, regionId: e.target.value })}
        aria-label="Chọn vùng ảnh"
        className="rounded bg-surface-container border border-outline-variant px-2.5 py-1 font-label text-[12px] font-medium text-on-surface focus:border-primary"
      >
        {REGION_PRESETS.map((r) => (
          <option key={r.id} value={r.id}>{r.label}</option>
        ))}
      </select>
    </div>
  );
}
