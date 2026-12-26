"use client";

import { useRef } from "react";
import { ImagePlus, X } from "lucide-react";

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

interface ImageQueryControlsProps {
  value: ImageQueryState | null;
  onChange: (next: ImageQueryState | null) => void;
  onError: (msg: string) => void;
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

function SelectedImageChip({ value, onChange }: { value: ImageQueryState; onChange: (next: ImageQueryState | null) => void }) {
  return (
    <>
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-brand-100 text-brand-700 text-xs font-medium max-w-[200px]">
        <span className="truncate">{value.name}</span>
        <button type="button" onClick={() => onChange(null)} aria-label="Xóa ảnh tìm kiếm" className="hover:text-ink-950">
          <X className="w-3.5 h-3.5" />
        </button>
      </span>
      <select
        value={value.regionId}
        onChange={(e) => onChange({ ...value, regionId: e.target.value })}
        aria-label="Chọn vùng ảnh"
        className="rounded-lg bg-white border border-canvas-300 px-2.5 py-1.5 text-xs font-medium text-ink-700 focus:outline-none focus:border-brand-600"
      >
        {REGION_PRESETS.map((r) => (
          <option key={r.id} value={r.id}>{r.label}</option>
        ))}
      </select>
    </>
  );
}

export function ImageQueryControls({ value, onChange, onError }: ImageQueryControlsProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <div className="flex flex-wrap items-center gap-2">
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
        className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-canvas-300 bg-white text-xs font-medium text-ink-700 hover:bg-canvas-100 transition"
      >
        <ImagePlus className="w-3.5 h-3.5" />
        Tìm bằng ảnh
      </button>
      {value && <SelectedImageChip value={value} onChange={onChange} />}
    </div>
  );
}
