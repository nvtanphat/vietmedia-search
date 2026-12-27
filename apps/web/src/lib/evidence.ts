import type { AssetDetail, EvidenceRef, MediaEvidence } from "./types";

export const MAX_EVIDENCE = 4;

export function toEvidenceRef(m: EvidenceRef): EvidenceRef {
  return {
    asset_id: m.asset_id, asset_version_id: m.asset_version_id ?? null, generation: m.generation ?? null,
    segment_id: m.segment_id ?? null, start_ms: m.start_ms ?? null, end_ms: m.end_ms ?? null, bbox: m.bbox ?? null,
  };
}

export function evidenceKey(item: EvidenceRef): string {
  return JSON.stringify(toEvidenceRef(item));
}

export function assetEvidence(a: AssetDetail): MediaEvidence {
  const segment = a.segments.find((s) => s.unit_key === "global") ?? a.segments[0];
  return {
    asset_id: a.id, asset_version_id: a.asset_version_id, generation: a.active_generation,
    filename: a.filename, kind: a.kind, duration_ms: a.duration_ms,
    thumbnail_url: segment?.thumbnail_url || (a.kind === "image" ? a.preview_url : null),
    segment_id: segment?.id, start_ms: segment?.start_ms, end_ms: segment?.end_ms, bbox: segment?.bbox,
  };
}

export function toggleEvidence(items: MediaEvidence[], item: MediaEvidence): MediaEvidence[] {
  const key = evidenceKey(item);
  const remaining = items.filter((m) => evidenceKey(m) !== key);
  return remaining.length < items.length ? remaining : [...items, item];
}

export function matchesSource(detail: AssetDetail, source: EvidenceRef) {
  if (source.asset_version_id && detail.asset_version_id !== source.asset_version_id) return false;
  if (source.generation && detail.active_generation !== source.generation) return false;
  return !source.segment_id || detail.segments.some((s) => s.id === source.segment_id);
}
