import { StreamingSha256 } from "./sha256-stream";

const STREAM_THRESHOLD_BYTES = 8 * 1024 * 1024;
const STREAM_CHUNK_BYTES = 4 * 1024 * 1024;

export async function sha256Hex(file: File): Promise<string> {
  if (file.size <= STREAM_THRESHOLD_BYTES) {
    const buf = await file.arrayBuffer();
    const digest = await crypto.subtle.digest("SHA-256", buf);
    return Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
  }
  const hasher = new StreamingSha256();
  for (let off = 0; off < file.size; off += STREAM_CHUNK_BYTES) {
    const chunk = await file.slice(off, off + STREAM_CHUNK_BYTES).arrayBuffer();
    hasher.update(new Uint8Array(chunk));
  }
  return hasher.digestHex();
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const units = ["KB", "MB", "GB"];
  let val = bytes / 1024;
  let i = 0;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i += 1;
  }
  return `${val.toFixed(1)} ${units[i]}`;
}

export function formatMs(ms: number | null): string {
  if (ms === null || ms < 0) return "00:00";
  const totalSec = Math.floor(ms / 1000);
  const m = Math.floor(totalSec / 60);
  const s = totalSec % 60;
  const fraction = String(ms % 1000).padStart(3, "0").replace(/0+$/, "");
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}${fraction ? "." + fraction : ""}`;
}
