const TOKEN_KEY = "vms_bearer_token";
const WORKSPACE_KEY = "vms_workspace_id";

function readKey(key: string): string {
  if (typeof window === "undefined") return "";
  return window.localStorage.getItem(key) || "";
}

function writeKey(key: string, value: string): void {
  if (typeof window === "undefined") return;
  const clean = value.trim();
  if (clean) window.localStorage.setItem(key, clean);
  else window.localStorage.removeItem(key);
}

export const getStoredToken = (): string => readKey(TOKEN_KEY);
export const setStoredToken = (token: string): void => writeKey(TOKEN_KEY, token);
export const getStoredWorkspaceId = (): string => readKey(WORKSPACE_KEY);
export const setStoredWorkspaceId = (id: string): void => writeKey(WORKSPACE_KEY, id);

export function clearStoredSession(): void {
  writeKey(TOKEN_KEY, "");
  writeKey(WORKSPACE_KEY, "");
}
