/** Tauri 2 桌面客户端运行时探测、动态后端地址路由与原生系统能力桥接（纯 Web 浏览器零副作用降级） */

export interface DesktopInfo {
  is_desktop: boolean;
  backend_url: string;
  managed_backend: boolean;
  backend_running: boolean;
  shortcut: string;
  autostart_enabled: boolean;
  workspace_dir: string;
}

interface TauriInternals {
  invoke: <T = unknown>(cmd: string, args?: Record<string, unknown>) => Promise<T>;
}

function getTauriInternals(): TauriInternals | null {
  if (typeof window === "undefined") return null;
  const candidate = (window as unknown as { __TAURI_INTERNALS__?: TauriInternals })
    .__TAURI_INTERNALS__;
  return candidate && typeof candidate.invoke === "function" ? candidate : null;
}

/** 判断当前是否运行于 Tauri 2 桌面端 WebView2 容器中 */
export function isTauriDesktop(): boolean {
  if (typeof window === "undefined") return false;
  return (
    getTauriInternals() !== null ||
    window.location.protocol === "tauri:" ||
    window.location.hostname === "tauri.localhost"
  );
}

const ENV_BACKEND_URL = (
  ((import.meta as unknown as { env?: Record<string, string | undefined> }).env
    ?.VITE_LUCID_BACKEND_URL ?? "") as string
)
  .trim()
  .replace(/\/+$/, "");

let runtimeBackendUrl = "";

/** 允许桌面壳在启动探测后动态注入真实后端地址（默认 127.0.0.1:8765） */
export function setDesktopBackendUrl(url: string): void {
  const cleaned = url.trim().replace(/\/+$/, "");
  if (cleaned.startsWith("http://") || cleaned.startsWith("https://")) {
    runtimeBackendUrl = cleaned;
  }
}

/** 返回后端 HTTP 根地址（Web 代理模式返回 ""；Tauri 桌面打包模式返回 http://127.0.0.1:8765） */
export function getBackendHttpBase(): string {
  if (runtimeBackendUrl) return runtimeBackendUrl;
  if (ENV_BACKEND_URL) return ENV_BACKEND_URL;
  if (isTauriDesktop()) return "http://127.0.0.1:8765";
  return "";
}

/** 返回后端 WebSocket 根地址（不含 /api 路径） */
export function getBackendWsOrigin(): string {
  const httpBase = getBackendHttpBase();
  if (httpBase) {
    return httpBase.replace(/^https:/i, "wss:").replace(/^http:/i, "ws:");
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}`;
}

/** 将相对 /api/... 路径（如附件预览与下载链接）在桌面打包态转换为完整后端 URL */
export function resolveBackendUrl(path: string): string {
  if (!path) return "";
  if (path.startsWith("/api/")) {
    return `${getBackendHttpBase()}${path}`;
  }
  return path;
}

async function invokeTauri<T>(
  cmd: string,
  args?: Record<string, unknown>
): Promise<T | null> {
  const internals = getTauriInternals();
  if (!internals) return null;
  return internals.invoke<T>(cmd, args);
}

export const desktopBridge = {
  isDesktop: isTauriDesktop,

  async getInfo(): Promise<DesktopInfo | null> {
    try {
      const info = await invokeTauri<DesktopInfo>("get_desktop_info");
      if (info?.backend_url) {
        setDesktopBackendUrl(info.backend_url);
      }
      return info;
    } catch {
      return null;
    }
  },

  async openWorkspaceDir(): Promise<boolean> {
    try {
      await invokeTauri<void>("open_workspace_dir");
      return true;
    } catch {
      return false;
    }
  },

  async openFolderPath(path: string): Promise<boolean> {
    try {
      await invokeTauri<void>("open_folder_path", { path });
      return true;
    } catch {
      return false;
    }
  },

  async pickLocalFolder(): Promise<string | null> {
    try {
      return await invokeTauri<string | null>("pick_local_folder");
    } catch {
      return null;
    }
  },

  async restartBackend(): Promise<string | null> {
    return invokeTauri<string>("restart_backend");
  },

  async setAutostart(enabled: boolean): Promise<boolean> {
    const res = await invokeTauri<boolean>("set_autostart", { enabled });
    return Boolean(res);
  },
};
