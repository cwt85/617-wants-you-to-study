// 後端 API 的型別與呼叫函式；所有網址都是相對路徑，開發時由 Vite proxy 轉給 FastAPI

export type BehaviorCode = "B1" | "B2" | "B3" | "B4" | "B5" | "B6";

export interface LivePerson {
  number: number;
  label: string;
  name: string | null;
  box: [number, number, number, number];
  behaviors: Partial<Record<BehaviorCode, number>>; // 行為代號 → 已持續秒數
}

export interface LiveState {
  running: boolean;
  fps: number;
  frame_size: [number, number] | null;
  people: LivePerson[];
  behavior_names: Record<BehaviorCode, string>;
  thresholds: Partial<Record<BehaviorCode, number>>;
  counts_today: { in: number; out: number; intrusions: number };
  zone_enabled: boolean;
  vlm_enabled: boolean;
  telegram_enabled: boolean;
  source_type: string;
  source_connected: boolean | null;
  error: string | null;
}

export interface BehaviorEvent {
  id: number;
  started_at: string; // ISO，UTC
  ended_at: string | null; // null = 進行中
  person_no: number;
  person_name: string | null;
  behavior: BehaviorCode;
  duration_s: number;
  confidence: number;
  description: string | null;
  snapshot: string | null;
  alerts_sent: number;
}

export interface ZoneEvent {
  id: number;
  at: string;
  person_no: number;
  person_name: string | null;
  direction: "in" | "out";
  intrusion: boolean;
  snapshot: string | null;
}

export interface Page<T> {
  total: number;
  items: T[];
}

// 設定檔結構很大，前端只用到部分欄位，其他保持原樣
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type AppConfig = Record<string, any>;

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    // FastAPI 的錯誤格式是 {"detail": "..."}
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  state: () => request<LiveState>("/api/state"),
  events: (params: { limit?: number; offset?: number; behavior?: string }) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && q.set(k, String(v)));
    return request<Page<BehaviorEvent>>(`/api/events?${q}`);
  },
  zoneEvents: (limit = 50, offset = 0) => request<Page<ZoneEvent>>(`/api/zone-events?limit=${limit}&offset=${offset}`),
  config: () => request<AppConfig>("/api/config"),
  saveConfig: (patch: AppConfig) =>
    request<AppConfig>("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
  unlockDoor: () => request<{ ok: boolean }>("/api/door/unlock", { method: "POST" }),
};

export const snapshotUrl = (rel: string) => `/api/snapshots/${rel}`;

// 顯示一律用台北時間（資料庫存 UTC）
const fmt = new Intl.DateTimeFormat("zh-TW", {
  timeZone: "Asia/Taipei",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
  hour12: false,
});
export const formatTime = (iso: string | null) => (iso ? fmt.format(new Date(iso)) : "—");

export function formatDuration(seconds: number): string {
  const s = Math.floor(seconds);
  if (s < 60) return `${s} 秒`;
  if (s < 3600) return `${Math.floor(s / 60)} 分 ${s % 60} 秒`;
  return `${Math.floor(s / 3600)} 小時 ${Math.floor((s % 3600) / 60)} 分`;
}
