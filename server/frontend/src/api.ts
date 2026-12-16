// 後端 API 的型別與呼叫函式；所有網址都是相對路徑，開發時由 Vite proxy 轉給 FastAPI

export type BehaviorCode = "B0" | "B1" | "B2" | "B3" | "B4" | "B5" | "B6";

export interface LivePerson {
  number: number;
  label: string;
  name: string | null;
  face_id: number | null;
  box: [number, number, number, number];
  behaviors: Partial<Record<BehaviorCode, number>>; // 行為代號 → 已持續秒數
  activity?: string | null;
  activity_detail?: string | null;
}

export interface LiveState {
  running: boolean;
  fps: number;
  frame_size: [number, number] | null;
  people: LivePerson[];
  behavior_names: Record<BehaviorCode, string>;
  thresholds: Partial<Record<BehaviorCode, number>>;
  counts_today: { in: number; out: number; intrusions: number };
  occupancy: number; // 場域人數 = 今日進場 − 離場
  zone_enabled: boolean;
  vlm_enabled: boolean;
  telegram_enabled: boolean;
  source_type: string;
  source_connected: boolean | null;
  error: string | null;
  health?: Record<string, { status: "ok" | "failing"; detail: string }>;
  monitoring_active?: boolean;
  schedule_reason?: "break" | "off_hours" | null;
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
  false_positive?: boolean;
  feedback_label?: string | null;
  feedback_note?: string | null;
}

export interface ZoneEvent {
  id: number;
  at: string;
  person_no: number;
  person_name: string | null;
  direction: "in" | "out";
  intrusion: boolean;
  snapshot: string | null;
  false_positive?: boolean;
  feedback_note?: string | null;
}

export interface FacePhoto {
  id: number;
  image: string;
}

export interface FacePerson {
  id: number;
  code: string; // P001
  name: string | null;
  display: string; // 有名字用名字，否則用代號
  samples: number;
  created_at: string;
  last_seen: string | null;
  photos: FacePhoto[];
}

export interface Page<T> {
  total: number;
  items: T[];
}

// 設定檔結構很大，前端只用到部分欄位，其他保持原樣
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type AppConfig = Record<string, any>;

// 任何請求回 401 就通知 App 切回登入頁
export const UNAUTHORIZED_EVENT = "moli:unauthorized";

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (res.status === 401 && url !== "/api/login") {
    window.dispatchEvent(new Event(UNAUTHORIZED_EVENT));
  }
  if (!res.ok) {
    // FastAPI 的錯誤格式是 {"detail": "..."}
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

const postJson = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  session: () => request<{ authenticated: boolean }>("/api/session"),
  login: (password: string) => request<{ authenticated: boolean }>("/api/login", postJson({ password })),
  logout: () => request<{ authenticated: boolean }>("/api/logout", { method: "POST" }),
  state: () => request<LiveState>("/api/state"),
  events: (params: { limit?: number; offset?: number; behavior?: string; false_positive?: boolean }) => {
    const q = new URLSearchParams();
    Object.entries(params).forEach(([k, v]) => v !== undefined && v !== "" && q.set(k, String(v)));
    return request<Page<BehaviorEvent>>(`/api/events?${q}`);
  },
  setBehaviorFeedback: (
    id: number,
    body: { false_positive: boolean; feedback_label?: string | null; feedback_note?: string | null },
  ) =>
    request<BehaviorEvent>(`/api/events/${id}/feedback`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  zoneEvents: (limit = 50, offset = 0, intrusionOnly = false) =>
    request<Page<ZoneEvent>>(
      `/api/zone-events?limit=${limit}&offset=${offset}${intrusionOnly ? "&intrusion_only=true" : ""}`,
    ),
  setZoneFeedback: (id: number, body: { false_positive: boolean; feedback_note?: string | null }) =>
    request<ZoneEvent>(`/api/zone-events/${id}/feedback`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  faces: () => request<{ enabled: boolean; items: FacePerson[] }>("/api/faces"),
  renameFace: (id: number, name: string) =>
    request<{ ok: boolean }>(`/api/faces/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  mergeFaces: (target: number, sources: number[]) => request<{ ok: boolean }>("/api/faces/merge", postJson({ target, sources })),
  deleteFace: (id: number) => request<{ ok: boolean }>(`/api/faces/${id}`, { method: "DELETE" }),
  deleteFaceSample: (id: number) => request<{ ok: boolean }>(`/api/faces/samples/${id}`, { method: "DELETE" }),
  config: () => request<AppConfig>("/api/config"),
  saveConfig: (patch: AppConfig) =>
    request<AppConfig>("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    }),
};

export const snapshotUrl = (rel: string) => `/api/snapshots/${rel}`;
export const faceImageUrl = (rel: string) => `/api/face-images/${rel}`;

// 事件上顯示的人：認出臉就顯示「名字 #編號」，否則只有編號
export const who = (e: { person_name: string | null; person_no: number }) =>
  e.person_name ? `${e.person_name} #${e.person_no}` : `#${e.person_no}`;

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
