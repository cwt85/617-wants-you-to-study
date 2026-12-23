// 後端 API 的型別與呼叫函式；所有網址都是相對路徑，開發時由 Vite proxy 轉給 FastAPI

export type BehaviorCode = "B0" | "B1" | "B2" | "B3" | "B4" | "B5" | "B6";

export interface LivePerson {
  number: number;
  label: string;
  name: string | null;
  named?: boolean;
  uncertain?: boolean; // 交錯或短暫消失後還沒看到臉，名字可能不是本人
  face_id: number | null;
  box: [number, number, number, number];
  behaviors: Partial<Record<BehaviorCode, number>>; // 行為代號 → 已持續秒數
  activity?: string | null;
  activity_detail?: string | null;
  empty?: boolean; // 框裡沒有人（空椅子、衣物、雜物）
  gesture?: string | null;
  gesture_hold_s?: number;
  gesture_status?: "holding" | "door_open" | "unnamed" | "unverified" | null;
}

/** 手勢觸發後門禁的回應；null 表示只在網頁顯示，沒有要求開門 */
export type UnlockResult = "pending" | "opened" | "failed" | null;

export interface GestureState {
  enabled: boolean;
  show_skeleton: boolean;
  require_named_face: boolean;
  unlock_door: boolean;
  door_open: boolean;
  door_open_by: string | null;
  door_open_at: string | null;
  door_open_remaining_s: number;
  unlock?: UnlockResult;
  hands_detected: number;
  middle_finger_detected: boolean;
  recent: {
    at: string;
    person_no: number;
    person_name: string;
    face_id: number | null;
    unlock?: UnlockResult;
  }[];
}

export interface LiveState {
  running: boolean;
  fps: number;
  frame_size: [number, number] | null;
  people: LivePerson[];
  behavior_names: Record<BehaviorCode, string>;
  thresholds: Partial<Record<BehaviorCode, number>>;
  counts_today: { in: number; out: number; intrusions: number };
  occupancy: number; // 場域人數，跨日延續；漏算時可能是負數
  pending_passages: number; // 待人工確認的開門紀錄
  zone_enabled: boolean;
  vlm_enabled: boolean;
  telegram_enabled: boolean;
  gesture?: GestureState;
  source_type: string;
  source_connected: boolean | null;
  error: string | null;
  health?: Record<string, { status: "ok" | "failing"; detail: string }>;
  monitoring_active?: boolean;
  schedule_reason?: "break" | "off_hours" | "dark" | "too_dark" | null;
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

export interface OccupancyCorrection {
  id: number;
  at: string;
  before: number;
  count: number;
  note: string | null;
  undone_at: string | null;
}

export interface Passage {
  id: number;
  opened_at: string;
  closed_at: string;
  auto_in: number; // 系統計數
  auto_out: number;
  count_in: number | null; // 人工確認
  count_out: number | null;
  reviewed_at: string | null;
  reasons: ("nobody" | "mixed" | "no_swipe")[];
  status: "pending" | "reviewed" | "auto" | "settled";
  affects_occupancy: boolean;
  events: { direction: "in" | "out"; person_no: number; person_name: string | null; unswiped: boolean }[];
  photos: string[];
}

export interface FacePhoto {
  id: number;
  image: string;
}

export interface FaceSampleItem {
  id: number;
  person_id: number;
  at: string;
  quality: number;
  centroid_sim?: number | null;
  outlier?: boolean;
  image: string;
}

export interface FacePerson {
  id: number;
  code: string; // P001
  name: string | null;
  display: string; // 有名字用名字，否則用代號
  samples: number;
  telegram: string | null; // 配對的 Telegram 帳號
  created_at: string;
  last_seen: string | null;
  photos: FacePhoto[];
}

export interface TelegramGroup {
  chat_id: number;
  title: string | null;
  enabled: boolean;
  photos: boolean;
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
  occupancyCorrections: (limit = 20) =>
    request<Page<OccupancyCorrection>>(`/api/occupancy/corrections?limit=${limit}`),
  correctOccupancy: (count: number, note?: string) =>
    request<OccupancyCorrection>("/api/occupancy/corrections", postJson({ count, note: note?.trim() || null })),
  undoOccupancyCorrection: (id: number) =>
    request<OccupancyCorrection>(`/api/occupancy/corrections/${id}/undo`, { method: "POST" }),
  passages: (limit: number, offset: number, pendingOnly: boolean) =>
    request<Page<Passage> & { accuracy: { reviewed: number; correct: number } }>(
      `/api/passages?limit=${limit}&offset=${offset}${pendingOnly ? "&pending_only=true" : ""}`,
    ),
  reviewPassage: (id: number, countIn: number, countOut: number) =>
    request<Passage>(`/api/passages/${id}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ count_in: countIn, count_out: countOut }),
    }),
  clearPassageReview: (id: number) => request<Passage>(`/api/passages/${id}/review`, { method: "DELETE" }),
  faces: () => request<{ enabled: boolean; items: FacePerson[] }>("/api/faces"),
  faceSamples: (personId: number) =>
    request<{ person_id: number; items: FaceSampleItem[] }>(`/api/faces/${personId}/samples`),
  splitFaceSamples: (sampleIds: number[], name?: string) =>
    request<{
      ok: boolean;
      person: { id: number; code: string; name: string | null; display: string; moved: number };
    }>("/api/faces/samples/split", postJson({ sample_ids: sampleIds, name: name?.trim() || null })),
  moveFaceSamples: (sampleIds: number[], targetId: number) =>
    request<{ ok: boolean; moved: number }>(
      "/api/faces/samples/move",
      postJson({ sample_ids: sampleIds, target_id: targetId }),
    ),
  deleteFaceSamples: (sampleIds: number[]) =>
    request<{ ok: boolean; deleted: number }>(
      "/api/faces/samples/delete",
      postJson({ sample_ids: sampleIds }),
    ),
  renameFace: (id: number, name: string) =>
    request<{ ok: boolean }>(`/api/faces/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name }),
    }),
  setFaceTelegram: (id: number, username: string) =>
    request<{ telegram: string | null }>(`/api/faces/${id}/telegram`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username }),
    }),
  telegramGroups: () => request<{ items: TelegramGroup[] }>("/api/telegram/groups"),
  updateTelegramGroup: (chatId: number, patch: { enabled?: boolean; photos?: boolean }) =>
    request<TelegramGroup>(`/api/telegram/groups/${chatId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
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
