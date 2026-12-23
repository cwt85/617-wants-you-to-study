// 即時畫面：MJPEG 串流、系統狀態、場域人數、畫面中人員與近期事件
import { useRef, useState } from "react";
import { api, formatDuration, formatTime, snapshotUrl, type BehaviorCode, type UnlockResult, who } from "../api";
import { IconAlert, IconCamera, IconChevronRight, IconMaximize, IconRefresh } from "../components/Icons";
import Lightbox, { type LightboxItem } from "../components/Lightbox";
import OccupancyCard from "../components/OccupancyCard";
import { usePolling } from "../usePolling";

function StatusBadge({ ok, label }: { ok: boolean | null; label: string }) {
  const dot = ok === null ? "bg-zinc-400" : ok ? "bg-emerald-500" : "bg-rose-500";
  const box =
    ok === null
      ? "border-zinc-200 bg-zinc-50 text-zinc-600"
      : ok
        ? "border-emerald-200 bg-emerald-50 text-emerald-800"
        : "border-rose-200 bg-rose-50 text-rose-700";
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium ${box}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
      {label}
    </span>
  );
}

function LiveStream() {
  const containerRef = useRef<HTMLDivElement>(null);
  const [src, setSrc] = useState(() => `/api/stream.mjpg?t=${Date.now()}`);
  const [broken, setBroken] = useState(false);

  const reconnect = () => {
    setBroken(false);
    setSrc(`/api/stream.mjpg?t=${Date.now()}`);
  };

  const onError = () => {
    setBroken(true);
    setTimeout(() => {
      setBroken(false);
      setSrc(`/api/stream.mjpg?t=${Date.now()}`);
    }, 3000);
  };

  const toggleFullscreen = () => {
    const el = containerRef.current;
    if (!el) return;
    if (document.fullscreenElement) {
      document.exitFullscreen().catch(() => undefined);
    } else {
      el.requestFullscreen?.().catch(() => undefined);
    }
  };

  return (
    <section
      ref={containerRef}
      className="group relative overflow-hidden rounded-xl border border-zinc-200 bg-zinc-950"
    >
      <div className="absolute right-2.5 top-2.5 z-10 flex items-center gap-1.5 opacity-100 transition sm:opacity-0 sm:group-hover:opacity-100">
        <button
          type="button"
          onClick={reconnect}
          title="重新連線串流"
          className="inline-flex cursor-pointer items-center gap-1 rounded-md bg-black/60 px-2 py-1 text-xs text-white backdrop-blur-xs hover:bg-black/80"
        >
          <IconRefresh className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">重連</span>
        </button>
        <a
          href={`/api/snapshot.jpg?t=${Date.now()}`}
          download={`moli_snapshot_${Date.now()}.jpg`}
          title="下載目前截圖"
          className="inline-flex cursor-pointer items-center gap-1 rounded-md bg-black/60 px-2 py-1 text-xs text-white backdrop-blur-xs hover:bg-black/80"
        >
          <IconCamera className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">截圖</span>
        </a>
        <button
          type="button"
          onClick={toggleFullscreen}
          title="全螢幕"
          className="inline-flex cursor-pointer items-center justify-center rounded-md bg-black/60 p-1.5 text-white backdrop-blur-xs hover:bg-black/80"
        >
          <IconMaximize className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="relative flex aspect-[4/3] max-h-[72vh] w-full items-center justify-center">
        <div className="absolute inset-0 flex items-center justify-center text-xs text-zinc-400">等待畫面…</div>
        <img src={src} onError={onError} alt="即時標註畫面" className="relative z-[1] h-full w-full object-contain" />
        {broken && (
          <div className="absolute inset-0 z-20 flex flex-col items-center justify-center gap-2 bg-black/75">
            <p className="text-sm text-zinc-200">串流中斷，重新連線中…</p>
            <button
              type="button"
              onClick={reconnect}
              className="cursor-pointer rounded-md bg-white px-3 py-1 text-xs font-medium text-zinc-900"
            >
              立即重試
            </button>
          </div>
        )}
      </div>
    </section>
  );
}

function unlockLabel(result: UnlockResult | undefined) {
  if (result === "opened") return "已開門";
  if (result === "pending") return "開門中";
  if (result === "failed") return "開門失敗";
  return "僅顯示";
}

export default function LivePage() {
  const { data: state, error } = usePolling(api.state, 1000);
  const { data: recentEvents } = usePolling(() => api.events({ limit: 4, offset: 0 }), 8000);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const [togglingSkeleton, setTogglingSkeleton] = useState(false);
  const [skeletonErr, setSkeletonErr] = useState<string | null>(null);

  const toggleSkeleton = async () => {
    if (!state?.gesture || togglingSkeleton) return;
    setTogglingSkeleton(true);
    setSkeletonErr(null);
    try {
      await api.saveConfig({ gesture: { show_skeleton: !state.gesture.show_skeleton } });
    } catch (e) {
      setSkeletonErr(`骨架切換失敗：${(e as Error).message}`);
    } finally {
      setTogglingSkeleton(false);
    }
  };

  const eventAction = (ev: { behavior: BehaviorCode; description: string | null }) => {
    const desc = ev.description?.replace(/[，。、！？,.!?\s]+/g, "") ?? "";
    if (ev.behavior === "B0" && desc && desc.length <= 8) return desc;
    return state?.behavior_names[ev.behavior] ?? "沒在讀書";
  };

  const recentSnapshots: LightboxItem[] = (recentEvents?.items ?? [])
    .filter((e) => e.snapshot)
    .map((e) => ({
      url: snapshotUrl(e.snapshot!),
      title: `${who(e)} · ${eventAction(e)}`,
      subtitle: `${formatTime(e.started_at)} · 持續 ${formatDuration(e.duration_s)}`,
      detail: e.description && e.description.replace(/[，。、！？,.!?\s]+/g, "").length > 8 ? e.description : null,
    }));

  const sourceLabel =
    state?.source_type === "mjpeg"
      ? "樹莓派"
      : state?.source_type === "webcam"
        ? "Webcam"
        : state?.source_type === "video"
          ? "影片檔"
          : (state?.source_type ?? "來源");

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
      <div className="space-y-3">
        {state?.gesture?.enabled && state.gesture.door_open && (
          <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border-2 border-emerald-500 bg-emerald-50 px-4 py-3 text-emerald-950 shadow-xs">
            <div className="flex items-center gap-3">
              <span className="rounded-md bg-emerald-600 px-2.5 py-1 text-sm font-bold tracking-wide text-white">
                {unlockLabel(state.gesture.unlock)}
              </span>
              <div>
                <div className="text-sm font-semibold">
                  中指手勢 — {state.gesture.door_open_by ?? "已命名成員"}
                </div>
                <div className="text-xs text-emerald-800">
                  {state.gesture.unlock ? "已通過人臉與姓名辨識" : "已通過人臉與姓名辨識，未開啟實際開門"}
                </div>
              </div>
            </div>
            <span className="font-mono-num rounded-md bg-emerald-100 px-2 py-1 text-xs font-medium text-emerald-800">
              {state.gesture.door_open_remaining_s.toFixed(0)}s
            </span>
          </div>
        )}

        <LiveStream />

        <div className="rounded-xl border border-zinc-200 bg-white px-3.5 py-2.5 shadow-xs">
          {error && (
            <div className="mb-2 flex items-center gap-1.5 text-xs text-rose-600">
              <IconAlert className="h-4 w-4 shrink-0" />
              <span>連不上後端：{error}</span>
            </div>
          )}
          {skeletonErr && (
            <div className="mb-2 flex items-center gap-1.5 text-xs text-rose-600">
              <IconAlert className="h-4 w-4 shrink-0" />
              <span>{skeletonErr}</span>
            </div>
          )}
          {state?.error && (
            <div className="mb-2 flex items-center gap-1.5 break-all text-xs text-rose-600">
              <IconAlert className="h-4 w-4 shrink-0" />
              <span>{state.error}</span>
            </div>
          )}
          {state?.health &&
            Object.entries(state.health)
              .filter(([, info]) => info.status === "failing")
              .map(([name, info]) => (
                <div key={name} className="mb-2 flex items-center gap-1.5 break-all text-xs text-rose-600">
                  <IconAlert className="h-4 w-4 shrink-0" />
                  <span>
                    系統警示（{name}）：{info.detail}
                  </span>
                </div>
              ))}
          <div className="flex flex-wrap items-center gap-2">
            {state ? (
              <>
                <StatusBadge ok={state.running} label={state.running ? "分析中" : "已停止"} />
                <StatusBadge ok={state.source_connected} label={sourceLabel} />
                <StatusBadge ok={state.vlm_enabled} label="多模態" />
                <StatusBadge ok={state.telegram_enabled} label="Telegram" />
                {state.gesture && (
                  <>
                    <StatusBadge
                      ok={state.gesture.enabled}
                      label={
                        state.gesture.door_open
                          ? "手勢：開門"
                          : state.gesture.middle_finger_detected
                            ? "手勢：偵測到中指"
                            : `手勢（手 ${state.gesture.hands_detected}）`
                      }
                    />
                    <button
                      type="button"
                      disabled={togglingSkeleton}
                      onClick={toggleSkeleton}
                      className={`inline-flex cursor-pointer items-center gap-1.5 rounded-md border px-2 py-0.5 text-xs font-medium transition ${
                        state.gesture.show_skeleton
                          ? "border-sky-300 bg-sky-50 text-sky-800 hover:bg-sky-100"
                          : "border-zinc-200 bg-zinc-50 text-zinc-600 hover:bg-zinc-100"
                      }`}
                    >
                      骨架：{state.gesture.show_skeleton ? "開" : "關"}
                    </button>
                  </>
                )}
                {state.monitoring_active === false && (
                  <StatusBadge
                    ok={null}
                    label={
                      {
                        break: "休息時段（僅計進出）",
                        off_hours: "非監控時段（僅計進出）",
                        dark: "暗光（僅計進出）",
                        too_dark: "畫面太暗（暫停偵測）",
                      }[state.schedule_reason ?? "off_hours"]
                    }
                  />
                )}
                <span className="font-mono-num ml-auto text-xs text-zinc-500">
                  {state.fps.toFixed(1)} 張／秒
                  {state.frame_size ? ` · ${state.frame_size[0]}×${state.frame_size[1]}` : ""}
                </span>
              </>
            ) : (
              <span className="text-xs text-zinc-400">載入狀態中…</span>
            )}
          </div>
        </div>
      </div>

      <aside className="space-y-4">
        {state?.gesture?.enabled && (
          <section
            className={`rounded-xl border p-4 shadow-xs ${
              state.gesture.door_open
                ? "border-emerald-400 bg-emerald-50/70"
                : "border-zinc-200 bg-white"
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold text-zinc-900">中指開門</h2>
              <span
                className={`rounded-md px-2 py-0.5 text-xs font-semibold ${
                  state.gesture.door_open
                    ? "bg-emerald-600 text-white"
                    : state.gesture.middle_finger_detected
                      ? "bg-amber-100 text-amber-800"
                      : "bg-zinc-100 text-zinc-600"
                }`}
              >
                {state.gesture.door_open
                  ? unlockLabel(state.gesture.unlock)
                  : state.gesture.middle_finger_detected
                    ? "偵測到中指"
                    : "待命中"}
              </span>
            </div>
            {state.gesture.door_open && (
              <p className="mt-1.5 text-xs text-zinc-600">
                {`觸發者：${state.gesture.door_open_by ?? "—"}（剩餘 ${state.gesture.door_open_remaining_s.toFixed(0)} 秒）`}
              </p>
            )}
            {state.gesture.recent.length > 0 && (
              <ul className="mt-2.5 space-y-1 border-t border-zinc-100 pt-2">
                {state.gesture.recent.slice(0, 4).map((item, idx) => (
                  <li key={`${item.at}-${idx}`} className="flex items-center justify-between text-xs">
                    <span className="font-medium text-emerald-800">
                      {unlockLabel(item.unlock)} · {item.person_name} #{item.person_no}
                    </span>
                    <span className="font-mono-num text-[11px] text-zinc-500">{formatTime(item.at)}</span>
                  </li>
                ))}
              </ul>
            )}
          </section>
        )}

        {state?.zone_enabled && <OccupancyCard state={state} />}

        <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-zinc-900">畫面中的人</h2>
            <span className="font-mono-num text-xs text-zinc-500">{state?.people.filter((p) => !p.empty).length ?? 0} 人</span>
          </div>

          {state && state.people.length === 0 ? (
            <p className="py-4 text-center text-xs text-zinc-400">目前沒有偵測到人</p>
          ) : (
            <ul className="grid gap-2 sm:grid-cols-2 lg:grid-cols-1">
              {state?.people.map((p) => {
                const entries = Object.entries(p.behaviors) as [BehaviorCode, number][];
                const hasAlert = entries.some(([code, sec]) => sec >= (state.thresholds[code] ?? Infinity));
                return (
                  <li
                    key={p.number}
                    className={`rounded-lg border p-2.5 text-sm ${
                      hasAlert ? "border-rose-200 bg-rose-50/50" : "border-zinc-200 bg-zinc-50/40"
                    } ${p.empty ? "opacity-50" : ""}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-zinc-900">{p.label}</span>
                        {state.gesture?.enabled && (
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                              p.uncertain
                                ? "bg-amber-100 text-amber-800"
                                : p.named ? "bg-emerald-50 text-emerald-700" : "bg-zinc-100 text-zinc-500"
                            }`}
                          >
                            {p.uncertain ? `#${p.number} 待確認` : p.named ? "已命名" : "未命名"}
                          </span>
                        )}
                      </div>
                      <span className={`text-xs ${hasAlert ? "font-medium text-rose-600" : "text-zinc-500"}`}>
                        {entries.length === 0 ? (p.activity ?? "正常") : hasAlert ? "已超標" : "累計中"}
                      </span>
                    </div>
                    {p.gesture_status && (
                      <div
                        className={`mt-1.5 inline-flex items-center rounded-md px-2 py-0.5 text-xs font-medium ${
                          p.gesture_status === "door_open"
                            ? "bg-emerald-600 text-white"
                            : p.gesture_status === "holding"
                              ? "bg-emerald-100 text-emerald-800"
                              : "bg-amber-100 text-amber-800"
                        }`}
                      >
                        {p.gesture_status === "door_open"
                          ? "中指手勢已通過姓名驗證"
                          : p.gesture_status === "holding"
                            ? `偵測到中指，確認中（${(p.gesture_hold_s ?? 0).toFixed(1)}s）`
                            : p.gesture_status === "unverified"
                              ? "偵測到中指，請露出正臉確認身分"
                              : "偵測到中指（尚未輸入姓名，不開門）"}
                      </div>
                    )}
                    {p.activity_detail && p.activity_detail !== p.activity && entries.length === 0 && (
                      <p className="mt-1 text-xs text-zinc-500">{p.activity_detail}</p>
                    )}
                    {entries.length > 0 && (
                      <div className="mt-2 space-y-1.5">
                        {entries.map(([code, sec]) => {
                          const limit = state.thresholds[code];
                          const over = limit !== undefined && sec >= limit;
                          const pct = limit && limit > 0 ? Math.min(100, Math.round((sec / limit) * 100)) : 100;
                          const labelText =
                            code === "B0" && (p.activity_detail || p.activity)
                              ? `${state.behavior_names[code]}（${p.activity_detail || p.activity}）`
                              : (state.behavior_names[code] ?? "沒在讀書");
                          return (
                            <div key={code} className="space-y-1">
                              <div className="flex items-center justify-between text-xs">
                                <span className={over ? "font-medium text-rose-600" : "text-amber-700"}>
                                  {labelText}
                                </span>
                                <span className="font-mono-num text-zinc-600">
                                  {formatDuration(sec)}
                                  {limit !== undefined && ` / ${formatDuration(limit)}`}
                                </span>
                              </div>
                              <div className="h-1.5 overflow-hidden rounded-full bg-zinc-200">
                                <div
                                  className={`h-full rounded-full ${over ? "bg-rose-500" : "bg-amber-500"}`}
                                  style={{ width: `${pct}%` }}
                                />
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </section>

        {recentEvents && recentEvents.items.length > 0 && (
          <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
            <div className="mb-2.5 flex items-center justify-between">
              <h2 className="text-sm font-semibold text-zinc-900">最近警報</h2>
              <a href="#events" className="inline-flex items-center text-xs text-zinc-500 hover:text-zinc-900">
                <span>全部</span>
                <IconChevronRight className="h-3.5 w-3.5" />
              </a>
            </div>
            <ul className="space-y-2">
              {recentEvents.items.map((ev) => {
                const snapIdx = ev.snapshot
                  ? recentSnapshots.findIndex((s) => s.url === snapshotUrl(ev.snapshot!))
                  : -1;
                return (
                  <li key={ev.id} className="flex items-center gap-2.5 rounded-lg border border-zinc-100 p-1.5">
                    {ev.snapshot && (
                      <button
                        type="button"
                        onClick={() => snapIdx >= 0 && setLightboxIdx(snapIdx)}
                        className="h-10 w-14 shrink-0 cursor-pointer overflow-hidden rounded bg-zinc-900"
                      >
                        <img src={snapshotUrl(ev.snapshot)} alt="縮圖" loading="lazy" className="h-full w-full object-cover" />
                      </button>
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-1 text-xs">
                        <span className="truncate font-medium text-zinc-900">
                          {who(ev)} · {eventAction(ev)}
                        </span>
                        <span className="font-mono-num shrink-0 text-[11px] text-zinc-500">
                          {formatDuration(ev.duration_s)}
                        </span>
                      </div>
                      <p className="truncate text-[11px] text-zinc-500">{formatTime(ev.started_at)}</p>
                    </div>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </aside>

      {lightboxIdx !== null && (
        <Lightbox
          items={recentSnapshots}
          index={lightboxIdx}
          onClose={() => setLightboxIdx(null)}
          onNavigate={setLightboxIdx}
        />
      )}
    </div>
  );
}
