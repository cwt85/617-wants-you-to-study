// 事件紀錄：行為事件與進出紀錄，共用燈箱檢視截圖
import { useEffect, useState } from "react";
import { api, formatDuration, formatTime, snapshotUrl, type BehaviorCode, who } from "../api";
import { IconChevronLeft, IconChevronRight } from "../components/Icons";
import Lightbox, { type LightboxItem } from "../components/Lightbox";
import PassageList from "../components/PassageList";
import { usePolling } from "../usePolling";

const PAGE_SIZE = 20;

const NAMES: Record<BehaviorCode, string> = {
  B0: "沒在讀書",
  B1: "滑手機",
  B2: "趴睡",
  B3: "躺臥",
  B4: "拿搖桿",
  B5: "在電腦前沒在用",
  B6: "用電腦打遊戲",
};

export type EventKind = "behavior" | "zone" | "passages";

export default function EventsPage({ initialKind = "behavior" }: { initialKind?: EventKind }) {
  const [kind, setKind] = useState<EventKind>(initialKind);

  useEffect(() => {
    setKind(initialKind);
  }, [initialKind]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-base font-semibold text-zinc-900">事件紀錄</h1>
        <div className="inline-flex w-full rounded-lg bg-zinc-200/70 p-1 sm:w-auto">
          <button
            type="button"
            onClick={() => setKind("behavior")}
            className={`flex-1 cursor-pointer rounded-md px-3.5 py-1.5 text-sm font-medium transition sm:flex-none ${
              kind === "behavior" ? "bg-white text-zinc-900 shadow-xs" : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            行為事件
          </button>
          <button
            type="button"
            onClick={() => setKind("zone")}
            className={`flex-1 cursor-pointer rounded-md px-3.5 py-1.5 text-sm font-medium transition sm:flex-none ${
              kind === "zone" ? "bg-white text-zinc-900 shadow-xs" : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            進出紀錄
          </button>
          <button
            type="button"
            onClick={() => setKind("passages")}
            className={`flex-1 cursor-pointer rounded-md px-3.5 py-1.5 text-sm font-medium transition sm:flex-none ${
              kind === "passages" ? "bg-white text-zinc-900 shadow-xs" : "text-zinc-600 hover:text-zinc-900"
            }`}
          >
            開門紀錄
          </button>
        </div>
      </div>

      {kind === "behavior" ? <BehaviorEvents /> : kind === "zone" ? <ZoneEvents /> : <PassageList />}
    </div>
  );
}

function Pager({ page, total, onChange }: { page: number; total: number; onChange: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  return (
    <div className="flex items-center justify-between gap-2 text-xs text-zinc-500">
      <span className="font-mono-num">共 {total} 筆</span>
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          disabled={page === 0}
          onClick={() => onChange(page - 1)}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-700 hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          <IconChevronLeft className="h-3.5 w-3.5" />
          上一頁
        </button>
        <span className="font-mono-num px-2 text-zinc-700">
          {page + 1} / {pages}
        </span>
        <button
          type="button"
          disabled={page + 1 >= pages}
          onClick={() => onChange(page + 1)}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-700 hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-40"
        >
          下一頁
          <IconChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}

const FEEDBACK_LABELS = ["讀書用電腦", "走動", "看不清", "其他"];

function BehaviorEvents() {
  const [page, setPage] = useState(0);
  const [fpFilter, setFpFilter] = useState<"all" | "valid" | "fp">("all");
  const [reloadTick, setReloadTick] = useState(0);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [editLabel, setEditLabel] = useState("讀書用電腦");
  const [editNote, setEditNote] = useState("");
  const [busyId, setBusyId] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);

  const fpParam = fpFilter === "all" ? undefined : fpFilter === "fp";
  const { data, error } = usePolling(
    () => api.events({ limit: PAGE_SIZE, offset: page * PAGE_SIZE, false_positive: fpParam }),
    5000,
    [page, fpFilter, reloadTick],
  );

  const items = data?.items ?? [];
  // B0 統一代表沒在讀書，若有簡短動作詞（如滑手機、躺著、趴睡）就直接顯示該動作詞
  const actionLabel = (e: { behavior: BehaviorCode; description: string | null }) => {
    const desc = e.description?.replace(/[，。、！？,.!?\s]+/g, "") ?? "";
    if (e.behavior === "B0" && desc && desc.length <= 8) return desc;
    return NAMES[e.behavior] ?? "沒在讀書";
  };
  const extraDetail = (e: { behavior: BehaviorCode; description: string | null }) => {
    if (!e.description) return null;
    const desc = e.description.replace(/[，。、！？,.!?\s]+/g, "");
    if (e.behavior === "B0" && desc.length <= 8) return null; // 已顯示在行為標籤中，不重複顯示
    return e.description;
  };
  const lightboxItems: LightboxItem[] = items
    .filter((e) => e.snapshot)
    .map((e) => ({
      url: snapshotUrl(e.snapshot!),
      title: `${who(e)} · ${actionLabel(e)}${e.false_positive ? "（誤報）" : ""}`,
      subtitle: `${formatTime(e.started_at)} · ${formatDuration(e.duration_s)}`,
      detail: extraDetail(e),
    }));

  const openSnap = (rel: string) => {
    const idx = lightboxItems.findIndex((x) => x.url === snapshotUrl(rel));
    if (idx >= 0) setLightboxIdx(idx);
  };

  const startMark = (id: number) => {
    setEditingId(id);
    setEditLabel("讀書用電腦");
    setEditNote("");
  };

  const submitFeedback = async (id: number, falsePositive: boolean) => {
    setBusyId(id);
    setActionError(null);
    try {
      await api.setBehaviorFeedback(id, {
        false_positive: falsePositive,
        feedback_label: falsePositive ? editLabel : null,
        feedback_note: falsePositive ? editNote.trim() || null : null,
      });
      setEditingId(null);
      setReloadTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "送出誤報失敗");
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        {(
          [
            ["all", "全部"],
            ["valid", "排除誤報"],
            ["fp", "僅誤報"],
          ] as const
        ).map(([val, label]) => (
          <button
            key={val}
            type="button"
            onClick={() => {
              setFpFilter(val);
              setPage(0);
            }}
            className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
              fpFilter === val
                ? "border-zinc-900 bg-zinc-900 text-white"
                : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {error && <p className="text-sm text-rose-600">{error}</p>}
      {actionError && <p className="text-sm text-rose-600">{actionError}</p>}

      <div className="space-y-2 sm:hidden">
        {items.map((e) => {
          const extra = extraDetail(e);
          const isEditing = editingId === e.id;
          return (
            <article
              key={e.id}
              className={`space-y-2 rounded-xl border p-3 shadow-xs ${
                e.false_positive ? "border-amber-200 bg-amber-50/40" : "border-zinc-200 bg-white"
              }`}
            >
              <div className="flex gap-3">
                {e.snapshot && (
                  <button
                    type="button"
                    onClick={() => openSnap(e.snapshot!)}
                    className="h-20 w-28 shrink-0 cursor-pointer overflow-hidden rounded-lg bg-zinc-900"
                  >
                    <img src={snapshotUrl(e.snapshot)} alt="警報截圖" loading="lazy" className="h-full w-full object-cover" />
                  </button>
                )}
                <div className="min-w-0 flex-1 space-y-0.5 text-sm">
                  <div className="flex flex-wrap items-center gap-1.5 font-semibold text-zinc-900">
                    <span>
                      {who(e)} · {actionLabel(e)}
                    </span>
                    {e.false_positive && (
                      <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                        誤報{e.feedback_label ? `（${e.feedback_label}）` : ""}
                      </span>
                    )}
                  </div>
                  <div className="font-mono-num text-xs text-zinc-500">
                    {formatTime(e.started_at)} · {formatDuration(e.duration_s)}
                    {e.ended_at === null && (
                      <span className="ml-1.5 rounded bg-rose-100 px-1.5 py-0.5 text-[11px] font-medium text-rose-700">進行中</span>
                    )}
                  </div>
                  {extra && <p className="text-xs text-zinc-600">{extra}</p>}
                  {e.feedback_note && <p className="text-xs text-amber-700">備註：{e.feedback_note}</p>}
                  <div className="pt-1">
                    {e.false_positive ? (
                      <button
                        type="button"
                        disabled={busyId === e.id}
                        onClick={() => submitFeedback(e.id, false)}
                        className="cursor-pointer rounded border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-600 hover:bg-zinc-50"
                      >
                        取消誤報
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => startMark(e.id)}
                        className="cursor-pointer rounded border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-600 hover:bg-zinc-50"
                      >
                        回報誤報
                      </button>
                    )}
                  </div>
                </div>
              </div>
              {isEditing && (
                <div className="flex flex-wrap items-center gap-1.5 border-t border-zinc-100 pt-2">
                  <select
                    value={editLabel}
                    onChange={(ev) => setEditLabel(ev.target.value)}
                    className="rounded border border-zinc-300 bg-white px-2 py-1 text-xs"
                  >
                    {FEEDBACK_LABELS.map((lb) => (
                      <option key={lb} value={lb}>
                        實際：{lb}
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    value={editNote}
                    onChange={(ev) => setEditNote(ev.target.value)}
                    placeholder="備註（選填）"
                    className="min-w-0 flex-1 rounded border border-zinc-300 px-2 py-1 text-xs"
                  />
                  <button
                    type="button"
                    disabled={busyId === e.id}
                    onClick={() => submitFeedback(e.id, true)}
                    className="cursor-pointer rounded bg-zinc-900 px-2.5 py-1 text-xs text-white"
                  >
                    確認
                  </button>
                  <button
                    type="button"
                    onClick={() => setEditingId(null)}
                    className="cursor-pointer rounded border border-zinc-200 px-2 py-1 text-xs text-zinc-500"
                  >
                    取消
                  </button>
                </div>
              )}
            </article>
          );
        })}
        {data && items.length === 0 && (
          <div className="rounded-xl border border-zinc-200 bg-white p-8 text-center text-sm text-zinc-400">還沒有事件</div>
        )}
      </div>

      <div className="hidden overflow-x-auto rounded-xl border border-zinc-200 bg-white shadow-xs sm:block">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-zinc-200 bg-zinc-50 text-xs font-medium text-zinc-500">
            <tr>
              <th className="px-3 py-2.5">截圖</th>
              <th className="px-3 py-2.5">開始時間</th>
              <th className="px-3 py-2.5">人員</th>
              <th className="px-3 py-2.5">行為</th>
              <th className="px-3 py-2.5">持續</th>
              <th className="px-3 py-2.5 text-right">回報</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {items.map((e) => {
              const extra = extraDetail(e);
              const isEditing = editingId === e.id;
              return (
                <tr
                  key={e.id}
                  className={`align-middle ${e.false_positive ? "bg-amber-50/40 text-zinc-500" : "hover:bg-zinc-50/70"}`}
                >
                  <td className="px-3 py-2">
                    {e.snapshot ? (
                      <button
                        type="button"
                        onClick={() => openSnap(e.snapshot!)}
                        className="block h-14 w-24 cursor-zoom-in overflow-hidden rounded-md bg-zinc-900"
                      >
                        <img src={snapshotUrl(e.snapshot)} alt="警報截圖" loading="lazy" className="h-full w-full object-cover" />
                      </button>
                    ) : (
                      <span className="text-zinc-300">—</span>
                    )}
                  </td>
                  <td className="font-mono-num whitespace-nowrap px-3 py-2 text-xs text-zinc-600">{formatTime(e.started_at)}</td>
                  <td className="whitespace-nowrap px-3 py-2 font-medium text-zinc-900">{who(e)}</td>
                  <td className="px-3 py-2 text-zinc-800">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-block rounded-md bg-zinc-100 px-2 py-0.5 text-xs font-medium text-zinc-700">
                        {actionLabel(e)}
                      </span>
                      {e.false_positive && (
                        <span className="inline-block rounded-md bg-amber-100 px-2 py-0.5 text-xs font-medium text-amber-800">
                          誤報{e.feedback_label ? ` · 實際為${e.feedback_label}` : ""}
                        </span>
                      )}
                    </div>
                    {extra && <p className="mt-1 max-w-md text-xs text-zinc-500">{extra}</p>}
                    {e.feedback_note && <p className="mt-0.5 max-w-md text-xs text-amber-700">備註：{e.feedback_note}</p>}
                  </td>
                  <td className="font-mono-num whitespace-nowrap px-3 py-2 text-xs text-zinc-700">
                    {formatDuration(e.duration_s)}
                    {e.ended_at === null && (
                      <span className="ml-1.5 rounded bg-rose-100 px-1.5 py-0.5 text-[11px] font-medium text-rose-700">進行中</span>
                    )}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-right text-xs">
                    {isEditing ? (
                      <div className="inline-flex items-center gap-1.5">
                        <select
                          value={editLabel}
                          onChange={(ev) => setEditLabel(ev.target.value)}
                          className="rounded border border-zinc-300 bg-white px-1.5 py-1 text-xs text-zinc-800"
                        >
                          {FEEDBACK_LABELS.map((lb) => (
                            <option key={lb} value={lb}>
                              {lb}
                            </option>
                          ))}
                        </select>
                        <input
                          type="text"
                          value={editNote}
                          onChange={(ev) => setEditNote(ev.target.value)}
                          placeholder="備註"
                          className="w-28 rounded border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-800"
                        />
                        <button
                          type="button"
                          disabled={busyId === e.id}
                          onClick={() => submitFeedback(e.id, true)}
                          className="cursor-pointer rounded bg-zinc-900 px-2 py-1 text-xs text-white hover:bg-zinc-800"
                        >
                          確定
                        </button>
                        <button
                          type="button"
                          onClick={() => setEditingId(null)}
                          className="cursor-pointer rounded border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-600"
                        >
                          取消
                        </button>
                      </div>
                    ) : e.false_positive ? (
                      <button
                        type="button"
                        disabled={busyId === e.id}
                        onClick={() => submitFeedback(e.id, false)}
                        className="cursor-pointer rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
                      >
                        取消誤報
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => startMark(e.id)}
                        className="cursor-pointer rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
                      >
                        誤報
                      </button>
                    )}
                  </td>
                </tr>
              );
            })}
            {data && items.length === 0 && (
              <tr>
                <td colSpan={6} className="p-8 text-center text-sm text-zinc-400">
                  還沒有事件
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {data && <Pager page={page} total={data.total} onChange={setPage} />}

      {lightboxIdx !== null && (
        <Lightbox
          items={lightboxItems}
          index={lightboxIdx}
          onClose={() => setLightboxIdx(null)}
          onNavigate={setLightboxIdx}
        />
      )}
    </div>
  );
}

function ZoneEvents() {
  const [page, setPage] = useState(0);
  const [onlyIntrusion, setOnlyIntrusion] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);
  const [busyId, setBusyId] = useState<number | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const { data, error } = usePolling(
    () => api.zoneEvents(PAGE_SIZE, page * PAGE_SIZE, onlyIntrusion),
    5000,
    [page, onlyIntrusion, reloadTick],
  );

  const items = data?.items ?? [];

  const toggleZoneFp = async (id: number, next: boolean) => {
    setBusyId(id);
    setActionError(null);
    try {
      await api.setZoneFeedback(id, { false_positive: next });
      setReloadTick((t) => t + 1);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : "更新誤報狀態失敗");
    } finally {
      setBusyId(null);
    }
  };

  const lightboxItems: LightboxItem[] = items
    .filter((e) => e.snapshot)
    .map((e) => ({
      url: snapshotUrl(e.snapshot!),
      title: `${who(e)} · ${e.direction === "in" ? "進場" : "離場"}${e.intrusion ? "（無刷卡紀錄）" : ""}`,
      subtitle: formatTime(e.at),
    }));

  const openSnap = (rel: string) => {
    const idx = lightboxItems.findIndex((x) => x.url === snapshotUrl(rel));
    if (idx >= 0) setLightboxIdx(idx);
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => {
            setOnlyIntrusion(false);
            setPage(0);
          }}
          className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
            !onlyIntrusion
              ? "border-zinc-900 bg-zinc-900 text-white"
              : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
          }`}
        >
          全部
        </button>
        <button
          type="button"
          onClick={() => {
            setOnlyIntrusion(true);
            setPage(0);
          }}
          className={`cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
            onlyIntrusion
              ? "border-rose-600 bg-rose-600 text-white"
              : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
          }`}
        >
          僅未刷卡
        </button>
      </div>

      {error && <p className="text-sm text-rose-600">{error}</p>}
      {actionError && <p className="text-sm text-rose-600">{actionError}</p>}

      <div className="space-y-2 sm:hidden">
        {items.map((e) => (
          <article
            key={e.id}
            className={`flex items-center gap-3 rounded-xl border p-3 shadow-xs ${
              e.false_positive ? "border-amber-200 bg-amber-50/40" : "border-zinc-200 bg-white"
            }`}
          >
            {e.snapshot && (
              <button
                type="button"
                onClick={() => openSnap(e.snapshot!)}
                className="h-16 w-24 shrink-0 cursor-pointer overflow-hidden rounded-lg bg-zinc-900"
              >
                <img src={snapshotUrl(e.snapshot)} alt="進場截圖" loading="lazy" className="h-full w-full object-cover" />
              </button>
            )}
            <div className="min-w-0 flex-1 text-sm">
              <div className="flex flex-wrap items-center gap-1.5 font-semibold text-zinc-900">
                <span>{who(e)}</span>
                <span className="text-xs font-normal text-zinc-500">{e.direction === "in" ? "進場" : "離場"}</span>
                {e.intrusion && (
                  <span className="rounded bg-rose-50 px-1.5 py-0.5 text-xs font-medium text-rose-600">無刷卡紀錄</span>
                )}
                {e.false_positive && (
                  <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">誤報</span>
                )}
              </div>
              <div className="font-mono-num mt-0.5 text-xs text-zinc-500">{formatTime(e.at)}</div>
              {e.intrusion && (
                <button
                  type="button"
                  disabled={busyId === e.id}
                  onClick={() => toggleZoneFp(e.id, !e.false_positive)}
                  className="mt-1 cursor-pointer rounded border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-600 hover:bg-zinc-50"
                >
                  {e.false_positive ? "取消誤報" : "標記誤報"}
                </button>
              )}
            </div>
          </article>
        ))}
        {data && items.length === 0 && (
          <div className="rounded-xl border border-zinc-200 bg-white p-8 text-center text-sm text-zinc-400">
            還沒有進出紀錄
          </div>
        )}
      </div>

      <div className="hidden overflow-x-auto rounded-xl border border-zinc-200 bg-white shadow-xs sm:block">
        <table className="w-full text-left text-sm">
          <thead className="border-b border-zinc-200 bg-zinc-50 text-xs font-medium text-zinc-500">
            <tr>
              <th className="px-3 py-2.5">截圖</th>
              <th className="px-3 py-2.5">時間</th>
              <th className="px-3 py-2.5">人員</th>
              <th className="px-3 py-2.5">方向</th>
              <th className="px-3 py-2.5">刷卡</th>
              <th className="px-3 py-2.5 text-right">回報</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {items.map((e) => (
              <tr
                key={e.id}
                className={`align-middle ${e.false_positive ? "bg-amber-50/40 text-zinc-500" : "hover:bg-zinc-50/70"}`}
              >
                <td className="px-3 py-2">
                  {e.snapshot ? (
                    <button
                      type="button"
                      onClick={() => openSnap(e.snapshot!)}
                      className="block h-14 w-24 cursor-zoom-in overflow-hidden rounded-md bg-zinc-900"
                    >
                      <img src={snapshotUrl(e.snapshot)} alt="進場截圖" loading="lazy" className="h-full w-full object-cover" />
                    </button>
                  ) : (
                    <span className="text-zinc-300">—</span>
                  )}
                </td>
                <td className="font-mono-num whitespace-nowrap px-3 py-2 text-xs text-zinc-600">{formatTime(e.at)}</td>
                <td className="whitespace-nowrap px-3 py-2 font-medium text-zinc-900">{who(e)}</td>
                <td className="whitespace-nowrap px-3 py-2 text-xs text-zinc-700">
                  {e.direction === "in" ? "進場" : "離場"}
                </td>
                <td className="whitespace-nowrap px-3 py-2 text-xs">
                  {e.intrusion ? (
                    <div className="inline-flex items-center gap-1.5">
                      <span className="rounded-md bg-rose-50 px-2 py-0.5 font-medium text-rose-600">無刷卡紀錄</span>
                      {e.false_positive && (
                        <span className="rounded-md bg-amber-100 px-2 py-0.5 font-medium text-amber-800">誤報</span>
                      )}
                    </div>
                  ) : (
                    <span className="text-zinc-400">—</span>
                  )}
                </td>
                <td className="whitespace-nowrap px-3 py-2 text-right text-xs">
                  {e.intrusion ? (
                    <button
                      type="button"
                      disabled={busyId === e.id}
                      onClick={() => toggleZoneFp(e.id, !e.false_positive)}
                      className="cursor-pointer rounded-md border border-zinc-200 bg-white px-2 py-1 text-xs text-zinc-600 hover:bg-zinc-50"
                    >
                      {e.false_positive ? "取消誤報" : "誤報"}
                    </button>
                  ) : (
                    <span className="text-zinc-300">—</span>
                  )}
                </td>
              </tr>
            ))}
            {data && items.length === 0 && (
              <tr>
                <td colSpan={6} className="p-8 text-center text-sm text-zinc-400">
                  還沒有進出紀錄（需先在設定頁畫入口區）
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {data && <Pager page={page} total={data.total} onChange={setPage} />}

      {lightboxIdx !== null && (
        <Lightbox
          items={lightboxItems}
          index={lightboxIdx}
          onClose={() => setLightboxIdx(null)}
          onNavigate={setLightboxIdx}
        />
      )}
    </div>
  );
}
