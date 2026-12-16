// 事件紀錄：行為事件與進出紀錄，共用燈箱檢視截圖
import { useEffect, useState } from "react";
import { api, formatDuration, formatTime, snapshotUrl, type BehaviorCode, who } from "../api";
import { IconChevronLeft, IconChevronRight } from "../components/Icons";
import Lightbox, { type LightboxItem } from "../components/Lightbox";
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

export default function EventsPage({ initialKind = "behavior" }: { initialKind?: "behavior" | "zone" }) {
  const [kind, setKind] = useState<"behavior" | "zone">(initialKind);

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
        </div>
      </div>

      {kind === "behavior" ? <BehaviorEvents /> : <ZoneEvents />}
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

function BehaviorEvents() {
  const [page, setPage] = useState(0);
  const [behavior, setBehavior] = useState("");
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);

  const { data, error } = usePolling(
    () => api.events({ limit: PAGE_SIZE, offset: page * PAGE_SIZE, behavior }),
    5000,
    [page, behavior],
  );

  const items = data?.items ?? [];
  const lightboxItems: LightboxItem[] = items
    .filter((e) => e.snapshot)
    .map((e) => ({
      url: snapshotUrl(e.snapshot!),
      title: `${who(e)} · ${e.behavior} ${NAMES[e.behavior]}`,
      subtitle: `${formatTime(e.started_at)} · ${formatDuration(e.duration_s)} · 信心 ${e.confidence.toFixed(2)}`,
      detail: e.description,
    }));

  const openSnap = (rel: string) => {
    const idx = lightboxItems.findIndex((x) => x.url === snapshotUrl(rel));
    if (idx >= 0) setLightboxIdx(idx);
  };

  return (
    <div className="space-y-3">
      <div className="flex gap-1.5 overflow-x-auto pb-0.5">
        <button
          type="button"
          onClick={() => {
            setBehavior("");
            setPage(0);
          }}
          className={`shrink-0 cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
            behavior === ""
              ? "border-zinc-900 bg-zinc-900 text-white"
              : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
          }`}
        >
          全部
        </button>
        {(Object.entries(NAMES) as [BehaviorCode, string][]).map(([code, name]) => (
          <button
            key={code}
            type="button"
            onClick={() => {
              setBehavior(code);
              setPage(0);
            }}
            className={`shrink-0 cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
              behavior === code
                ? "border-zinc-900 bg-zinc-900 text-white"
                : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
            }`}
          >
            {code} {name}
          </button>
        ))}
      </div>

      {error && <p className="text-sm text-rose-600">{error}</p>}

      <div className="space-y-2 sm:hidden">
        {items.map((e) => (
          <article key={e.id} className="flex gap-3 rounded-xl border border-zinc-200 bg-white p-3 shadow-xs">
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
              <div className="font-semibold text-zinc-900">
                {who(e)} · {NAMES[e.behavior]}
              </div>
              <div className="font-mono-num text-xs text-zinc-500">
                {formatTime(e.started_at)} · {formatDuration(e.duration_s)}
                {e.ended_at === null && (
                  <span className="ml-1.5 rounded bg-rose-100 px-1.5 py-0.5 text-[11px] font-medium text-rose-700">進行中</span>
                )}
              </div>
              {e.description && <p className="text-xs text-zinc-600">{e.description}</p>}
            </div>
          </article>
        ))}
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
              <th className="px-3 py-2.5">描述</th>
              <th className="px-3 py-2.5 text-right">信心</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {items.map((e) => (
              <tr key={e.id} className="align-middle hover:bg-zinc-50/70">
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
                <td className="whitespace-nowrap px-3 py-2 text-zinc-800">
                  <span className="rounded-md bg-zinc-100 px-2 py-0.5 text-xs font-medium text-zinc-700">
                    {e.behavior} {NAMES[e.behavior]}
                  </span>
                </td>
                <td className="font-mono-num whitespace-nowrap px-3 py-2 text-xs text-zinc-700">
                  {formatDuration(e.duration_s)}
                  {e.ended_at === null && (
                    <span className="ml-1.5 rounded bg-rose-100 px-1.5 py-0.5 text-[11px] font-medium text-rose-700">進行中</span>
                  )}
                </td>
                <td className="max-w-md px-3 py-2 text-xs text-zinc-600">{e.description ?? "—"}</td>
                <td className="font-mono-num whitespace-nowrap px-3 py-2 text-right text-xs text-zinc-500">
                  {e.confidence.toFixed(2)}
                </td>
              </tr>
            ))}
            {data && items.length === 0 && (
              <tr>
                <td colSpan={7} className="p-8 text-center text-sm text-zinc-400">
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
  const [lightboxIdx, setLightboxIdx] = useState<number | null>(null);
  const { data, error } = usePolling(() => api.zoneEvents(PAGE_SIZE, page * PAGE_SIZE), 5000, [page]);

  const rawItems = data?.items ?? [];
  const items = onlyIntrusion ? rawItems.filter((e) => e.intrusion) : rawItems;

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
          onClick={() => setOnlyIntrusion(false)}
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
          onClick={() => setOnlyIntrusion(true)}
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

      <div className="space-y-2 sm:hidden">
        {items.map((e) => (
          <article key={e.id} className="flex items-center gap-3 rounded-xl border border-zinc-200 bg-white p-3 shadow-xs">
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
              </div>
              <div className="font-mono-num mt-0.5 text-xs text-zinc-500">{formatTime(e.at)}</div>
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
            </tr>
          </thead>
          <tbody className="divide-y divide-zinc-100">
            {items.map((e) => (
              <tr key={e.id} className="align-middle hover:bg-zinc-50/70">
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
                    <span className="rounded-md bg-rose-50 px-2 py-0.5 font-medium text-rose-600">無刷卡紀錄</span>
                  ) : (
                    <span className="text-zinc-400">—</span>
                  )}
                </td>
              </tr>
            ))}
            {data && items.length === 0 && (
              <tr>
                <td colSpan={5} className="p-8 text-center text-sm text-zinc-400">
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
