// 事件紀錄：行為事件（含警報截圖）與入口區進出紀錄
import { useState } from "react";
import { api, formatDuration, formatTime, snapshotUrl, type BehaviorCode } from "../api";
import { usePolling } from "../usePolling";

const PAGE_SIZE = 20;
const NAMES: Record<BehaviorCode, string> = {
  B1: "滑手機",
  B2: "趴睡",
  B3: "躺臥",
  B4: "拿搖桿",
  B5: "在電腦前但沒在用",
  B6: "用電腦打遊戲",
};

export default function EventsPage() {
  const [kind, setKind] = useState<"behavior" | "zone">("behavior");
  return (
    <div className="space-y-4">
      <div className="flex gap-2">
        {(["behavior", "zone"] as const).map((k) => (
          <button
            key={k}
            onClick={() => setKind(k)}
            className={`flex-1 rounded-lg px-3 py-2 text-sm sm:flex-none ${kind === k ? "bg-slate-900 text-white" : "bg-white shadow-sm"}`}
          >
            {k === "behavior" ? "行為事件" : "進出紀錄"}
          </button>
        ))}
      </div>
      {kind === "behavior" ? <BehaviorEvents /> : <ZoneEvents />}
    </div>
  );
}

function Pager({ page, total, onChange }: { page: number; total: number; onChange: (p: number) => void }) {
  const pages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  return (
    <div className="flex items-center justify-end gap-2 text-sm">
      <span className="text-slate-500">共 {total} 筆</span>
      <button disabled={page === 0} onClick={() => onChange(page - 1)} className="rounded-lg bg-white px-3 py-1.5 shadow-sm disabled:opacity-40">
        上一頁
      </button>
      <span>
        {page + 1} / {pages}
      </span>
      <button disabled={page + 1 >= pages} onClick={() => onChange(page + 1)} className="rounded-lg bg-white px-3 py-1.5 shadow-sm disabled:opacity-40">
        下一頁
      </button>
    </div>
  );
}

function BehaviorEvents() {
  const [page, setPage] = useState(0);
  const [behavior, setBehavior] = useState("");
  const [preview, setPreview] = useState<string | null>(null);
  // 每 5 秒重新整理，進行中事件的持續秒數會跟著更新
  const { data, error } = usePolling(
    () => api.events({ limit: PAGE_SIZE, offset: page * PAGE_SIZE, behavior }),
    5000,
    [page, behavior],
  );

  return (
    <div className="space-y-3">
      <div className="flex items-center gap-2">
        <label className="text-sm">行為：</label>
        <select
          value={behavior}
          onChange={(e) => {
            setBehavior(e.target.value);
            setPage(0);
          }}
          className="flex-1 rounded-lg border border-slate-300 bg-white px-2 py-2 text-sm sm:flex-none"
        >
          <option value="">全部</option>
          {Object.entries(NAMES).map(([code, name]) => (
            <option key={code} value={code}>
              {code} {name}
            </option>
          ))}
        </select>
      </div>
      {error && <p className="text-rose-600">{error}</p>}
      {/* 手機：卡片列表 */}
      <ul className="space-y-2 sm:hidden">
        {data?.items.map((e) => (
          <li key={e.id} className="flex gap-3 rounded-xl bg-white p-3 shadow-sm">
            {e.snapshot && (
              <img
                src={snapshotUrl(e.snapshot)}
                alt="警報截圖"
                loading="lazy"
                onClick={() => setPreview(snapshotUrl(e.snapshot!))}
                className="h-20 w-28 shrink-0 rounded-lg object-cover"
              />
            )}
            <div className="min-w-0 space-y-0.5 text-sm">
              <div className="font-semibold">
                {e.person_name ?? `#${e.person_no}`} · {NAMES[e.behavior]}
              </div>
              <div className="text-slate-500">
                {formatTime(e.started_at)} · {formatDuration(e.duration_s)}
                {e.ended_at === null && <span className="ml-1 rounded bg-rose-100 px-1 text-xs text-rose-700">進行中</span>}
              </div>
              {e.description && <div className="text-slate-600">{e.description}</div>}
            </div>
          </li>
        ))}
        {data?.items.length === 0 && <li className="rounded-xl bg-white p-6 text-center text-sm text-slate-400">還沒有事件</li>}
      </ul>
      <div className="hidden overflow-x-auto rounded-xl bg-white shadow-sm sm:block">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-50 text-slate-500">
            <tr>
              <th className="p-2">截圖</th>
              <th className="p-2">開始時間</th>
              <th className="p-2">人員</th>
              <th className="p-2">行為</th>
              <th className="p-2">持續</th>
              <th className="p-2">描述</th>
              <th className="p-2">信心</th>
            </tr>
          </thead>
          <tbody>
            {data?.items.map((e) => (
              <tr key={e.id} className="border-t border-slate-100 align-top">
                <td className="p-2">
                  {e.snapshot && (
                    <img
                      src={snapshotUrl(e.snapshot)}
                      alt="警報截圖"
                      loading="lazy"
                      onClick={() => setPreview(snapshotUrl(e.snapshot!))}
                      className="h-16 w-24 cursor-zoom-in rounded object-cover"
                    />
                  )}
                </td>
                <td className="whitespace-nowrap p-2">{formatTime(e.started_at)}</td>
                <td className="p-2">{e.person_name ?? `#${e.person_no}`}</td>
                <td className="whitespace-nowrap p-2">
                  {e.behavior} {NAMES[e.behavior]}
                </td>
                <td className="whitespace-nowrap p-2">
                  {formatDuration(e.duration_s)}
                  {e.ended_at === null && <span className="ml-1 rounded bg-rose-100 px-1 text-xs text-rose-700">進行中</span>}
                </td>
                <td className="p-2 text-slate-600">{e.description ?? "—"}</td>
                <td className="p-2">{e.confidence.toFixed(2)}</td>
              </tr>
            ))}
            {data?.items.length === 0 && (
              <tr>
                <td colSpan={7} className="p-6 text-center text-slate-400">
                  還沒有事件
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {data && <Pager page={page} total={data.total} onChange={setPage} />}

      {/* 點縮圖放大 */}
      {preview && (
        <div onClick={() => setPreview(null)} className="fixed inset-0 z-50 flex cursor-zoom-out items-center justify-center bg-black/80 p-4">
          <img src={preview} alt="警報截圖" className="max-h-full max-w-full rounded" />
        </div>
      )}
    </div>
  );
}

function ZoneEvents() {
  const [page, setPage] = useState(0);
  const { data, error } = usePolling(() => api.zoneEvents(PAGE_SIZE, page * PAGE_SIZE), 5000, [page]);
  return (
    <div className="space-y-3">
      {error && <p className="text-rose-600">{error}</p>}
      <ul className="space-y-2 sm:hidden">
        {data?.items.map((e) => (
          <li key={e.id} className="flex items-center justify-between rounded-xl bg-white p-3 text-sm shadow-sm">
            <div>
              <div className="font-semibold">
                {e.person_name ?? `#${e.person_no}`} · {e.direction === "in" ? "進場" : "離場"}
                {e.intrusion && <span className="ml-1 text-rose-600">無刷卡紀錄</span>}
              </div>
              <div className="text-slate-500">{formatTime(e.at)}</div>
            </div>
            {e.snapshot && (
              <a href={snapshotUrl(e.snapshot)} target="_blank" rel="noreferrer" className="text-sky-600 underline">
                截圖
              </a>
            )}
          </li>
        ))}
        {data?.items.length === 0 && (
          <li className="rounded-xl bg-white p-6 text-center text-sm text-slate-400">還沒有進出紀錄（需先在設定頁畫入口區）</li>
        )}
      </ul>
      <div className="hidden overflow-x-auto rounded-xl bg-white shadow-sm sm:block">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-50 text-slate-500">
            <tr>
              <th className="p-2">時間</th>
              <th className="p-2">人員</th>
              <th className="p-2">方向</th>
              <th className="p-2">刷卡</th>
              <th className="p-2">截圖</th>
            </tr>
          </thead>
          <tbody>
            {data?.items.map((e) => (
              <tr key={e.id} className="border-t border-slate-100">
                <td className="p-2">{formatTime(e.at)}</td>
                <td className="p-2">{e.person_name ?? `#${e.person_no}`}</td>
                <td className="p-2">{e.direction === "in" ? "進場" : "離場"}</td>
                <td className="p-2">{e.intrusion ? <span className="font-medium text-rose-600">無刷卡紀錄</span> : "—"}</td>
                <td className="p-2">
                  {e.snapshot && (
                    <a href={snapshotUrl(e.snapshot)} target="_blank" rel="noreferrer" className="text-sky-600 underline">
                      查看
                    </a>
                  )}
                </td>
              </tr>
            ))}
            {data?.items.length === 0 && (
              <tr>
                <td colSpan={5} className="p-6 text-center text-slate-400">
                  還沒有進出紀錄（需先在設定頁畫入口區）
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      {data && <Pager page={page} total={data.total} onChange={setPage} />}
    </div>
  );
}
