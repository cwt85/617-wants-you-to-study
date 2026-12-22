// 開門紀錄：每次開門的前後截圖與進出人數，可確認或改正
import { useState } from "react";
import { api, formatTime, type Passage, snapshotUrl } from "../api";
import { usePolling } from "../usePolling";
import Lightbox, { type LightboxItem } from "./Lightbox";

const PAGE_SIZE = 10;
const reasonText = (item: Passage) =>
  item.reasons
    .map((r) => {
      if (r === "nobody") return "門開了，沒看到人進出";
      if (r === "mixed") return "同時有進有出";
      const unswiped = item.events.filter((e) => e.unswiped);
      const dirs = [unswiped.some((e) => e.direction === "in") && "進場", unswiped.some((e) => e.direction === "out") && "離場"];
      return `未刷卡${dirs.filter(Boolean).join("、")}`;
    })
    .join("；");
const clock = (iso: string) => formatTime(iso).split(" ").pop();

const pill = (active: boolean) =>
  `cursor-pointer rounded-full border px-3 py-1 text-xs font-medium transition ${
    active ? "border-zinc-900 bg-zinc-900 text-white" : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
  }`;
const button =
  "cursor-pointer rounded-md border border-zinc-200 bg-white px-2.5 py-1 text-xs font-medium text-zinc-600 transition hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50";

function Stepper({ label, value, onChange }: { label: string; value: number; onChange: (v: number) => void }) {
  const step = "h-7 w-7 cursor-pointer text-sm text-zinc-600 hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-40";
  return (
    <div className="flex items-center gap-1.5 text-xs text-zinc-600">
      {label}
      <div className="inline-flex items-center overflow-hidden rounded-md border border-zinc-300 bg-white">
        <button type="button" aria-label={`${label}減一人`} disabled={value <= 0} onClick={() => onChange(value - 1)} className={step}>
          −
        </button>
        <span aria-live="polite" className="font-mono-num w-7 text-center text-sm font-semibold text-zinc-900">
          {value}
        </span>
        <button type="button" aria-label={`${label}加一人`} disabled={value >= 99} onClick={() => onChange(value + 1)} className={step}>
          +
        </button>
      </div>
      人
    </div>
  );
}

function PassageCard({ item, onChanged, onPhoto }: { item: Passage; onChanged: () => void; onPhoto: (url: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [countIn, setCountIn] = useState(item.auto_in);
  const [countOut, setCountOut] = useState(item.auto_out);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const pending = item.status === "pending";
  const reviewed = item.status === "reviewed";

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setErr(null);
    try {
      await action();
      setEditing(false);
      onChanged();
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const edit = () => {
    setCountIn(item.count_in ?? item.auto_in);
    setCountOut(item.count_out ?? item.auto_out);
    setEditing(true);
  };

  const badge = {
    pending: ["待確認", "bg-amber-100 text-amber-800"],
    reviewed: ["已確認", "bg-emerald-50 text-emerald-700"],
    auto: ["自動計算", "bg-zinc-100 text-zinc-600"],
    settled: ["已由人數修正涵蓋", "bg-zinc-100 text-zinc-500"],
  }[item.status];
  const shownIn = item.count_in ?? item.auto_in;
  const shownOut = item.count_out ?? item.auto_out;
  const changed = reviewed && (shownIn !== item.auto_in || shownOut !== item.auto_out);

  return (
    <li className={`rounded-xl border bg-white p-3 shadow-xs ${pending ? "border-amber-300" : "border-zinc-200"}`}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <span className="font-mono-num text-sm text-zinc-900">{formatTime(item.opened_at)}</span>
        <span className="text-sm font-semibold text-zinc-900">
          進 {shownIn}　出 {shownOut}
        </span>
        <span className={`rounded-md px-2 py-0.5 text-xs font-medium ${badge[1]}`}>{badge[0]}</span>
        {item.reasons.length > 0 && (
          <span className={`text-xs ${item.reasons.includes("no_swipe") ? "text-rose-600" : "text-zinc-500"}`}>
            {reasonText(item)}
          </span>
        )}
        {changed && (
          <span className="text-xs text-zinc-500">
            系統原本：進 {item.auto_in}　出 {item.auto_out}
          </span>
        )}
        {item.events.some((e) => e.person_name) && (
          <span className="text-xs text-zinc-500">
            {item.events
              .filter((e) => e.person_name)
              .map((e) => `${e.person_name} ${e.direction === "in" ? "進" : "出"}`)
              .join("、")}
          </span>
        )}
      </div>

      {item.photos.length > 0 ? (
        <div className="mt-2.5 grid grid-cols-3 gap-1.5 md:grid-cols-6">
          {item.photos.map((p, i) => (
            <button
              key={p}
              type="button"
              onClick={() => onPhoto(snapshotUrl(p))}
              className="aspect-[4/3] cursor-pointer overflow-hidden rounded-md bg-zinc-100"
            >
              <img src={snapshotUrl(p)} alt={`第 ${i + 1} 張`} loading="lazy" className="h-full w-full object-cover" />
            </button>
          ))}
        </div>
      ) : (
        <p className="mt-2 text-xs text-zinc-400">截圖已刪除</p>
      )}

      <div className="mt-2.5 flex flex-wrap items-center justify-end gap-2.5">
        {err && <span className="mr-auto text-xs text-rose-600">{err}</span>}
        {pending || editing ? (
          <>
            <Stepper label="進" value={countIn} onChange={setCountIn} />
            <Stepper label="出" value={countOut} onChange={setCountOut} />
            {editing && (
              <button type="button" disabled={busy} onClick={() => setEditing(false)} className={button}>
                取消
              </button>
            )}
            <button
              type="button"
              disabled={busy}
              onClick={() => run(() => api.reviewPassage(item.id, countIn, countOut))}
              className="cursor-pointer rounded-md bg-zinc-900 px-3 py-1 text-xs font-medium text-white transition hover:bg-zinc-700 disabled:opacity-50"
            >
              確認
            </button>
          </>
        ) : (
          <>
            {reviewed && (
              <button type="button" disabled={busy} onClick={() => run(() => api.clearPassageReview(item.id))} className={button}>
                取消確認
              </button>
            )}
            <button type="button" disabled={busy} onClick={edit} className={button}>
              改人數
            </button>
            {!reviewed && (
              <button
                type="button"
                disabled={busy}
                onClick={() => run(() => api.reviewPassage(item.id, item.auto_in, item.auto_out))}
                className={button}
              >
                正確
              </button>
            )}
          </>
        )}
      </div>
    </li>
  );
}

export default function PassageList() {
  const [pendingOnly, setPendingOnly] = useState(true);
  const [page, setPage] = useState(0);
  const [version, setVersion] = useState(0); // 確認後立即重抓
  const [photo, setPhoto] = useState<number | null>(null);
  const { data, error } = usePolling(() => api.passages(PAGE_SIZE, page * PAGE_SIZE, pendingOnly), 5000, [
    page,
    pendingOnly,
    version,
  ]);

  const items = data?.items ?? [];
  const pages = Math.max(1, Math.ceil((data?.total ?? 0) / PAGE_SIZE));
  if (data && page >= pages) setPage(pages - 1); // 最後一頁確認完後往前一頁

  const photos: LightboxItem[] = items.flatMap((p) =>
    p.photos.map((rel, i) => ({
      url: snapshotUrl(rel),
      title: `${clock(p.opened_at)} 開門`,
      subtitle: `第 ${i + 1}／${p.photos.length} 張`,
    })),
  );

  const select = (next: boolean) => {
    setPendingOnly(next);
    setPage(0);
  };

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-1.5">
        <button type="button" onClick={() => select(true)} className={pill(pendingOnly)}>
          待確認
        </button>
        <button type="button" onClick={() => select(false)} className={pill(!pendingOnly)}>
          全部
        </button>
        {data && data.accuracy.reviewed > 0 && (
          <span className="ml-auto text-xs text-zinc-500">
            已核對 {data.accuracy.reviewed} 筆，系統算對 {data.accuracy.correct} 筆
          </span>
        )}
      </div>

      {error && <p className="text-sm text-rose-600">{error}</p>}
      {data && items.length === 0 && (
        <p className="rounded-xl border border-zinc-200 bg-white py-10 text-center text-sm text-zinc-400">
          {pendingOnly ? "沒有待確認的紀錄" : "還沒有開門紀錄"}
        </p>
      )}
      <ul className="space-y-3">
        {items.map((p) => (
          <PassageCard
            key={p.id}
            item={p}
            onChanged={() => setVersion((v) => v + 1)}
            onPhoto={(url) => setPhoto(photos.findIndex((x) => x.url === url))}
          />
        ))}
      </ul>

      {pages > 1 && (
        <div className="flex items-center justify-center gap-3 text-xs text-zinc-500">
          <button type="button" disabled={page === 0} onClick={() => setPage(page - 1)} className={button}>
            上一頁
          </button>
          <span className="font-mono-num">
            {page + 1} / {pages}
          </span>
          <button type="button" disabled={page >= pages - 1} onClick={() => setPage(page + 1)} className={button}>
            下一頁
          </button>
        </div>
      )}

      {photo !== null && photos[photo] && (
        <Lightbox items={photos} index={photo} onClose={() => setPhoto(null)} onNavigate={setPhoto} />
      )}
    </div>
  );
}
