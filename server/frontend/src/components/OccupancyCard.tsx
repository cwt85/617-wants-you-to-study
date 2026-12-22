// 場域人數卡片：目前人數、今日進出，以及手動修正與修正紀錄
import { type FormEvent, useState } from "react";
import { api, formatTime, type LiveState } from "../api";
import { usePolling } from "../usePolling";

const smallButton =
  "cursor-pointer rounded-md border border-zinc-200 bg-white px-2 py-0.5 text-xs font-medium text-zinc-600 transition hover:bg-zinc-50 disabled:cursor-not-allowed disabled:opacity-50";

export default function OccupancyCard({ state }: { state: LiveState }) {
  const [version, setVersion] = useState(0); // 修正後立即重抓紀錄
  const { data: corrections } = usePolling(() => api.occupancyCorrections(20), 15000, [version]);
  const [editing, setEditing] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [count, setCount] = useState("");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const items = corrections?.items ?? [];
  const latest = items.find((c) => !c.undone_at); // 只有最近一次有效的修正可以復原

  const run = async (action: () => Promise<unknown>) => {
    setBusy(true);
    setErr(null);
    try {
      await action();
      setVersion((v) => v + 1);
      return true;
    } catch (e) {
      setErr((e as Error).message);
      return false;
    } finally {
      setBusy(false);
    }
  };

  const openForm = () => {
    setCount(String(Math.max(0, state.occupancy)));
    setNote("");
    setErr(null);
    setEditing(true);
  };

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (await run(() => api.correctOccupancy(Number(count), note))) setEditing(false);
  };

  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
      <div className="flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold text-zinc-900">場域人數</h2>
        <div className="flex items-center gap-2.5">
          {!editing && (
            <button type="button" onClick={openForm} className={smallButton}>
              修正
            </button>
          )}
          <span className={`font-mono-num text-3xl font-bold ${state.occupancy < 0 ? "text-rose-600" : "text-zinc-900"}`}>
            {state.occupancy}
          </span>
        </div>
      </div>

      {state.pending_passages > 0 && (
        <a
          href="#events/passages"
          className="mt-2 flex items-center justify-between rounded-md bg-amber-50 px-2.5 py-1.5 text-xs font-medium text-amber-800 transition hover:bg-amber-100"
        >
          <span>{state.pending_passages} 筆開門紀錄待確認</span>
          <span>去確認</span>
        </a>
      )}

      {editing && (
        <form onSubmit={submit} className="mt-3 space-y-2 rounded-lg border border-zinc-200 bg-zinc-50 p-2.5">
          <label className="flex items-center justify-between gap-2 text-xs text-zinc-600">
            現在實際人數
            <input
              type="number"
              inputMode="numeric"
              min={0}
              max={999}
              step={1}
              required
              autoFocus
              value={count}
              onFocus={(e) => e.target.select()}
              onChange={(e) => setCount(e.target.value)}
              className="font-mono-num w-20 rounded-md border border-zinc-300 bg-white px-2 py-1 text-right text-sm text-zinc-900"
            />
          </label>
          <input
            type="text"
            maxLength={200}
            placeholder="原因（可不填）"
            aria-label="原因"
            value={note}
            onChange={(e) => setNote(e.target.value)}
            className="w-full rounded-md border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-900"
          />
          <div className="flex justify-end gap-2">
            <button type="button" disabled={busy} onClick={() => setEditing(false)} className={smallButton}>
              取消
            </button>
            <button
              type="submit"
              disabled={busy}
              className="cursor-pointer rounded-md bg-zinc-900 px-2.5 py-0.5 text-xs font-medium text-white transition hover:bg-zinc-700 disabled:opacity-50"
            >
              儲存
            </button>
          </div>
        </form>
      )}
      {err && <p className="mt-2 text-xs text-rose-600">{err}</p>}

      <div className="mt-3 grid grid-cols-3 gap-2 border-t border-zinc-100 pt-3 text-center">
        <div>
          <div className="font-mono-num text-xl font-semibold text-zinc-900">{state.counts_today.in}</div>
          <div className="text-xs text-zinc-500">今日進場</div>
        </div>
        <div>
          <div className="font-mono-num text-xl font-semibold text-zinc-900">{state.counts_today.out}</div>
          <div className="text-xs text-zinc-500">今日離場</div>
        </div>
        <a href="#events/zone" className="rounded-lg py-0.5 transition hover:bg-rose-50">
          <div className="font-mono-num text-xl font-semibold text-rose-600">{state.counts_today.intrusions}</div>
          <div className="text-xs text-zinc-500">今日未刷卡</div>
        </a>
      </div>

      {items.length > 0 && (
        <div className="mt-3 border-t border-zinc-100 pt-2">
          <button
            type="button"
            aria-expanded={showHistory}
            onClick={() => setShowHistory((v) => !v)}
            className="flex w-full cursor-pointer items-center justify-between text-xs text-zinc-500 hover:text-zinc-900"
          >
            <span>修正紀錄（{corrections?.total}）</span>
            <span>{showHistory ? "收合" : "展開"}</span>
          </button>
          {showHistory && (
            <ul className="mt-2 max-h-60 space-y-1.5 overflow-y-auto">
              {items.map((c) => (
                <li key={c.id} className="flex items-start justify-between gap-2 text-xs">
                  <div className={`min-w-0 ${c.undone_at ? "text-zinc-400 line-through" : "text-zinc-700"}`}>
                    <div className="font-mono-num">
                      {c.before} → {c.count}（{c.count - c.before >= 0 ? "+" : ""}
                      {c.count - c.before}）
                    </div>
                    <div className="font-mono-num text-[11px] text-zinc-500">{formatTime(c.at)}</div>
                    {c.note && <div className="break-words text-[11px]">{c.note}</div>}
                  </div>
                  {c.undone_at ? (
                    <span className="shrink-0 text-[11px] text-zinc-400">已復原</span>
                  ) : (
                    c.id === latest?.id && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => run(() => api.undoOccupancyCorrection(c.id))}
                        className={`shrink-0 ${smallButton}`}
                      >
                        復原
                      </button>
                    )
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
