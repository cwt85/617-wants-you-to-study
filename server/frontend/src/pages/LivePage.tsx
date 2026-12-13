// 即時畫面：後端已經把框、編號、行為秒數畫在影像上（MJPEG），旁邊再用文字列出中文行為名稱
import { api, formatDuration, type BehaviorCode } from "../api";
import { usePolling } from "../usePolling";

function Badge({ ok, label }: { ok: boolean | null; label: string }) {
  const color = ok === null ? "bg-slate-200 text-slate-600" : ok ? "bg-emerald-100 text-emerald-700" : "bg-rose-100 text-rose-700";
  return <span className={`rounded px-2 py-0.5 text-xs ${color}`}>{label}</span>;
}

export default function LivePage() {
  const { data: state, error } = usePolling(api.state, 1000);

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
      <section className="overflow-hidden rounded-lg bg-black shadow">
        {/* 瀏覽器原生支援 multipart MJPEG，直接用 <img> 就能播放 */}
        <img src="/api/stream.mjpg" alt="即時標註畫面" className="mx-auto block max-h-[75vh] w-full object-contain" />
      </section>

      <aside className="space-y-4">
        <div className="rounded-lg bg-white p-4 shadow">
          <h2 className="mb-2 font-semibold">系統狀態</h2>
          {error && <p className="text-sm text-rose-600">連不上後端：{error}</p>}
          {state && (
            <div className="space-y-2 text-sm">
              <div className="flex flex-wrap gap-1">
                <Badge ok={state.running} label={state.running ? "分析中" : "已停止"} />
                <Badge ok={state.source_connected} label={`來源：${state.source_type}`} />
                <Badge ok={state.vlm_enabled} label="多模態" />
                <Badge ok={state.telegram_enabled} label="Telegram" />
              </div>
              <p>分析速度：{state.fps.toFixed(1)} 張／秒</p>
              {state.error && <p className="break-all text-rose-600">{state.error}</p>}
            </div>
          )}
        </div>

        {state?.zone_enabled && (
          <div className="rounded-lg bg-white p-4 shadow">
            <h2 className="mb-2 font-semibold">今日進出</h2>
            <div className="grid grid-cols-3 text-center">
              <div>
                <div className="text-2xl font-bold">{state.counts_today.in}</div>
                <div className="text-xs text-slate-500">進場</div>
              </div>
              <div>
                <div className="text-2xl font-bold">{state.counts_today.out}</div>
                <div className="text-xs text-slate-500">離場</div>
              </div>
              <div>
                <div className="text-2xl font-bold text-rose-600">{state.counts_today.intrusions}</div>
                <div className="text-xs text-slate-500">未刷卡</div>
              </div>
            </div>
          </div>
        )}

        <div className="rounded-lg bg-white p-4 shadow">
          <h2 className="mb-2 font-semibold">畫面中的人（{state?.people.length ?? 0}）</h2>
          <ul className="space-y-2 text-sm">
            {state?.people.map((p) => {
              const entries = Object.entries(p.behaviors) as [BehaviorCode, number][];
              return (
                <li key={p.number} className="rounded border border-slate-200 p-2">
                  <div className="font-semibold">{p.label}</div>
                  {entries.length === 0 ? (
                    <div className="text-slate-400">無異常行為</div>
                  ) : (
                    entries.map(([code, sec]) => {
                      const over = sec >= (state.thresholds[code] ?? Infinity);
                      return (
                        <div key={code} className={over ? "font-medium text-rose-600" : "text-amber-600"}>
                          {code} {state.behavior_names[code]}：{formatDuration(sec)}
                          {state.thresholds[code] !== undefined && ` / ${formatDuration(state.thresholds[code]!)}`}
                        </div>
                      );
                    })
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      </aside>
    </div>
  );
}
