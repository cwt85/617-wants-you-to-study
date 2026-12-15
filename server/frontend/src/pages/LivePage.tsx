// 即時畫面：後端已經把框、編號、行為秒數畫在影像上（MJPEG），旁邊再用文字列出中文行為名稱
import { useState } from "react";
import { api, formatDuration, type BehaviorCode } from "../api";
import { usePolling } from "../usePolling";

function Badge({ ok, label }: { ok: boolean | null; label: string }) {
  const color =
    ok === null ? "bg-slate-100 text-slate-500 ring-slate-200" : ok ? "bg-emerald-50 text-emerald-700 ring-emerald-200" : "bg-rose-50 text-rose-700 ring-rose-200";
  return <span className={`rounded-full px-2.5 py-0.5 text-xs ring-1 ring-inset ${color}`}>{label}</span>;
}

// 串流斷掉（例如伺服器重新啟動）時，過幾秒換一個網址重連
function LiveStream() {
  const [src, setSrc] = useState(() => `/api/stream.mjpg?t=${Date.now()}`);
  const [broken, setBroken] = useState(false);
  const retry = () => {
    setBroken(true);
    setTimeout(() => {
      setBroken(false);
      setSrc(`/api/stream.mjpg?t=${Date.now()}`);
    }, 3000);
  };
  return (
    <section className="relative overflow-hidden rounded-xl bg-black shadow">
      {/* 瀏覽器原生支援 multipart MJPEG，直接用 <img> 就能播放 */}
      <div className="absolute inset-0 flex items-center justify-center text-sm text-slate-500">等待畫面…</div>
      <img src={src} onError={retry} alt="即時標註畫面" className="relative mx-auto block aspect-[4/3] max-h-[75vh] w-full object-contain" />
      {broken && (
        <div className="absolute inset-0 flex items-center justify-center text-sm text-slate-300">串流中斷，重新連線中…</div>
      )}
    </section>
  );
}

export default function LivePage() {
  const { data: state, error } = usePolling(api.state, 1000);

  return (
    <div className="grid gap-3 sm:gap-4 lg:grid-cols-[1fr_320px]">
      <div className="space-y-3">
        <LiveStream />
        {/* 狀態列：手機上放在畫面正下方，一眼看完 */}
        <div className="flex flex-wrap items-center gap-1.5 rounded-xl bg-white px-3 py-2.5 shadow-sm">
          {error && <span className="text-sm text-rose-600">連不上後端：{error}</span>}
          {state && (
            <>
              <Badge ok={state.running} label={state.running ? "分析中" : "已停止"} />
              <Badge ok={state.source_connected} label={state.source_type === "mjpeg" ? "樹莓派" : state.source_type} />
              <Badge ok={state.vlm_enabled} label="多模態" />
              <Badge ok={state.telegram_enabled} label="Telegram" />
              <span className="ml-auto text-xs text-slate-500">{state.fps.toFixed(1)} 張／秒</span>
            </>
          )}
          {state?.error && <p className="w-full break-all text-sm text-rose-600">{state.error}</p>}
        </div>
      </div>

      <aside className="space-y-3 sm:space-y-4">
        {state?.zone_enabled && (
          <div className="rounded-xl bg-white p-4 shadow-sm">
            <div className="mb-3 flex items-baseline justify-between">
              <h2 className="font-semibold">場域人數</h2>
              <span className={`text-4xl font-bold ${state.occupancy < 0 ? "text-rose-600" : ""}`}>{state.occupancy}</span>
            </div>
            <div className="grid grid-cols-3 border-t border-slate-100 pt-3 text-center">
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

        <div className="rounded-xl bg-white p-4 shadow-sm">
          <h2 className="mb-2 font-semibold">畫面中的人（{state?.people.length ?? 0}）</h2>
          {state && state.people.length === 0 && <p className="text-sm text-slate-400">目前沒有偵測到人</p>}
          <ul className="grid gap-2 text-sm sm:grid-cols-2 lg:grid-cols-1">
            {state?.people.map((p) => {
              const entries = Object.entries(p.behaviors) as [BehaviorCode, number][];
              return (
                <li key={p.number} className="rounded-lg border border-slate-200 p-2.5">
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
