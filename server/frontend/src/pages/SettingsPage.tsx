// 設定頁：修改後送 PUT /api/config，後端寫回 config.yaml 並立即套用
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, type AppConfig } from "../api";

const BEHAVIOR_FIELDS: [string, string][] = [
  ["B1_phone", "B1 滑手機"],
  ["B2_sleep", "B2 趴睡"],
  ["B3_lying", "B3 躺臥"],
  ["B4_gamepad", "B4 拿搖桿"],
  ["B5_idle_at_computer", "B5 在電腦前但沒在用"],
  ["B6_computer_game", "B6 用電腦打遊戲"],
];

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-xl bg-white p-4 shadow-sm">
      <h2 className="mb-3 font-semibold">{title}</h2>
      <div className="space-y-3">{children}</div>
    </section>
  );
}

function NumberField({ label, value, onChange, unit, step = 1 }: {
  label: string; value: number | null; onChange: (v: number | null) => void; unit?: string; step?: number;
}) {
  return (
    <label className="flex items-center gap-2 text-sm">
      <span className="w-28 shrink-0 sm:w-44">{label}</span>
      <input
        type="number"
        min={0}
        step={step}
        value={value ?? ""}
        placeholder="停用"
        onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
        className="w-24 rounded-lg border border-slate-300 px-2 py-1.5 sm:w-28"
      />
      {unit && <span className="text-slate-500">{unit}</span>}
    </label>
  );
}

function Toggle({ label, value, onChange }: { label: string; value: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex items-center gap-2 py-1 text-sm">
      <input type="checkbox" className="h-4 w-4" checked={value} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}

export default function SettingsPage() {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    api.config().then(setCfg).catch((e) => setMessage({ ok: false, text: e.message }));
  }, []);

  if (!cfg) return <p className="text-slate-500">{message?.text ?? "載入中…"}</p>;

  // 以「路徑」更新巢狀設定，例如 set(["behaviors", "B1_phone"], 15)
  const set = (path: string[], value: unknown) => {
    setCfg((prev) => {
      const next = structuredClone(prev!);
      let node = next;
      path.slice(0, -1).forEach((k) => (node = node[k] ??= {}));
      node[path[path.length - 1]] = value;
      return next;
    });
  };

  const save = async () => {
    setSaving(true);
    setMessage(null);
    try {
      // 只送網頁可以改的區塊
      const { data_dir: _d, web: _w, ...patch } = cfg;
      void _d;
      void _w;
      setCfg(await api.saveConfig(patch));
      setMessage({ ok: true, text: "已儲存並套用" });
    } catch (e) {
      setMessage({ ok: false, text: (e as Error).message });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="行為門檻（持續多久才警報；留空 = 停用）">
          {BEHAVIOR_FIELDS.map(([key, label]) => (
            <NumberField key={key} label={label} unit="秒" value={cfg.behaviors?.[key] ?? null} onChange={(v) => set(["behaviors", key], v)} />
          ))}
        </Section>

        <Section title="分析與警報">
          <NumberField label="目標分析張數" unit="張／秒" step={0.5} value={cfg.analysis?.fps} onChange={(v) => set(["analysis", "fps"], v)} />
          <NumberField label="行為中斷容忍" unit="秒" step={0.5} value={cfg.analysis?.grace_seconds} onChange={(v) => set(["analysis", "grace_seconds"], v)} />
          <NumberField label="追蹤跟丟容忍" unit="秒" step={0.5} value={cfg.analysis?.track_lost_seconds} onChange={(v) => set(["analysis", "track_lost_seconds"], v)} />
          <NumberField label="未停止時重複提醒" unit="分鐘" value={cfg.alerts?.repeat_minutes} onChange={(v) => set(["alerts", "repeat_minutes"], v)} />
          <Toggle label="啟用 Telegram 通知（金鑰在 .env）" value={!!cfg.alerts?.telegram?.enabled} onChange={(v) => set(["alerts", "telegram", "enabled"], v)} />
        </Section>

        <Section title="多模態模型">
          <Toggle label="啟用（B5、B6 與警報描述需要）" value={!!cfg.vlm?.enabled} onChange={(v) => set(["vlm", "enabled"], v)} />
          <NumberField label="送出間隔" unit="秒" value={cfg.vlm?.interval_seconds} onChange={(v) => set(["vlm", "interval_seconds"], v)} />
          <label className="flex items-center gap-2 text-sm">
            <span className="w-28 shrink-0 sm:w-44">API 網址</span>
            <input value={cfg.vlm?.base_url ?? ""} onChange={(e) => set(["vlm", "base_url"], e.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-2 py-1.5" />
          </label>
          <label className="flex items-center gap-2 text-sm">
            <span className="w-28 shrink-0 sm:w-44">模型名稱</span>
            <input value={cfg.vlm?.model ?? ""} onChange={(e) => set(["vlm", "model"], e.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-2 py-1.5" />
          </label>
        </Section>

        <Section title="影像來源（修改後會重新啟動分析）">
          <label className="flex items-center gap-2 text-sm">
            <span className="w-28 shrink-0 sm:w-44">類型</span>
            <select value={cfg.source?.type} onChange={(e) => set(["source", "type"], e.target.value)} className="rounded-lg border border-slate-300 px-2 py-1.5">
              <option value="video">影片檔</option>
              <option value="webcam">Webcam</option>
              <option value="mjpeg">樹莓派串流</option>
            </select>
          </label>
          {cfg.source?.type === "video" && (
            <label className="flex items-center gap-2 text-sm">
              <span className="w-28 shrink-0 sm:w-44">影片路徑</span>
              <input value={cfg.source?.path ?? ""} onChange={(e) => set(["source", "path"], e.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-2 py-1.5" />
            </label>
          )}
          {cfg.source?.type === "webcam" && (
            <NumberField label="裝置編號" value={cfg.source?.device} onChange={(v) => set(["source", "device"], v ?? 0)} />
          )}
          {cfg.source?.type === "mjpeg" && (
            <label className="flex items-center gap-2 text-sm">
              <span className="w-28 shrink-0 sm:w-44">串流網址</span>
              <input value={cfg.source?.url ?? ""} onChange={(e) => set(["source", "url"], e.target.value)} className="min-w-0 flex-1 rounded-lg border border-slate-300 px-2 py-1.5" />
            </label>
          )}
        </Section>
      </div>

      <Section title="入口區（在畫面上依序點出多邊形的頂點）">
        <ZoneEditor points={cfg.zones?.entrance ?? []} onChange={(pts) => set(["zones", "entrance"], pts)} />
        <Toggle label="進場沒有刷卡紀錄時發 Telegram 警報" value={!!cfg.zones?.intrusion_alert} onChange={(v) => set(["zones", "intrusion_alert"], v)} />
      </Section>

      <Section title="人臉代號">
        <p className="text-sm text-slate-500">人臉自動歸人屬於第二階段，完成後可在這裡幫代號取名或刪除。</p>
      </Section>

      <div className="sticky bottom-11 flex items-center gap-3 border-t border-slate-200 bg-slate-100 py-3 sm:bottom-0">
        <button onClick={save} disabled={saving} className="rounded-lg bg-slate-900 px-5 py-2 text-white disabled:opacity-50">
          {saving ? "儲存中…" : "儲存"}
        </button>
        {message && <span className={message.ok ? "text-emerald-700" : "text-rose-600"}>{message.text}</span>}
      </div>
    </div>
  );
}

// 入口區編輯器：在目前畫面上點擊加入頂點，座標存成 0~1 的比例
function ZoneEditor({ points, onChange }: { points: number[][]; onChange: (pts: number[][]) => void }) {
  const imgRef = useRef<HTMLImageElement>(null);
  // 加上時間參數避免瀏覽器快取舊畫面
  const [src, setSrc] = useState(() => `/api/snapshot.jpg?t=${Date.now()}`);
  const [failed, setFailed] = useState(false);

  const onClick = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = imgRef.current!.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width;
    const y = (e.clientY - rect.top) / rect.height;
    onChange([...points, [Number(x.toFixed(4)), Number(y.toFixed(4))]]);
  };

  return (
    <div className="space-y-2">
      <div className="relative inline-block cursor-crosshair select-none" onClick={onClick}>
        {failed ? (
          <div className="flex h-60 w-full max-w-96 items-center justify-center bg-slate-200 text-sm text-slate-500">還沒有畫面（分析尚未開始）</div>
        ) : (
          <img ref={imgRef} src={src} onError={() => setFailed(true)} alt="目前畫面" className="block max-h-[60vh] max-w-full" draggable={false} />
        )}
        {/* 用 SVG 疊在影像上畫多邊形；viewBox 0~1 對應比例座標 */}
        <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
          {points.length >= 3 && (
            <polygon points={points.map((p) => p.join(",")).join(" ")} fill="rgba(255,180,0,0.25)" stroke="orange" strokeWidth={0.004} />
          )}
          {points.length > 0 && points.length < 3 && (
            <polyline points={points.map((p) => p.join(",")).join(" ")} fill="none" stroke="orange" strokeWidth={0.004} />
          )}
        </svg>
        {points.map(([x, y], i) => (
          <span key={i} className="pointer-events-none absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-orange-500" style={{ left: `${x * 100}%`, top: `${y * 100}%` }} />
        ))}
      </div>
      <div className="flex flex-wrap gap-2 text-sm">
        <button onClick={() => onChange(points.slice(0, -1))} className="rounded-lg bg-white px-3 py-1.5 shadow-sm">復原一點</button>
        <button onClick={() => onChange([])} className="rounded-lg bg-white px-3 py-1.5 shadow-sm">清除（停用進出計數）</button>
        <button onClick={() => { setFailed(false); setSrc(`/api/snapshot.jpg?t=${Date.now()}`); }} className="rounded-lg bg-white px-3 py-1.5 shadow-sm">重新擷取畫面</button>
        <span className="w-full text-slate-500 sm:w-auto sm:self-center">
          {points.length === 0 ? "未設定" : points.length < 3 ? `已點 ${points.length} 點，至少需要 3 點` : `${points.length} 個頂點`}
        </span>
      </div>
    </div>
  );
}
