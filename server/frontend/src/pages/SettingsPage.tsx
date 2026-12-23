// 設定頁：修改後寫回 config.yaml 並立即套用
import { useEffect, useRef, useState, type ReactNode } from "react";
import { api, type AppConfig } from "../api";
import TelegramGroups from "../components/TelegramGroups";
import { IconCheck, IconChevronRight, IconRefresh, IconTrash, IconUndo } from "../components/Icons";

function Section({ title, subtitle, children }: { title: string; subtitle?: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-zinc-200 bg-white p-4 shadow-xs">
      <div className="mb-3 border-b border-zinc-100 pb-2.5">
        <h2 className="text-sm font-semibold text-zinc-900">{title}</h2>
        {subtitle && <p className="mt-0.5 text-xs text-zinc-500">{subtitle}</p>}
      </div>
      <div className="space-y-2.5">{children}</div>
    </section>
  );
}

function NumberField({
  label,
  value,
  onChange,
  unit,
  step = 1,
}: {
  label: string;
  value: number | null | undefined;
  onChange: (v: number | null) => void;
  unit?: string;
  step?: number;
}) {
  return (
    <label className="flex items-center justify-between gap-3 text-sm">
      <span className="text-zinc-700">{label}</span>
      <div className="flex items-center gap-2">
        <input
          type="number"
          min={0}
          step={step}
          value={value ?? ""}
          placeholder="停用"
          onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
          className="font-mono-num w-24 rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-right text-sm text-zinc-900 placeholder-zinc-400 outline-none focus:border-zinc-900"
        />
        {unit && <span className="w-10 text-xs text-zinc-500">{unit}</span>}
      </div>
    </label>
  );
}

function TextField({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
}) {
  return (
    <label className="block space-y-1 text-sm">
      <span className="block text-xs text-zinc-500">{label}</span>
      <input
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
        className="font-mono-num w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-900 placeholder-zinc-400 outline-none focus:border-zinc-900"
      />
    </label>
  );
}

function SwitchRow({
  label,
  hint,
  value,
  onChange,
}: {
  label: string;
  hint?: string;
  value: boolean;
  onChange: (v: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-3 py-1">
      <div className="min-w-0">
        <div className="text-sm text-zinc-800">{label}</div>
        {hint && <div className="text-xs text-zinc-500">{hint}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={value}
        onClick={() => onChange(!value)}
        className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full transition ${
          value ? "bg-zinc-900" : "bg-zinc-300"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition ${
            value ? "translate-x-4.5" : "translate-x-1"
          }`}
        />
      </button>
    </div>
  );
}

export default function SettingsPage() {
  const [cfg, setCfg] = useState<AppConfig | null>(null);
  const [savedSnapshot, setSavedSnapshot] = useState("");
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    api
      .config()
      .then((c) => {
        setCfg(c);
        setSavedSnapshot(JSON.stringify(c));
      })
      .catch((e) => setMessage({ ok: false, text: e.message }));
  }, []);

  if (!cfg) {
    return <p className="p-4 text-sm text-zinc-500">{message?.text ?? "載入中…"}</p>;
  }

  const dirty = JSON.stringify(cfg) !== savedSnapshot;

  const set = (path: string[], value: unknown) => {
    setCfg((prev) => {
      const next = structuredClone(prev!);
      let node = next;
      path.slice(0, -1).forEach((k) => (node = node[k] ??= {}));
      node[path[path.length - 1]] = value;
      return next;
    });
  };

  const resetUnsaved = () => {
    if (!savedSnapshot) return;
    setCfg(JSON.parse(savedSnapshot));
    setMessage(null);
  };

  const save = async () => {
    setSaving(true);
    setMessage(null);
    try {
      const { data_dir: _d, web: _w, ...patch } = cfg;
      void _d;
      void _w;
      const updated = await api.saveConfig(patch);
      setCfg(updated);
      setSavedSnapshot(JSON.stringify(updated));
      setMessage({ ok: true, text: "已儲存並套用" });
    } catch (e) {
      setMessage({ ok: false, text: (e as Error).message });
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="space-y-4 pb-20">
      <h1 className="text-base font-semibold text-zinc-900">設定</h1>

      <div className="grid gap-4 lg:grid-cols-2">
        <Section title="行為偵測" subtitle="多模態白名單排除（讀書／用電腦、走動與看不清以外皆視為沒在讀書）">
          <NumberField
            label="沒在讀書門檻"
            unit="秒"
            value={cfg.behaviors?.B0_slacking ?? null}
            onChange={(v) => set(["behaviors", "B0_slacking"], v)}
          />
          <NumberField
            label="行為中斷容忍"
            unit="秒"
            step={0.5}
            value={cfg.analysis?.grace_seconds}
            onChange={(v) => set(["analysis", "grace_seconds"], v)}
          />
          <NumberField
            label="追蹤跟丟容忍"
            unit="秒"
            step={0.5}
            value={cfg.analysis?.track_lost_seconds}
            onChange={(v) => set(["analysis", "track_lost_seconds"], v)}
          />
          <NumberField
            label="目標分析張數"
            unit="張／秒"
            step={0.5}
            value={cfg.analysis?.fps}
            onChange={(v) => set(["analysis", "fps"], v)}
          />
          <NumberField
            label="關燈亮度，低於此值只計進出（0＝停用）"
            value={cfg.analysis?.min_brightness ?? 0}
            onChange={(v) => set(["analysis", "min_brightness"], v ?? 0)}
          />
        </Section>

        <Section title="警報與冷卻" subtitle="避免同一人短時間內重複洗版，持續未停自動升級累計提醒">
          <NumberField
            label="同人警報冷卻"
            unit="秒"
            value={cfg.alerts?.cooldown_seconds ?? null}
            onChange={(v) => set(["alerts", "cooldown_seconds"], v ?? 0)}
          />
          <NumberField
            label="第二階段累計門檻"
            unit="秒"
            value={cfg.alerts?.stage2_seconds ?? null}
            onChange={(v) => set(["alerts", "stage2_seconds"], v)}
          />
          <NumberField
            label="後續重複提醒"
            unit="分鐘"
            value={cfg.alerts?.repeat_minutes}
            onChange={(v) => set(["alerts", "repeat_minutes"], v)}
          />
          <div className="border-t border-zinc-100 pt-2">
            <SwitchRow
              label="啟用 Telegram 通知"
              hint="Token 設在伺服器 .env"
              value={!!cfg.alerts?.telegram?.enabled}
              onChange={(v) => set(["alerts", "telegram", "enabled"], v)}
            />
          </div>
          <TelegramGroups />
        </Section>

        <Section title="排程與休息時段" subtitle="只在指定時段啟用摸魚警報與多模態，進出與未刷卡維持 24 小時">
          <SwitchRow
            label="啟用時段排程"
            hint="關閉時為 24 小時監控摸魚"
            value={!!cfg.schedule?.enabled}
            onChange={(v) => set(["schedule", "enabled"], v)}
          />
          {cfg.schedule?.enabled && (
            <div className="space-y-3 border-t border-zinc-100 pt-3">
              <div className="space-y-1">
                <span className="block text-xs text-zinc-500">啟用星期</span>
                <div className="flex flex-wrap gap-1.5">
                  {[
                    [1, "一"],
                    [2, "二"],
                    [3, "三"],
                    [4, "四"],
                    [5, "五"],
                    [6, "六"],
                    [7, "日"],
                  ].map(([day, label]) => {
                    const days: number[] = cfg.schedule?.days ?? [1, 2, 3, 4, 5];
                    const active = days.includes(day as number);
                    return (
                      <button
                        key={day}
                        type="button"
                        onClick={() => {
                          const next = active
                            ? days.filter((d) => d !== day)
                            : [...days, day as number].sort((a, b) => a - b);
                          set(["schedule", "days"], next);
                        }}
                        className={`cursor-pointer rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                          active
                            ? "border-zinc-900 bg-zinc-900 text-white"
                            : "border-zinc-200 bg-white text-zinc-600 hover:bg-zinc-50"
                        }`}
                      >
                        週{label}
                      </button>
                    );
                  })}
                </div>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <label className="block space-y-1 text-xs text-zinc-500">
                  <span>開始時間</span>
                  <input
                    type="time"
                    value={cfg.schedule?.start ?? "09:00"}
                    onChange={(e) => set(["schedule", "start"], e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 outline-none focus:border-zinc-900"
                  />
                </label>
                <label className="block space-y-1 text-xs text-zinc-500">
                  <span>結束時間</span>
                  <input
                    type="time"
                    value={cfg.schedule?.end ?? "22:00"}
                    onChange={(e) => set(["schedule", "end"], e.target.value)}
                    className="w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 outline-none focus:border-zinc-900"
                  />
                </label>
              </div>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs text-zinc-500">休息時段（暫停摸魚警報）</span>
                  <button
                    type="button"
                    onClick={() => {
                      const list = [...(cfg.schedule?.breaks ?? []), { start: "12:00", end: "13:30" }];
                      set(["schedule", "breaks"], list);
                    }}
                    className="cursor-pointer rounded-md border border-zinc-200 bg-white px-2 py-0.5 text-xs text-zinc-700 hover:bg-zinc-50"
                  >
                    + 新增休息
                  </button>
                </div>
                {(cfg.schedule?.breaks ?? []).map((b: { start: string; end: string }, idx: number) => (
                  <div key={idx} className="flex items-center gap-1.5">
                    <input
                      type="time"
                      value={b.start}
                      onChange={(e) => {
                        const list = [...(cfg.schedule?.breaks ?? [])];
                        list[idx] = { ...b, start: e.target.value };
                        set(["schedule", "breaks"], list);
                      }}
                      className="flex-1 rounded-lg border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-900 outline-none focus:border-zinc-900"
                    />
                    <span className="text-xs text-zinc-400">～</span>
                    <input
                      type="time"
                      value={b.end}
                      onChange={(e) => {
                        const list = [...(cfg.schedule?.breaks ?? [])];
                        list[idx] = { ...b, end: e.target.value };
                        set(["schedule", "breaks"], list);
                      }}
                      className="flex-1 rounded-lg border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-900 outline-none focus:border-zinc-900"
                    />
                    <button
                      type="button"
                      onClick={() => {
                        const list = (cfg.schedule?.breaks ?? []).filter((_: unknown, i: number) => i !== idx);
                        set(["schedule", "breaks"], list);
                      }}
                      className="cursor-pointer rounded-md border border-zinc-200 px-2 py-1 text-xs text-zinc-500 hover:bg-rose-50 hover:text-rose-600"
                    >
                      刪除
                    </button>
                  </div>
                ))}
              </div>
            </div>
          )}
        </Section>

        <Section title="多模態模型">
          <SwitchRow
            label="啟用多模態模型"
            hint="用於確認行為與產生警報描述"
            value={!!cfg.vlm?.enabled}
            onChange={(v) => set(["vlm", "enabled"], v)}
          />
          <NumberField label="送出間隔" unit="秒" value={cfg.vlm?.interval_seconds} onChange={(v) => set(["vlm", "interval_seconds"], v)} />
          <TextField label="API 網址" value={cfg.vlm?.base_url ?? ""} onChange={(v) => set(["vlm", "base_url"], v)} />
          <TextField label="模型名稱" value={cfg.vlm?.model ?? ""} onChange={(v) => set(["vlm", "model"], v)} />
        </Section>

        <Section title="資料保留與自動清理" subtitle="每天自動清理過期截圖與事件；設為 0 或留空代表永久保留（不影響人員人臉樣本）">
          <NumberField
            label="截圖保留天數"
            unit="天"
            value={cfg.retention?.snapshot_days ?? null}
            onChange={(v) => set(["retention", "snapshot_days"], v === null ? null : Math.round(v))}
          />
          <NumberField
            label="事件紀錄保留天數"
            unit="天"
            value={cfg.retention?.event_days ?? null}
            onChange={(v) => set(["retention", "event_days"], v === null ? null : Math.round(v))}
          />
        </Section>

        <Section title="影像來源與人臉歸人" subtitle="變更影像來源後會重新啟動分析">
          <label className="block space-y-1 text-sm">
            <span className="block text-xs text-zinc-500">來源類型</span>
            <select
              value={cfg.source?.type}
              onChange={(e) => set(["source", "type"], e.target.value)}
              className="w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 outline-none focus:border-zinc-900"
            >
              <option value="mjpeg">樹莓派串流</option>
              <option value="video">影片檔</option>
              <option value="webcam">Webcam</option>
            </select>
          </label>

          {cfg.source?.type === "video" && (
            <TextField label="影片路徑" value={cfg.source?.path ?? ""} onChange={(v) => set(["source", "path"], v)} />
          )}
          {cfg.source?.type === "webcam" && (
            <NumberField label="裝置編號" value={cfg.source?.device} onChange={(v) => set(["source", "device"], v ?? 0)} />
          )}
          {cfg.source?.type === "mjpeg" && (
            <TextField label="串流網址" value={cfg.source?.url ?? ""} onChange={(v) => set(["source", "url"], v)} />
          )}

          <div className="border-t border-zinc-100 pt-2">
            <SwitchRow
              label="啟用人臉自動歸人"
              value={!!cfg.faces?.enabled}
              onChange={(v) => set(["faces", "enabled"], v)}
            />
          </div>

          <a
            href="#people"
            className="flex items-center justify-between rounded-lg border border-zinc-200 bg-zinc-50 px-3 py-2 text-xs font-medium text-zinc-700 hover:bg-zinc-100"
          >
            <span>前往「人員」頁管理代號、改名或合併</span>
            <IconChevronRight className="h-4 w-4 text-zinc-400" />
          </a>
        </Section>
      </div>

      <Section title="入口區" subtitle="框住開門時門板會出現的那面牆，門開著時在旁邊出現算進場、消失算離場">
        <ZoneEditor points={cfg.zones?.entrance ?? []} onChange={(pts) => set(["zones", "entrance"], pts)} />
        <div className="grid gap-3 border-t border-zinc-100 pt-3 sm:grid-cols-2">
          <label className="block space-y-1 text-sm">
            <span className="block text-xs text-zinc-500">刷卡紀錄來源</span>
            <select
              value={cfg.zones?.swipe_source?.type ?? "none"}
              onChange={(e) => set(["zones", "swipe_source", "type"], e.target.value)}
              className="w-full rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-sm text-zinc-900 outline-none focus:border-zinc-900"
            >
              <option value="none">未串接（每次進場皆標無刷卡）</option>
              <option value="door_api">門禁系統</option>
              <option value="file">本機模擬檔</option>
            </select>
          </label>
          <NumberField
            label="進場等待刷卡秒數"
            unit="秒"
            value={cfg.zones?.swipe_window_after_seconds}
            onChange={(v) => set(["zones", "swipe_window_after_seconds"], v ?? 10)}
          />
        </div>
        {cfg.zones?.swipe_source?.type === "door_api" && (
          <TextField
            label="門禁網址（帳號設在 .env 的 DOOR_MONITOR_USERNAME 與 DOOR_MONITOR_SECRET）"
            value={cfg.door_api?.base_url ?? ""}
            onChange={(v) => set(["door_api", "base_url"], v)}
            placeholder="http://<door>:<port>"
          />
        )}
        <div className="border-t border-zinc-100 pt-2">
          <SwitchRow
            label="進場沒有刷卡紀錄時發 Telegram 警報（自動抽 2 張清晰圖）"
            value={!!cfg.zones?.intrusion_alert}
            onChange={(v) => set(["zones", "intrusion_alert"], v)}
          />
          <SwitchRow
            label="回報鏡頭看到的進出方向給門禁（改正門禁猜的方向；需接上門禁系統）"
            value={!!cfg.door_api?.report_direction}
            onChange={(v) => set(["door_api", "report_direction"], v)}
          />
          <SwitchRow
            label="中指手勢實際開門（關閉時只在網頁顯示；需接上門禁系統）"
            value={!!cfg.gesture?.unlock_door}
            onChange={(v) => set(["gesture", "unlock_door"], v)}
          />
        </div>
      </Section>

      <div className="fixed inset-x-0 bottom-14 z-30 border-t border-zinc-200 bg-white/95 px-4 py-3 backdrop-blur sm:bottom-0">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={save}
            disabled={saving || !dirty}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-zinc-900 px-4 py-2 text-sm font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <IconCheck className="h-4 w-4" />
            {saving ? "儲存中…" : "儲存"}
          </button>

          {dirty && (
            <button
              type="button"
              onClick={resetUnsaved}
              className="cursor-pointer rounded-lg border border-zinc-200 bg-white px-3 py-2 text-xs text-zinc-600 hover:bg-zinc-50"
            >
              捨棄變更
            </button>
          )}

          {dirty && !message && <span className="text-xs text-amber-700">尚有未儲存變更</span>}
          {message && (
            <span className={`text-xs font-medium ${message.ok ? "text-emerald-700" : "text-rose-600"}`}>
              {message.text}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

function ZoneEditor({ points, onChange }: { points: number[][]; onChange: (pts: number[][]) => void }) {
  const imgRef = useRef<HTMLImageElement>(null);
  const [src, setSrc] = useState(() => `/api/snapshot.jpg?t=${Date.now()}`);
  const [failed, setFailed] = useState(false);

  const onClick = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const y = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    onChange([...points, [Number(x.toFixed(4)), Number(y.toFixed(4))]]);
  };

  return (
    <div className="space-y-2.5">
      <div
        className="relative inline-block max-w-full cursor-crosshair select-none overflow-hidden rounded-lg border border-zinc-200 bg-zinc-950"
        onClick={onClick}
      >
        {failed ? (
          <div className="flex h-60 w-96 max-w-full items-center justify-center bg-zinc-100 text-xs text-zinc-500">
            還沒有畫面（分析尚未開始）
          </div>
        ) : (
          <img
            ref={imgRef}
            src={src}
            onError={() => setFailed(true)}
            alt="目前畫面"
            className="block max-h-[58vh] max-w-full"
            draggable={false}
          />
        )}

        <svg viewBox="0 0 1 1" preserveAspectRatio="none" className="pointer-events-none absolute inset-0 h-full w-full">
          {points.length >= 3 && (
            <polygon
              points={points.map((p) => p.join(",")).join(" ")}
              fill="rgba(59,130,246,0.22)"
              stroke="#2563eb"
              strokeWidth={0.004}
            />
          )}
          {points.length > 0 && points.length < 3 && (
            <polyline
              points={points.map((p) => p.join(",")).join(" ")}
              fill="none"
              stroke="#2563eb"
              strokeWidth={0.004}
              strokeDasharray="0.01 0.01"
            />
          )}
        </svg>

        {points.map(([x, y], i) => (
          <span
            key={i}
            className="font-mono-num pointer-events-none absolute flex h-5 w-5 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white bg-blue-600 text-[10px] font-bold text-white shadow"
            style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
          >
            {i + 1}
          </span>
        ))}
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <button
          type="button"
          disabled={points.length === 0}
          onClick={() => onChange(points.slice(0, -1))}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-700 hover:bg-zinc-50 disabled:opacity-40"
        >
          <IconUndo className="h-3.5 w-3.5" />
          復原一點
        </button>
        <button
          type="button"
          disabled={points.length === 0}
          onClick={() => onChange([])}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-rose-600 hover:bg-rose-50 disabled:opacity-40"
        >
          <IconTrash className="h-3.5 w-3.5" />
          清除
        </button>
        <button
          type="button"
          onClick={() => {
            setFailed(false);
            setSrc(`/api/snapshot.jpg?t=${Date.now()}`);
          }}
          className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-zinc-200 bg-white px-2.5 py-1.5 text-zinc-700 hover:bg-zinc-50"
        >
          <IconRefresh className="h-3.5 w-3.5" />
          重新擷取畫面
        </button>
        <span className="font-mono-num ml-auto text-zinc-500">
          {points.length === 0 ? "未設定" : points.length < 3 ? `已點 ${points.length} 點，至少需要 3 點` : `${points.length} 個頂點`}
        </span>
      </div>
    </div>
  );
}
