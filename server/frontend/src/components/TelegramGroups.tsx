// Telegram 群組：每個群組各自決定要不要收警報、要不要附照片（點了立即生效）
import { useState } from "react";
import { api, type TelegramGroup } from "../api";
import { usePolling } from "../usePolling";

function Toggle({ on, label, disabled, onClick }: { on: boolean; label: string; disabled?: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
      className={`cursor-pointer rounded-md border px-2 py-1 text-xs disabled:cursor-default disabled:opacity-40 ${
        on ? "border-zinc-900 bg-zinc-900 text-white" : "border-zinc-300 bg-white text-zinc-600 hover:border-zinc-500"
      }`}
    >
      {label}
    </button>
  );
}

export default function TelegramGroups() {
  const [version, setVersion] = useState(0);
  const { data, error } = usePolling(() => api.telegramGroups(), 10000, [version]);
  const [failed, setFailed] = useState<string | null>(null);

  const update = async (g: TelegramGroup, patch: { enabled?: boolean; photos?: boolean }) => {
    setFailed(null);
    try {
      await api.updateTelegramGroup(g.chat_id, patch);
    } catch (e) {
      setFailed((e as Error).message);
    }
    setVersion((v) => v + 1);
  };

  return (
    <div className="space-y-2 border-t border-zinc-100 pt-2">
      <div>
        <div className="text-sm text-zinc-800">群組</div>
        <div className="text-xs text-zinc-500">把 bot 加進群組後會出現在這裡，啟用後才會收到警報</div>
      </div>
      {(error || failed) && <p className="text-xs text-rose-600">{failed ?? error}</p>}
      {data?.items.length === 0 && <p className="text-xs text-zinc-400">還沒有群組</p>}
      {data?.items.map((g) => (
        <div key={g.chat_id} className="flex items-center justify-between gap-2 rounded-lg border border-zinc-200 px-3 py-2">
          <span className="min-w-0 truncate text-sm text-zinc-900">{g.title ?? "未命名群組"}</span>
          <div className="flex shrink-0 gap-1.5">
            <Toggle on={g.enabled} label={g.enabled ? "已啟用" : "待啟用"} onClick={() => update(g, { enabled: !g.enabled })} />
            <Toggle on={g.photos} label="附照片" disabled={!g.enabled} onClick={() => update(g, { photos: !g.photos })} />
          </div>
        </div>
      ))}
    </div>
  );
}
