// 每隔 intervalMs 呼叫一次 fn，回傳最新資料與錯誤；元件卸載時自動停止
import { useEffect, useState } from "react";

export function usePolling<T>(fn: () => Promise<T>, intervalMs: number, deps: unknown[] = []) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true; // 卸載後回來的請求結果直接丟掉，避免更新已卸載的元件
    const tick = async () => {
      try {
        const result = await fn();
        if (alive) {
          setData(result);
          setError(null);
        }
      } catch (e) {
        if (alive) setError((e as Error).message);
      }
    };
    tick();
    const id = setInterval(tick, intervalMs);
    return () => {
      alive = false;
      clearInterval(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  return { data, error };
}
