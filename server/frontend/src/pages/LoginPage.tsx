// 登入頁：單一密碼驗證（後端 .env 的 WEB_PASSWORD）
import { useState, type FormEvent } from "react";
import { api } from "../api";
import { IconEye, IconEyeOff } from "../components/Icons";

export default function LoginPage({ onLogin }: { onLogin: () => void }) {
  const [password, setPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await api.login(password);
      onLogin();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex min-h-dvh items-center justify-center bg-zinc-50 px-4">
      <form
        onSubmit={submit}
        className="w-full max-w-xs space-y-4 rounded-xl border border-zinc-200 bg-white p-6 shadow-xs"
      >
        <div>
          <h1 className="text-lg font-semibold text-zinc-900">MOLi monitor</h1>
          <p className="mt-1 text-xs text-zinc-500">請輸入密碼登入</p>
        </div>

        <div className="relative">
          <input
            type={showPw ? "text" : "password"}
            autoFocus
            autoComplete="current-password"
            placeholder="密碼"
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className="w-full rounded-lg border border-zinc-300 bg-white py-2 pl-3 pr-9 text-sm text-zinc-900 placeholder-zinc-400 outline-none transition focus:border-zinc-900"
          />
          <button
            type="button"
            onClick={() => setShowPw((v) => !v)}
            aria-label={showPw ? "隱藏密碼" : "顯示密碼"}
            className="absolute right-2 top-1/2 -translate-y-1/2 cursor-pointer p-1 text-zinc-400 hover:text-zinc-700"
          >
            {showPw ? <IconEyeOff className="h-4 w-4" /> : <IconEye className="h-4 w-4" />}
          </button>
        </div>

        {error && <p className="text-xs text-rose-600">{error}</p>}

        <button
          type="submit"
          disabled={busy || !password}
          className="w-full cursor-pointer rounded-lg bg-zinc-900 py-2 text-sm font-medium text-white transition hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {busy ? "登入中…" : "登入"}
        </button>
      </form>
    </div>
  );
}
