// 外框、登入判斷與頁籤切換。頁面不多，用網址的 #hash 切換就好，不另外裝路由套件
import { useEffect, useState } from "react";
import { api, UNAUTHORIZED_EVENT } from "./api";
import LoginPage from "./pages/LoginPage";
import LivePage from "./pages/LivePage";
import EventsPage from "./pages/EventsPage";
import SettingsPage from "./pages/SettingsPage";

const TABS = [
  { id: "live", label: "即時畫面" },
  { id: "events", label: "事件紀錄" },
  { id: "settings", label: "設定" },
] as const;
type TabId = (typeof TABS)[number]["id"];

function currentTab(): TabId {
  const hash = window.location.hash.replace("#", "");
  return (TABS.find((t) => t.id === hash)?.id ?? "live") as TabId;
}

export default function App() {
  const [authed, setAuthed] = useState<boolean | null>(null); // null = 確認中
  const [tab, setTab] = useState<TabId>(currentTab);

  useEffect(() => {
    api
      .session()
      .then((s) => setAuthed(s.authenticated))
      .catch(() => setAuthed(false));
    const onUnauthorized = () => setAuthed(false);
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
  }, []);

  // 使用者按瀏覽器上一頁／下一頁時同步頁籤
  useEffect(() => {
    const onHash = () => setTab(currentTab());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  if (authed === null) return null;
  if (!authed) return <LoginPage onLogin={() => setAuthed(true)} />;

  const logout = async () => {
    await api.logout().catch(() => undefined);
    setAuthed(false);
  };

  return (
    <div className="min-h-screen pb-16 sm:pb-0">
      <header className="sticky top-0 z-40 bg-slate-900 text-white shadow">
        <div className="mx-auto flex max-w-7xl items-center gap-4 px-4 py-2.5">
          <h1 className="text-base font-bold tracking-wide sm:text-lg">MOLi 行為偵測</h1>
          <nav className="hidden gap-1 sm:flex">
            {TABS.map((t) => (
              <a
                key={t.id}
                href={`#${t.id}`}
                className={`rounded-md px-3 py-1.5 text-sm transition ${
                  tab === t.id ? "bg-white text-slate-900" : "text-slate-300 hover:bg-slate-700"
                }`}
              >
                {t.label}
              </a>
            ))}
          </nav>
          <button onClick={logout} className="ml-auto rounded-md px-3 py-1.5 text-sm text-slate-300 hover:bg-slate-700">
            登出
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl p-3 sm:p-4">
        {tab === "live" && <LivePage />}
        {tab === "events" && <EventsPage />}
        {tab === "settings" && <SettingsPage />}
      </main>

      {/* 手機：頁籤放在底部，單手好按 */}
      <nav className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-3 border-t border-slate-200 bg-white pb-[env(safe-area-inset-bottom)] sm:hidden">
        {TABS.map((t) => (
          <a
            key={t.id}
            href={`#${t.id}`}
            className={`py-3 text-center text-sm ${tab === t.id ? "font-semibold text-slate-900" : "text-slate-400"}`}
          >
            {t.label}
          </a>
        ))}
      </nav>
    </div>
  );
}
