// 外框與頁籤切換。頁面不多，用網址的 #hash 切換就好，不另外裝路由套件
import { useEffect, useState } from "react";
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
  const [tab, setTab] = useState<TabId>(currentTab);

  // 使用者按瀏覽器上一頁／下一頁時同步頁籤
  useEffect(() => {
    const onHash = () => setTab(currentTab());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  return (
    <div className="min-h-screen">
      <header className="bg-slate-900 text-white">
        <div className="mx-auto flex max-w-7xl items-center gap-6 px-4 py-3">
          <h1 className="text-lg font-bold">MOLi 行為偵測</h1>
          <nav className="flex gap-1">
            {TABS.map((t) => (
              <a
                key={t.id}
                href={`#${t.id}`}
                className={`rounded px-3 py-1.5 text-sm ${
                  tab === t.id ? "bg-white text-slate-900" : "text-slate-300 hover:bg-slate-700"
                }`}
              >
                {t.label}
              </a>
            ))}
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-7xl p-4">
        {tab === "live" && <LivePage />}
        {tab === "events" && <EventsPage />}
        {tab === "settings" && <SettingsPage />}
      </main>
    </div>
  );
}
