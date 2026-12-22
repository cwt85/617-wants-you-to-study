// 外框、登入判斷與頁籤切換
import { useEffect, useState } from "react";
import { api, UNAUTHORIZED_EVENT } from "./api";
import { IconActivity, IconLogOut, IconSettings, IconUsers, IconVideo } from "./components/Icons";
import LoginPage from "./pages/LoginPage";
import LivePage from "./pages/LivePage";
import EventsPage from "./pages/EventsPage";
import SettingsPage from "./pages/SettingsPage";
import PeoplePage from "./pages/PeoplePage";

const TABS = [
  { id: "live", label: "即時畫面", shortLabel: "即時", icon: IconVideo },
  { id: "events", label: "事件紀錄", shortLabel: "事件", icon: IconActivity },
  { id: "people", label: "人員", shortLabel: "人員", icon: IconUsers },
  { id: "settings", label: "設定", shortLabel: "設定", icon: IconSettings },
] as const;

type TabId = (typeof TABS)[number]["id"];

function parseHash(): { tab: TabId; sub?: string } {
  const raw = window.location.hash.replace(/^#/, "");
  const [base, sub] = raw.split("/");
  const match = TABS.find((t) => t.id === base)?.id ?? "live";
  return { tab: match, sub };
}

export default function App() {
  const [authed, setAuthed] = useState<boolean | null>(null);
  const [route, setRoute] = useState(parseHash);

  useEffect(() => {
    api
      .session()
      .then((s) => setAuthed(s.authenticated))
      .catch(() => setAuthed(false));
    const onUnauthorized = () => setAuthed(false);
    window.addEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
    return () => window.removeEventListener(UNAUTHORIZED_EVENT, onUnauthorized);
  }, []);

  useEffect(() => {
    const onHash = () => setRoute(parseHash());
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
    <div className="min-h-dvh pt-14 pb-20 sm:pb-8">
      <header className="fixed inset-x-0 top-0 z-40 h-14 border-b border-zinc-200 bg-white/95 backdrop-blur">
        <div className="mx-auto flex h-full max-w-7xl items-center justify-between gap-4 px-4 sm:px-5">
          <a href="#live" className="text-base font-semibold tracking-tight text-zinc-900">
            MOLi monitor
          </a>

          <nav className="hidden items-center gap-1 rounded-lg bg-zinc-100 p-1 sm:flex">
            {TABS.map((t) => {
              const Icon = t.icon;
              const active = route.tab === t.id;
              return (
                <a
                  key={t.id}
                  href={`#${t.id}`}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition ${
                    active ? "bg-white text-zinc-900 shadow-xs" : "text-zinc-600 hover:text-zinc-900"
                  }`}
                >
                  <Icon className="h-4 w-4" />
                  {t.label}
                </a>
              );
            })}
          </nav>

          <button
            onClick={logout}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-zinc-200 bg-white px-3 py-1.5 text-xs font-medium text-zinc-600 transition hover:bg-zinc-50 hover:text-zinc-900 sm:text-sm"
          >
            <IconLogOut className="h-3.5 w-3.5" />
            <span>登出</span>
          </button>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-3 py-4 sm:px-5 sm:py-5">
        {route.tab === "live" && <LivePage />}
        {route.tab === "events" && <EventsPage initialKind={route.sub === "zone" || route.sub === "passages" ? route.sub : "behavior"} />}
        {route.tab === "people" && <PeoplePage />}
        {route.tab === "settings" && <SettingsPage />}
      </main>

      {/* 手機底部導覽 */}
      <nav className="fixed inset-x-0 bottom-0 z-40 grid grid-cols-4 border-t border-zinc-200 bg-white pb-[env(safe-area-inset-bottom)] sm:hidden">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = route.tab === t.id;
          return (
            <a
              key={t.id}
              href={`#${t.id}`}
              className={`flex flex-col items-center justify-center gap-0.5 py-2 text-[11px] font-medium transition ${
                active ? "text-zinc-900" : "text-zinc-400"
              }`}
            >
              <Icon className="h-5 w-5" />
              <span>{t.shortLabel}</span>
            </a>
          );
        })}
      </nav>
    </div>
  );
}
