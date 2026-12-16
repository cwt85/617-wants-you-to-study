// 人員：人臉自動歸人結果，支援搜尋、改名、樣本預覽與刪除、以及多選合併與刪除
import { useState } from "react";
import { api, faceImageUrl, formatTime, type FacePerson } from "../api";
import { IconCheck, IconMerge, IconPencil, IconSearch, IconTrash, IconX } from "../components/Icons";
import Lightbox, { type LightboxItem } from "../components/Lightbox";
import { usePolling } from "../usePolling";

export default function PeoplePage() {
  const [version, setVersion] = useState(0);
  const refresh = () => setVersion((v) => v + 1);
  const { data, error } = usePolling(() => api.faces(), 10000, [version]);

  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState<number[]>([]);
  const [target, setTarget] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [lightbox, setLightbox] = useState<{ items: LightboxItem[]; index: number } | null>(null);

  const allPeople = data?.items ?? [];
  const q = query.trim().toLowerCase();
  const people = q
    ? allPeople.filter(
        (p) =>
          p.display.toLowerCase().includes(q) ||
          p.code.toLowerCase().includes(q) ||
          (p.name ?? "").toLowerCase().includes(q),
      )
    : allPeople;

  const chosen = allPeople.filter((p) => selected.includes(p.id));
  const mergeTarget = chosen.find((p) => p.id === target) ?? chosen.find((p) => p.name) ?? chosen[0];

  const toggle = (id: number) =>
    setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));

  const run = async (action: () => Promise<unknown>, done: string) => {
    setBusy(true);
    setNotice(null);
    try {
      await action();
      setNotice({ ok: true, text: done });
      setSelected([]);
      setTarget(null);
      refresh();
    } catch (e) {
      setNotice({ ok: false, text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const merge = () => {
    if (!mergeTarget) return;
    const sources = chosen.filter((p) => p.id !== mergeTarget.id).map((p) => p.id);
    run(() => api.mergeFaces(mergeTarget.id, sources), `已合併到 ${mergeTarget.display}`);
  };

  const removeSelected = () => {
    const names = chosen.map((p) => p.display).join("、");
    if (!window.confirm(`確定刪除 ${names}？臉部照片會一併刪除，事件紀錄改回只顯示編號。`)) return;
    run(() => Promise.all(chosen.map((p) => api.deleteFace(p.id))), `已刪除 ${names}`);
  };

  const openPersonPhotos = (person: FacePerson, startIndex: number) => {
    const items: LightboxItem[] = person.photos.map((ph, idx) => ({
      url: faceImageUrl(ph.image),
      title: `${person.display}（${person.code}）`,
      subtitle: `照片 ${idx + 1} / ${person.photos.length} · 最後出現 ${formatTime(person.last_seen)}`,
    }));
    setLightbox({ items, index: startIndex });
  };

  return (
    <div className="space-y-4 pb-24">
      <div className="flex flex-col gap-3 rounded-xl border border-zinc-200 bg-white p-4 shadow-xs sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base font-semibold text-zinc-900">人員</h1>
            <span className="font-mono-num text-xs text-zinc-500">{allPeople.length} 人</span>
            {data && !data.enabled && (
              <span className="rounded bg-amber-50 px-2 py-0.5 text-xs text-amber-700">目前關閉</span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-zinc-500">
            點擊照片可放大檢查，勾選左上角可合併同一人或刪除誤抓。
          </p>
        </div>

        <div className="relative w-full sm:w-60">
          <IconSearch className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-zinc-400" />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="搜尋名字或代號"
            className="w-full rounded-lg border border-zinc-200 bg-zinc-50 py-1.5 pl-9 pr-3 text-xs text-zinc-900 placeholder-zinc-400 outline-none focus:border-zinc-900 focus:bg-white"
          />
        </div>
      </div>

      {error && <p className="text-sm text-rose-600">讀取失敗：{error}</p>}

      {notice && (
        <div
          className={`flex items-center justify-between rounded-lg border px-3 py-2 text-xs ${
            notice.ok
              ? "border-emerald-200 bg-emerald-50 text-emerald-800"
              : "border-rose-200 bg-rose-50 text-rose-700"
          }`}
        >
          <span>{notice.text}</span>
          <button type="button" onClick={() => setNotice(null)} className="cursor-pointer p-0.5">
            <IconX className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {data && people.length === 0 ? (
        <div className="rounded-xl border border-zinc-200 bg-white p-10 text-center text-sm text-zinc-400">
          {q ? `找不到符合「${query}」的人員` : "還沒有認出任何人。有人正面看向鏡頭幾秒就會出現在這裡。"}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {people.map((p) => (
            <PersonCard
              key={p.id}
              person={p}
              selected={selected.includes(p.id)}
              onToggle={() => toggle(p.id)}
              onPreview={(idx) => openPersonPhotos(p, idx)}
              onChanged={refresh}
            />
          ))}
        </div>
      )}

      {selected.length > 0 && (
        <div className="fixed inset-x-0 bottom-14 z-30 border-t border-zinc-200 bg-white/95 px-4 py-3 shadow-lg backdrop-blur sm:bottom-0">
          <div className="mx-auto flex max-w-7xl flex-wrap items-center gap-2 text-sm">
            <span className="font-mono-num text-xs font-medium text-zinc-600">已選 {selected.length} 人</span>

            {chosen.length >= 2 && (
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs text-zinc-400">合併成</span>
                <select
                  value={mergeTarget?.id}
                  onChange={(e) => setTarget(Number(e.target.value))}
                  className="rounded-lg border border-zinc-300 bg-white px-2 py-1 text-xs text-zinc-900"
                >
                  {chosen.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.display} ({p.code})
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={busy}
                  onClick={merge}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:opacity-40"
                >
                  <IconMerge className="h-3.5 w-3.5" />
                  合併
                </button>
              </div>
            )}

            <button
              type="button"
              disabled={busy}
              onClick={removeSelected}
              className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50 disabled:opacity-40"
            >
              <IconTrash className="h-3.5 w-3.5" />
              刪除
            </button>

            <button
              type="button"
              onClick={() => setSelected([])}
              className="ml-auto cursor-pointer px-2 py-1 text-xs text-zinc-500 hover:text-zinc-900"
            >
              取消
            </button>
          </div>
        </div>
      )}

      {lightbox && (
        <Lightbox
          items={lightbox.items}
          index={lightbox.index}
          variant="face"
          onClose={() => setLightbox(null)}
          onNavigate={(idx) => setLightbox((prev) => (prev ? { ...prev, index: idx } : null))}
        />
      )}
    </div>
  );
}

function PersonCard({
  person,
  selected,
  onToggle,
  onPreview,
  onChanged,
}: {
  person: FacePerson;
  selected: boolean;
  onToggle: () => void;
  onPreview: (photoIndex: number) => void;
  onChanged: () => void;
}) {
  const [editing, setEditing] = useState(false);
  const [name, setName] = useState(person.name ?? "");
  const [cover, ...rest] = person.photos;

  const save = async () => {
    await api.renameFace(person.id, name.trim()).catch(() => undefined);
    setEditing(false);
    onChanged();
  };

  const removePhoto = async (e: React.MouseEvent, id: number) => {
    e.stopPropagation();
    if (!window.confirm("刪除這張照片？")) return;
    await api.deleteFaceSample(id).catch(() => undefined);
    onChanged();
  };

  return (
    <article
      className={`overflow-hidden rounded-xl border bg-white shadow-xs transition ${
        selected ? "border-zinc-900 ring-1 ring-zinc-900" : "border-zinc-200"
      }`}
    >
      <div className="relative aspect-square w-full bg-zinc-100">
        {cover ? (
          <img
            src={faceImageUrl(cover.image)}
            alt={person.display}
            loading="lazy"
            onClick={() => onPreview(0)}
            className="h-full w-full cursor-zoom-in object-cover"
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-xs text-zinc-400">沒有照片</div>
        )}

        <button
          type="button"
          onClick={onToggle}
          aria-label={selected ? "取消選取" : "選取此人"}
          className={`absolute left-2 top-2 flex h-6 w-6 cursor-pointer items-center justify-center rounded-md border transition ${
            selected
              ? "border-zinc-900 bg-zinc-900 text-white"
              : "border-white/80 bg-black/30 text-transparent hover:bg-black/50"
          }`}
        >
          <IconCheck className="h-3.5 w-3.5" />
        </button>

        <span className="font-mono-num pointer-events-none absolute bottom-2 left-2 rounded bg-black/60 px-1.5 py-0.5 text-[11px] text-white">
          {person.code}
        </span>
      </div>

      <div className="space-y-2 p-3">
        {editing ? (
          <div className="flex items-center gap-1">
            <input
              autoFocus
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") save();
                if (e.key === "Escape") {
                  setName(person.name ?? "");
                  setEditing(false);
                }
              }}
              placeholder={person.code}
              maxLength={64}
              className="min-w-0 flex-1 rounded-md border border-zinc-300 px-2 py-1 text-xs text-zinc-900 outline-none focus:border-zinc-900"
            />
            <button
              type="button"
              onClick={save}
              className="cursor-pointer rounded-md bg-zinc-900 px-2 py-1 text-xs text-white"
            >
              儲存
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => {
              setName(person.name ?? "");
              setEditing(true);
            }}
            className="group flex w-full cursor-pointer items-center justify-between gap-1 text-left"
          >
            <span className="truncate text-sm font-semibold text-zinc-900">
              {person.name ?? <span className="font-normal text-zinc-500">{person.code}（取名）</span>}
            </span>
            <IconPencil className="h-3.5 w-3.5 shrink-0 text-zinc-400 group-hover:text-zinc-700" />
          </button>
        )}

        <p className="font-mono-num truncate text-[11px] text-zinc-500">
          {person.samples} 張 · {formatTime(person.last_seen)}
        </p>

        {rest.length > 0 && (
          <div className="grid grid-cols-5 gap-1">
            {rest.map((ph, idx) => (
              <div key={ph.id} className="group relative aspect-square overflow-hidden rounded bg-zinc-100">
                <img
                  src={faceImageUrl(ph.image)}
                  alt=""
                  loading="lazy"
                  onClick={() => onPreview(idx + 1)}
                  className="h-full w-full cursor-zoom-in object-cover"
                />
                <button
                  type="button"
                  onClick={(e) => removePhoto(e, ph.id)}
                  title="刪除這張照片"
                  aria-label="刪除這張照片"
                  className="absolute right-0 top-0 flex h-4 w-4 cursor-pointer items-center justify-center rounded-bl bg-black/65 text-white sm:opacity-0 sm:group-hover:opacity-100"
                >
                  <IconX className="h-2.5 w-2.5" />
                </button>
              </div>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}
