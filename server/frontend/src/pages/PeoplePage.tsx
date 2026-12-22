// 人員：人臉自動歸人結果，支援搜尋、改名、樣本管理（抽離成新人員／移到其他人／批次刪除）與多選合併
import { useCallback, useEffect, useMemo, useState } from "react";
import { api, faceImageUrl, formatTime, type FacePerson, type FaceSampleItem } from "../api";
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
  const [managingPersonId, setManagingPersonId] = useState<number | null>(null);

  const allPeople = data?.items ?? [];
  const managingPerson = allPeople.find((p) => p.id === managingPersonId) ?? null;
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
            勾選左上角可合併同一人；點卡片的「管理／拆分」可檢視全部樣本，並把誤判照片抽離成新人員或移到其他人。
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
              onManage={() => setManagingPersonId(p.id)}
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

      {managingPerson && (
        <SampleManagerModal
          person={managingPerson}
          allPeople={allPeople}
          onClose={() => setManagingPersonId(null)}
          onChanged={(msg) => {
            if (msg) setNotice({ ok: true, text: msg });
            refresh();
          }}
        />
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

function TelegramField({ person, onChanged }: { person: FacePerson; onChanged: () => void }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);

  const save = async () => {
    try {
      await api.setFaceTelegram(person.id, value.trim());
      setEditing(false);
      setError(null);
      onChanged();
    } catch (e) {
      setError((e as Error).message);
    }
  };

  if (!editing) {
    return (
      <button
        type="button"
        onClick={() => {
          setValue(person.telegram?.startsWith("@") ? person.telegram : "");
          setEditing(true);
        }}
        className="block w-full cursor-pointer truncate text-left text-xs text-zinc-500 hover:text-zinc-900"
      >
        {person.telegram ?? "設定 Telegram"}
      </button>
    );
  }
  return (
    <div className="space-y-1">
      <div className="flex items-center gap-1">
        <input
          autoFocus
          value={value}
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") save();
            if (e.key === "Escape") {
              setEditing(false);
              setError(null);
            }
          }}
          placeholder="@帳號，清空可解除"
          maxLength={64}
          className="min-w-0 flex-1 rounded-md border border-zinc-300 px-2 py-1 text-xs text-zinc-900 outline-none focus:border-zinc-900"
        />
        <button type="button" onClick={save} className="shrink-0 cursor-pointer rounded-md bg-zinc-900 px-2 py-1 text-xs text-white">
          儲存
        </button>
      </div>
      {error && <p className="text-[11px] text-rose-600">{error}</p>}
    </div>
  );
}

function PersonCard({
  person,
  selected,
  onToggle,
  onPreview,
  onManage,
  onChanged,
}: {
  person: FacePerson;
  selected: boolean;
  onToggle: () => void;
  onPreview: (photoIndex: number) => void;
  onManage: () => void;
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

        <TelegramField person={person} onChanged={onChanged} />

        <div className="flex items-center justify-between gap-2">
          <p className="font-mono-num truncate text-[11px] text-zinc-500">
            {person.samples} 張 · {formatTime(person.last_seen)}
          </p>
          <button
            type="button"
            onClick={onManage}
            className="shrink-0 cursor-pointer rounded border border-zinc-200 bg-zinc-50 px-1.5 py-0.5 text-[11px] font-medium text-zinc-700 hover:border-zinc-400 hover:bg-zinc-100"
          >
            管理／拆分
          </button>
        </div>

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

function SampleManagerModal({
  person,
  allPeople,
  onClose,
  onChanged,
}: {
  person: FacePerson;
  allPeople: FacePerson[];
  onClose: () => void;
  onChanged: (message?: string) => void;
}) {
  const [samples, setSamples] = useState<FaceSampleItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<number[]>([]);
  const [newName, setNewName] = useState("");
  const otherPeople = useMemo(
    () => allPeople.filter((p) => p.id !== person.id),
    [allPeople, person.id],
  );
  const [moveTargetId, setMoveTargetId] = useState<number>(() => otherPeople[0]?.id ?? 0);
  const [busy, setBusy] = useState(false);

  const loadSamples = useCallback(async () => {
    setLoading(true);
    setErr(null);
    try {
      const res = await api.faceSamples(person.id);
      setSamples(res.items);
      setSelectedIds((prev) => prev.filter((id) => res.items.some((s) => s.id === id)));
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setLoading(false);
    }
  }, [person.id]);

  useEffect(() => {
    loadSamples();
  }, [loadSamples]);

  useEffect(() => {
    if (otherPeople.length === 0) {
      setMoveTargetId(0);
    } else if (!otherPeople.some((p) => p.id === moveTargetId)) {
      setMoveTargetId(otherPeople[0].id);
    }
  }, [otherPeople, moveTargetId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const toggleSample = (id: number) =>
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));

  const allSelected = samples.length > 0 && selectedIds.length === samples.length;
  const toggleAll = () => setSelectedIds(allSelected ? [] : samples.map((s) => s.id));
  const outlierIds = samples.filter((s) => s.outlier).map((s) => s.id);
  const selectOutliers = () => setSelectedIds(outlierIds);

  const canSplit = selectedIds.length > 0 && selectedIds.length < samples.length;

  const handleSplit = async () => {
    if (!canSplit) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.splitFaceSamples(selectedIds, newName);
      setNewName("");
      setSelectedIds([]);
      await loadSamples();
      onChanged(`已從 ${person.display} 抽離 ${res.person.moved} 張樣本，建立新人員 ${res.person.display} (${res.person.code})`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleMove = async () => {
    if (selectedIds.length === 0 || !moveTargetId) return;
    const targetPerson = otherPeople.find((p) => p.id === moveTargetId);
    setBusy(true);
    setErr(null);
    try {
      const res = await api.moveFaceSamples(selectedIds, moveTargetId);
      setSelectedIds([]);
      await loadSamples();
      onChanged(`已將 ${res.moved} 張樣本從 ${person.display} 移到 ${targetPerson?.display ?? "指定人員"}`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async () => {
    if (selectedIds.length === 0) return;
    if (!window.confirm(`確定刪除所選的 ${selectedIds.length} 張樣本？`)) return;
    setBusy(true);
    setErr(null);
    try {
      const res = await api.deleteFaceSamples(selectedIds);
      setSelectedIds([]);
      await loadSamples();
      onChanged(`已從 ${person.display} 刪除 ${res.deleted} 張樣本`);
    } catch (e) {
      setErr((e as Error).message);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/55 p-3 backdrop-blur-xs"
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-zinc-200 bg-white shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-3 border-b border-zinc-200 px-5 py-4">
          <div>
            <h2 className="text-base font-semibold text-zinc-900">
              管理／拆分樣本：{person.display}（{person.code}）
            </h2>
            <p className="mt-0.5 text-xs text-zinc-500">
              勾選被誤判到這裡的照片，可抽離成新人員、移到其他既有人員，或批次刪除。操作後立即重新套用於即時辨識。
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="關閉"
            className="cursor-pointer rounded-md p-1 text-zinc-500 hover:bg-zinc-100 hover:text-zinc-900"
          >
            <IconX className="h-4 w-4" />
          </button>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-zinc-100 bg-zinc-50/70 px-5 py-2 text-xs">
          <span className="font-mono-num text-zinc-600">
            共 {samples.length} 張樣本 · 已選 {selectedIds.length} 張
            {outlierIds.length > 0 && (
              <span className="ml-2 rounded bg-amber-100 px-1.5 py-0.5 text-[11px] font-medium text-amber-800">
                疑似混入 {outlierIds.length} 張
              </span>
            )}
          </span>
          <div className="flex items-center gap-3">
            {outlierIds.length > 0 && (
              <button
                type="button"
                onClick={selectOutliers}
                className="cursor-pointer font-medium text-amber-700 hover:text-amber-900"
              >
                勾選疑似混入（{outlierIds.length}）
              </button>
            )}
            {samples.length > 0 && (
              <button
                type="button"
                onClick={toggleAll}
                className="cursor-pointer font-medium text-zinc-700 hover:text-zinc-900"
              >
                {allSelected ? "取消全選" : "全選"}
              </button>
            )}
          </div>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {err && (
            <div className="mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {err}
            </div>
          )}

          {loading ? (
            <p className="py-12 text-center text-xs text-zinc-400">載入樣本中…</p>
          ) : samples.length === 0 ? (
            <p className="py-12 text-center text-xs text-zinc-400">這個人目前已無任何臉部樣本</p>
          ) : (
            <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-4 md:grid-cols-5">
              {samples.map((s) => {
                const checked = selectedIds.includes(s.id);
                return (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => toggleSample(s.id)}
                    className={`group relative cursor-pointer overflow-hidden rounded-lg border text-left transition ${
                      checked
                        ? "border-zinc-900 ring-2 ring-zinc-900"
                        : "border-zinc-200 hover:border-zinc-400"
                    }`}
                  >
                    <div className="relative aspect-square w-full bg-zinc-100">
                      <img
                        src={faceImageUrl(s.image)}
                        alt=""
                        loading="lazy"
                        className="h-full w-full object-cover"
                      />
                      <span
                        className={`absolute left-1.5 top-1.5 flex h-5 w-5 items-center justify-center rounded border ${
                          checked
                            ? "border-zinc-900 bg-zinc-900 text-white"
                            : "border-white/80 bg-black/35 text-transparent"
                        }`}
                      >
                        <IconCheck className="h-3 w-3" />
                      </span>
                      {s.outlier && (
                        <span className="absolute right-1 top-1 rounded bg-amber-500 px-1 py-0.5 text-[10px] font-semibold text-white">
                          疑似混入
                        </span>
                      )}
                      <span className="font-mono-num absolute bottom-1 right-1 rounded bg-black/60 px-1 py-0.5 text-[10px] text-white">
                        {s.centroid_sim != null ? `S ${s.centroid_sim.toFixed(2)}` : `Q ${s.quality.toFixed(2)}`}
                      </span>
                    </div>
                    <div className="font-mono-num truncate bg-white px-1.5 py-1 text-[10px] text-zinc-500">
                      {formatTime(s.at)}
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="space-y-2.5 border-t border-zinc-200 bg-zinc-50 px-5 py-3.5">
          {selectedIds.length === 0 ? (
            <p className="text-xs text-zinc-500">請先點擊上方照片勾選要處理的樣本。</p>
          ) : (
            <>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  value={newName}
                  onChange={(e) => setNewName(e.target.value)}
                  placeholder="新人員姓名（可留空）"
                  maxLength={64}
                  className="w-44 rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-900 outline-none focus:border-zinc-900"
                />
                <button
                  type="button"
                  disabled={busy || !canSplit}
                  onClick={handleSplit}
                  title={canSplit ? "把勾選的照片抽離建立新人員" : "不可把單一人員的全部照片抽空，請直接改名"}
                  className="cursor-pointer rounded-lg bg-zinc-900 px-3 py-1.5 text-xs font-medium text-white hover:bg-zinc-800 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  抽離成新人員（{selectedIds.length} 張）
                </button>
                {!canSplit && selectedIds.length > 0 && (
                  <span className="text-[11px] text-amber-700">
                    全選時不可抽離成新人員（若只是改名請直接改名字，或改用「移到其他人」）
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {otherPeople.length > 0 && (
                  <>
                    <span className="text-xs text-zinc-500">移到</span>
                    <select
                      value={moveTargetId}
                      onChange={(e) => setMoveTargetId(Number(e.target.value))}
                      className="rounded-lg border border-zinc-300 bg-white px-2.5 py-1.5 text-xs text-zinc-900"
                    >
                      {otherPeople.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.display} ({p.code})
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      disabled={busy || !moveTargetId}
                      onClick={handleMove}
                      className="cursor-pointer rounded-lg border border-zinc-300 bg-white px-3 py-1.5 text-xs font-medium text-zinc-900 hover:bg-zinc-100 disabled:opacity-40"
                    >
                      移過去
                    </button>
                  </>
                )}

                <button
                  type="button"
                  disabled={busy}
                  onClick={handleDelete}
                  className="ml-auto inline-flex cursor-pointer items-center gap-1 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-medium text-rose-600 hover:bg-rose-50 disabled:opacity-40"
                >
                  <IconTrash className="h-3.5 w-3.5" />
                  刪除所選
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
