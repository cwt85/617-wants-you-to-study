// 全螢幕截圖預覽：支援 Esc 關閉、左右鍵切換與下載原圖
import { useEffect } from "react";
import { IconChevronLeft, IconChevronRight, IconDownload, IconX } from "./Icons";

export interface LightboxItem {
  url: string;
  title: string;
  subtitle?: string;
  detail?: string | null;
}

export default function Lightbox({
  items,
  index,
  onClose,
  onNavigate,
}: {
  items: LightboxItem[];
  index: number;
  onClose: () => void;
  onNavigate?: (nextIndex: number) => void;
}) {
  const item = items[index];
  const hasPrev = Boolean(onNavigate && index > 0);
  const hasNext = Boolean(onNavigate && index < items.length - 1);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowLeft" && hasPrev) onNavigate?.(index - 1);
      if (e.key === "ArrowRight" && hasNext) onNavigate?.(index + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hasNext, hasPrev, index, onClose, onNavigate]);

  if (!item) return null;

  return (
    <div
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-black/80 p-3 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="mb-3 flex w-full max-w-4xl items-center justify-between gap-3 rounded-lg bg-white px-4 py-2.5 text-sm shadow-lg"
      >
        <div className="min-w-0">
          <div className="truncate font-semibold text-zinc-900">{item.title}</div>
          {item.subtitle && <div className="truncate text-xs text-zinc-500">{item.subtitle}</div>}
        </div>
        <div className="flex shrink-0 items-center gap-1.5">
          {items.length > 1 && (
            <span className="font-mono-num mr-1 text-xs text-zinc-500">
              {index + 1} / {items.length}
            </span>
          )}
          <a
            href={item.url}
            download
            target="_blank"
            rel="noreferrer"
            className="inline-flex cursor-pointer items-center gap-1 rounded-md border border-zinc-200 px-2.5 py-1.5 text-xs text-zinc-700 hover:bg-zinc-50"
          >
            <IconDownload className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">原圖</span>
          </a>
          <button
            onClick={onClose}
            aria-label="關閉預覽"
            className="inline-flex cursor-pointer items-center justify-center rounded-md border border-zinc-200 p-1.5 text-zinc-600 hover:bg-zinc-50"
          >
            <IconX className="h-4 w-4" />
          </button>
        </div>
      </div>

      <div onClick={(e) => e.stopPropagation()} className="relative flex max-h-[75vh] w-full max-w-4xl items-center justify-center">
        {hasPrev && (
          <button
            onClick={() => onNavigate?.(index - 1)}
            aria-label="上一張"
            className="absolute left-2 z-10 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white/90 text-zinc-900 shadow hover:bg-white"
          >
            <IconChevronLeft className="h-5 w-5" />
          </button>
        )}

        <img
          src={item.url}
          alt={item.title}
          className="max-h-[75vh] max-w-full rounded-lg bg-black object-contain shadow-xl"
        />

        {hasNext && (
          <button
            onClick={() => onNavigate?.(index + 1)}
            aria-label="下一張"
            className="absolute right-2 z-10 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white/90 text-zinc-900 shadow hover:bg-white"
          >
            <IconChevronRight className="h-5 w-5" />
          </button>
        )}
      </div>

      {item.detail && (
        <div
          onClick={(e) => e.stopPropagation()}
          className="mt-3 w-full max-w-4xl rounded-lg bg-white px-4 py-2.5 text-sm text-zinc-700 shadow-lg"
        >
          {item.detail}
        </div>
      )}
    </div>
  );
}
