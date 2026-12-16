// 全螢幕截圖預覽：透過 Portal 掛在 body，單一卡片結構避免 Safari 圖片縮成小圖，支援 Esc 與左右鍵切換
import { useEffect } from "react";
import { createPortal } from "react-dom";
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
  variant = "snapshot",
}: {
  items: LightboxItem[];
  index: number;
  onClose: () => void;
  onNavigate?: (nextIndex: number) => void;
  variant?: "snapshot" | "face";
}) {
  const item = items[index];
  const hasPrev = Boolean(onNavigate && index > 0);
  const hasNext = Boolean(onNavigate && index < items.length - 1);

  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
      if (e.key === "ArrowLeft" && hasPrev) onNavigate?.(index - 1);
      if (e.key === "ArrowRight" && hasNext) onNavigate?.(index + 1);
    };
    window.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = prevOverflow;
      window.removeEventListener("keydown", onKey);
    };
  }, [hasNext, hasPrev, index, onClose, onNavigate]);

  if (!item) return null;

  const shortDetail = item.detail && item.detail.length <= 12 ? item.detail : null;
  const longDetail = item.detail && item.detail.length > 12 ? item.detail : null;

  return createPortal(
    <div
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 sm:p-6"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className={`flex max-h-[90dvh] w-full flex-col overflow-hidden rounded-xl bg-white shadow-2xl ${
          variant === "face" ? "max-w-md" : "max-w-4xl"
        }`}
      >
        {/* 頂部資訊與操作列 */}
        <div className="flex shrink-0 items-center justify-between gap-3 border-b border-zinc-200 px-4 py-3 text-sm">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center gap-2">
              <span className="truncate font-semibold text-zinc-900">{item.title}</span>
              {shortDetail && (
                <span className="rounded bg-zinc-100 px-2 py-0.5 text-xs font-medium text-zinc-700">
                  {shortDetail}
                </span>
              )}
            </div>
            {item.subtitle && <div className="mt-0.5 truncate text-xs text-zinc-500">{item.subtitle}</div>}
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
              type="button"
              onClick={onClose}
              aria-label="關閉預覽"
              className="inline-flex cursor-pointer items-center justify-center rounded-md border border-zinc-200 p-1.5 text-zinc-600 hover:bg-zinc-50"
            >
              <IconX className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* 圖片主區：給定明確寬度比例，避免 Safari Flexbox 壓縮成小圖 */}
        <div className="relative flex min-h-0 flex-1 items-center justify-center bg-zinc-950">
          {hasPrev && (
            <button
              type="button"
              onClick={() => onNavigate?.(index - 1)}
              aria-label="上一張"
              className="absolute left-3 z-10 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white/90 text-zinc-900 shadow hover:bg-white"
            >
              <IconChevronLeft className="h-5 w-5" />
            </button>
          )}

          {variant === "face" ? (
            <img
              src={item.url}
              alt={item.title}
              className="block h-72 w-72 object-contain sm:h-80 sm:w-80"
            />
          ) : (
            <img
              src={item.url}
              alt={item.title}
              className="block max-h-[72dvh] w-full object-contain"
            />
          )}

          {hasNext && (
            <button
              type="button"
              onClick={() => onNavigate?.(index + 1)}
              aria-label="下一張"
              className="absolute right-3 z-10 flex h-9 w-9 cursor-pointer items-center justify-center rounded-full bg-white/90 text-zinc-900 shadow hover:bg-white"
            >
              <IconChevronRight className="h-5 w-5" />
            </button>
          )}
        </div>

        {/* 僅在描述為長句時顯示底部說明列 */}
        {longDetail && (
          <div className="shrink-0 border-t border-zinc-200 bg-zinc-50 px-4 py-2.5 text-sm text-zinc-700">
            {longDetail}
          </div>
        )}
      </div>
    </div>,
    document.body,
  );
}
