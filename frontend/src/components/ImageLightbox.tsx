import { useEffect } from 'react'

interface ImageLightboxProps {
  open: boolean
  title?: string
  /** URL or data URL for the enlarged image */
  src: string | null
  onClose: () => void
}

export function ImageLightbox({ open, title, src, onClose }: ImageLightboxProps) {
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => {
      window.removeEventListener('keydown', onKey)
      document.body.style.overflow = prev
    }
  }, [open, onClose])

  if (!open || !src) return null

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title ?? '拡大表示'}
      className="fixed inset-0 z-50 flex items-center justify-center p-4"
      style={{ background: 'rgba(0,0,0,0.82)' }}
      onClick={onClose}
    >
      <div
        className="relative flex max-h-[92vh] max-w-[96vw] flex-col gap-2"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between gap-3">
          <p className="truncate text-sm" style={{ color: 'var(--text-muted)' }}>
            {title ?? '拡大表示'}
            <span className="ml-2 text-xs opacity-70">（Esc / 背景クリックで閉じる）</span>
          </p>
          <button
            type="button"
            onClick={onClose}
            className="rounded border px-3 py-1 text-sm"
            style={{ borderColor: 'var(--panel-border)', color: 'var(--text)' }}
          >
            閉じる
          </button>
        </div>
        <img
          src={src}
          alt={title ?? '拡大'}
          className="max-h-[85vh] max-w-[96vw] rounded object-contain shadow-lg"
        />
      </div>
    </div>
  )
}
