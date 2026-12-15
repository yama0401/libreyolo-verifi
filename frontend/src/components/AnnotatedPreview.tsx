import { useEffect, useMemo, useRef, useState } from 'react'
import type { Detection } from '../types'
import { ImageLightbox } from './ImageLightbox'

const BOX_COLORS = ['#14b8a6', '#38bdf8', '#fbbf24', '#f472b6', '#a78bfa', '#fb7185']

interface AnnotatedPreviewProps {
  /** Original or base image URL */
  sourceUrl: string
  detections: Detection[]
  /** Indices into `detections` that should be drawn */
  visibleIndices: number[]
  alt: string
  className?: string
}

function colorForLabel(label: string): string {
  let h = 0
  for (let i = 0; i < label.length; i++) h = (h * 31 + label.charCodeAt(i)) >>> 0
  return BOX_COLORS[h % BOX_COLORS.length]
}

export function AnnotatedPreview({
  sourceUrl,
  detections,
  visibleIndices,
  alt,
  className,
}: AnnotatedPreviewProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const [lightbox, setLightbox] = useState(false)
  const [dataUrl, setDataUrl] = useState<string | null>(null)

  const visibleKey = useMemo(() => visibleIndices.join(','), [visibleIndices])

  useEffect(() => {
    let cancelled = false
    const img = new Image()
    img.onload = () => {
      if (cancelled) return
      const canvas = canvasRef.current
      if (!canvas) return
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(img, 0, 0)
      const visible = new Set(visibleIndices)
      for (let i = 0; i < detections.length; i++) {
        if (!visible.has(i)) continue
        const d = detections[i]
        const [x1, y1, x2, y2] = d.xyxy
        const color = colorForLabel(d.label)
        ctx.strokeStyle = color
        ctx.lineWidth = Math.max(2, Math.round(Math.min(img.naturalWidth, img.naturalHeight) / 250))
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
        const label = `${d.label} ${d.conf.toFixed(2)}`
        ctx.font = `bold ${Math.max(12, Math.round(img.naturalWidth / 50))}px IBM Plex Sans, sans-serif`
        const pad = 4
        const tw = ctx.measureText(label).width
        const th = Math.max(14, Math.round(img.naturalWidth / 45))
        const ty = Math.max(th + 2, y1)
        ctx.fillStyle = color
        ctx.fillRect(x1, ty - th - pad, tw + pad * 2, th + pad)
        ctx.fillStyle = '#0f1419'
        ctx.fillText(label, x1 + pad, ty - pad - 2)
      }
      setDataUrl(canvas.toDataURL('image/jpeg', 0.92))
    }
    img.onerror = () => {
      if (!cancelled) setDataUrl(null)
    }
    img.src = sourceUrl
    return () => {
      cancelled = true
    }
  }, [sourceUrl, detections, visibleKey, visibleIndices])

  return (
    <>
      <button
        type="button"
        onClick={() => dataUrl && setLightbox(true)}
        className={`group relative block w-full overflow-hidden rounded text-left ${className ?? ''}`}
        title="クリックで拡大"
      >
        {dataUrl ? (
          <img src={dataUrl} alt={alt} className="w-full object-contain transition-opacity group-hover:opacity-90" />
        ) : (
          <div
            className="flex h-40 items-center justify-center text-xs"
            style={{ color: 'var(--text-muted)', background: 'var(--bg)' }}
          >
            描画中…
          </div>
        )}
        <span
          className="pointer-events-none absolute bottom-2 right-2 rounded px-2 py-0.5 text-[10px] opacity-80"
          style={{ background: 'rgba(15,20,25,0.75)', color: 'var(--text)' }}
        >
          クリックで拡大
        </span>
      </button>
      <canvas ref={canvasRef} className="hidden" aria-hidden />
      <ImageLightbox
        open={lightbox}
        src={dataUrl}
        title={alt}
        onClose={() => setLightbox(false)}
      />
    </>
  )
}
