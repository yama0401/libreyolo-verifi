import { useEffect, useState } from 'react'
import type { CompareResult } from '../types'
import { AnnotatedPreview } from './AnnotatedPreview'
import { DetectionTable } from './DetectionTable'
import { MetricsBar } from './MetricsBar'

interface CompareResultCardProps {
  result: CompareResult
  /** Original upload preview URL for redrawing filtered boxes */
  sourceUrl: string | null
}

export function CompareResultCard({ result, sourceUrl }: CompareResultCardProps) {
  const [visible, setVisible] = useState<number[]>(() =>
    result.detections.map((_, i) => i),
  )

  useEffect(() => {
    setVisible(result.detections.map((_, i) => i))
  }, [result])

  if (result.error) {
    return (
      <article
        className="flex flex-col gap-2 rounded-lg border p-3"
        style={{ background: 'var(--panel)', borderColor: 'var(--panel-border)' }}
      >
        <h4
          className="truncate text-sm font-medium font-mono"
          style={{ fontFamily: 'var(--font-mono)' }}
        >
          {result.model}
        </h4>
        <p className="text-xs" style={{ color: 'var(--danger)' }}>
          {result.error}
        </p>
      </article>
    )
  }

  const shown = visible.length
  const total = result.detections.length
  const baseSrc =
    sourceUrl ??
    (result.annotated_jpeg_base64
      ? `data:image/jpeg;base64,${result.annotated_jpeg_base64}`
      : null)

  return (
    <article
      className="flex flex-col gap-2 rounded-lg border p-3"
      style={{ background: 'var(--panel)', borderColor: 'var(--panel-border)' }}
    >
      <h4
        className="truncate text-sm font-medium font-mono"
        style={{ fontFamily: 'var(--font-mono)' }}
      >
        {result.model}
      </h4>
      <MetricsBar inferenceMs={result.inference_ms} detectionCount={shown} />
      <p className="text-[10px]" style={{ color: 'var(--text-muted)' }}>
        表示中 {shown} / {total}
      </p>
      {baseSrc ? (
        <AnnotatedPreview
          sourceUrl={baseSrc}
          detections={result.detections}
          visibleIndices={visible}
          alt={`${result.model} 注釈付き`}
        />
      ) : (
        <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
          画像なし
        </p>
      )}
      <DetectionTable
        detections={result.detections}
        selectedIndices={visible}
        onSelectedIndicesChange={setVisible}
      />
    </article>
  )
}
