interface MetricsBarProps {
  inferenceMs: number | null
  detectionCount: number
}

export function MetricsBar({ inferenceMs, detectionCount }: MetricsBarProps) {
  return (
    <div
      className="flex flex-wrap gap-4 rounded border px-3 py-2 text-xs"
      style={{
        borderColor: 'var(--panel-border)',
        fontFamily: 'var(--font-mono)',
        color: 'var(--text-muted)',
      }}
    >
      <span>
        推論:{' '}
        <strong style={{ color: 'var(--accent)' }}>
          {inferenceMs != null ? `${inferenceMs.toFixed(1)} ms` : '—'}
        </strong>
      </span>
      <span>
        検出数:{' '}
        <strong style={{ color: 'var(--text)' }}>{detectionCount}</strong>
      </span>
    </div>
  )
}