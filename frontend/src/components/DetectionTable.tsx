import type { Detection } from '../types'

interface DetectionTableProps {
  detections: Detection[]
  /** When set, rows are selectable and only selected indices are considered visible */
  selectedIndices?: number[]
  onSelectedIndicesChange?: (indices: number[]) => void
}

export function DetectionTable({
  detections,
  selectedIndices,
  onSelectedIndicesChange,
}: DetectionTableProps) {
  const selectable = selectedIndices != null && onSelectedIndicesChange != null
  const selected = new Set(selectedIndices ?? [])

  if (detections.length === 0) {
    return (
      <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
        検出なし
      </p>
    )
  }

  const toggle = (index: number) => {
    if (!selectable || !onSelectedIndicesChange) return
    const next = new Set(selected)
    if (next.has(index)) next.delete(index)
    else next.add(index)
    onSelectedIndicesChange([...next].sort((a, b) => a - b))
  }

  const selectAll = () => {
    onSelectedIndicesChange?.(detections.map((_, i) => i))
  }

  const clearAll = () => {
    onSelectedIndicesChange?.([])
  }

  const labels = [...new Set(detections.map((d) => d.label))].sort()

  const toggleLabel = (label: string) => {
    if (!onSelectedIndicesChange) return
    const idxs = detections
      .map((d, i) => (d.label === label ? i : -1))
      .filter((i) => i >= 0)
    const allOn = idxs.every((i) => selected.has(i))
    const next = new Set(selected)
    for (const i of idxs) {
      if (allOn) next.delete(i)
      else next.add(i)
    }
    onSelectedIndicesChange([...next].sort((a, b) => a - b))
  }

  return (
    <div className="space-y-2">
      {selectable && (
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={selectAll}
            className="rounded border px-2 py-0.5 text-[10px]"
            style={{ borderColor: 'var(--panel-border)', color: 'var(--text-muted)' }}
          >
            すべて表示
          </button>
          <button
            type="button"
            onClick={clearAll}
            className="rounded border px-2 py-0.5 text-[10px]"
            style={{ borderColor: 'var(--panel-border)', color: 'var(--text-muted)' }}
          >
            すべて非表示
          </button>
          {labels.map((label) => {
            const idxs = detections
              .map((d, i) => (d.label === label ? i : -1))
              .filter((i) => i >= 0)
            const allOn = idxs.every((i) => selected.has(i))
            const someOn = idxs.some((i) => selected.has(i))
            return (
              <button
                key={label}
                type="button"
                onClick={() => toggleLabel(label)}
                className="rounded border px-2 py-0.5 text-[10px]"
                style={{
                  borderColor: allOn || someOn ? 'var(--accent)' : 'var(--panel-border)',
                  color: allOn || someOn ? 'var(--accent)' : 'var(--text-muted)',
                  background: allOn ? 'rgba(20,184,166,0.12)' : 'transparent',
                }}
                title={`${label} を${allOn ? '非表示' : '表示'}`}
              >
                {label}
                {!allOn && someOn ? '…' : ''}
              </button>
            )
          })}
        </div>
      )}

      <div className="max-h-40 overflow-auto">
        <table className="w-full text-left text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
          <thead>
            <tr style={{ color: 'var(--text-muted)' }}>
              {selectable && <th className="pb-1 pr-2 font-medium">表示</th>}
              <th className="pb-1 pr-2 font-medium">ラベル</th>
              <th className="pb-1 pr-2 font-medium">信頼度</th>
              <th className="pb-1 font-medium">bbox</th>
            </tr>
          </thead>
          <tbody>
            {detections.map((d, i) => {
              const on = selected.has(i)
              return (
                <tr
                  key={`${d.label}-${i}`}
                  className="border-t"
                  style={{
                    borderColor: 'var(--panel-border)',
                    opacity: selectable && !on ? 0.45 : 1,
                  }}
                >
                  {selectable && (
                    <td className="py-1 pr-2">
                      <input
                        type="checkbox"
                        checked={on}
                        onChange={() => toggle(i)}
                        className="accent-teal-500"
                        aria-label={`${d.label} を表示`}
                      />
                    </td>
                  )}
                  <td className="py-1 pr-2">{d.label}</td>
                  <td className="py-1 pr-2">{d.conf.toFixed(3)}</td>
                  <td className="py-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                    [{d.xyxy.map((v) => v.toFixed(0)).join(', ')}]
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
