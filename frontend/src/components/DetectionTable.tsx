import type { Detection } from '../types'

interface DetectionTableProps {
  detections: Detection[]
}

export function DetectionTable({ detections }: DetectionTableProps) {
  if (detections.length === 0) {
    return (
      <p className="text-xs" style={{ color: 'var(--text-muted)' }}>
        検出なし
      </p>
    )
  }

  return (
    <div className="max-h-40 overflow-auto">
      <table className="w-full text-left text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
        <thead>
          <tr style={{ color: 'var(--text-muted)' }}>
            <th className="pb-1 pr-2 font-medium">ラベル</th>
            <th className="pb-1 pr-2 font-medium">信頼度</th>
            <th className="pb-1 font-medium">bbox</th>
          </tr>
        </thead>
        <tbody>
          {detections.map((d, i) => (
            <tr key={`${d.label}-${i}`} className="border-t" style={{ borderColor: 'var(--panel-border)' }}>
              <td className="py-1 pr-2">{d.label}</td>
              <td className="py-1 pr-2">{d.conf.toFixed(3)}</td>
              <td className="py-1 text-[10px]" style={{ color: 'var(--text-muted)' }}>
                [{d.xyxy.map((v) => v.toFixed(0)).join(', ')}]
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}