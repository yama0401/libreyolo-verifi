import type { InferParams } from '../types'

const IMGSZ_OPTIONS: Array<{ label: string; value: number | null }> = [
  { label: '自動（モデル既定）', value: null },
  { label: '320', value: 320 },
  { label: '416', value: 416 },
  { label: '512', value: 512 },
  { label: '640', value: 640 },
  { label: '800', value: 800 },
  { label: '1024', value: 1024 },
]

interface InferParamsPanelProps {
  value: InferParams
  onChange: (next: InferParams) => void
  disabled?: boolean
}

export function InferParamsPanel({ value, onChange, disabled }: InferParamsPanelProps) {
  const set = <K extends keyof InferParams>(key: K, v: InferParams[K]) => {
    onChange({ ...value, [key]: v })
  }

  return (
    <fieldset
      className="space-y-3 rounded-lg border p-3"
      style={{ borderColor: 'var(--panel-border)', background: 'var(--panel)' }}
      disabled={disabled}
    >
      <legend className="px-1 text-sm font-medium">推論パラメーター</legend>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        conf（信頼度）
        <input
          type="range"
          min={0.05}
          max={0.95}
          step={0.05}
          value={value.conf}
          onChange={(e) => set('conf', Number(e.target.value))}
          className="mt-1 w-full accent-teal-500"
        />
        <span className="font-mono text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
          {value.conf.toFixed(2)}
        </span>
      </label>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        iou（NMS）
        <input
          type="range"
          min={0.1}
          max={0.9}
          step={0.05}
          value={value.iou}
          onChange={(e) => set('iou', Number(e.target.value))}
          className="mt-1 w-full accent-teal-500"
        />
        <span className="font-mono text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
          {value.iou.toFixed(2)}
        </span>
      </label>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        imgsz
        <select
          className="mt-1 w-full rounded border bg-transparent px-2 py-1.5 text-sm"
          style={{ borderColor: 'var(--panel-border)', color: 'var(--text)' }}
          value={value.imgsz == null ? '' : String(value.imgsz)}
          onChange={(e) => {
            const raw = e.target.value
            set('imgsz', raw === '' ? null : Number(raw))
          }}
        >
          {IMGSZ_OPTIONS.map((opt) => (
            <option key={String(opt.value)} value={opt.value == null ? '' : String(opt.value)}>
              {opt.label}
            </option>
          ))}
        </select>
      </label>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        max_det
        <input
          type="number"
          min={1}
          max={1000}
          step={1}
          value={value.maxDet}
          onChange={(e) => set('maxDet', Math.max(1, Number(e.target.value) || 1))}
          className="mt-1 w-full rounded border bg-transparent px-2 py-1.5 font-mono text-sm"
          style={{
            borderColor: 'var(--panel-border)',
            color: 'var(--text)',
            fontFamily: 'var(--font-mono)',
          }}
        />
      </label>
    </fieldset>
  )
}
