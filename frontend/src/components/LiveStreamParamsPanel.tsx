import type { LiveStreamParams } from '../types'

const WIDTH_OPTIONS = [320, 480, 640, 960, 1280]

interface LiveStreamParamsPanelProps {
  value: LiveStreamParams
  onChange: (next: LiveStreamParams) => void
  disabled?: boolean
}

export function LiveStreamParamsPanel({
  value,
  onChange,
  disabled,
}: LiveStreamParamsPanelProps) {
  return (
    <fieldset
      className="space-y-3 rounded-lg border p-3"
      style={{ borderColor: 'var(--panel-border)', background: 'var(--panel)' }}
      disabled={disabled}
    >
      <legend className="px-1 text-sm font-medium">ライブ送信</legend>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        送信 FPS（カメラ）
        <input
          type="range"
          min={3}
          max={30}
          step={1}
          value={value.sendFps}
          onChange={(e) =>
            onChange({ ...value, sendFps: Math.max(1, Number(e.target.value) || 1) })
          }
          className="mt-1 w-full accent-teal-500"
        />
        <span className="font-mono text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
          {value.sendFps} fps
        </span>
      </label>

      <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
        最大幅（カメラ）
        <select
          className="mt-1 w-full rounded border bg-transparent px-2 py-1.5 text-sm"
          style={{ borderColor: 'var(--panel-border)', color: 'var(--text)' }}
          value={value.maxFrameWidth}
          onChange={(e) =>
            onChange({ ...value, maxFrameWidth: Number(e.target.value) })
          }
        >
          {WIDTH_OPTIONS.map((w) => (
            <option key={w} value={w}>
              {w} px
            </option>
          ))}
        </select>
      </label>
    </fieldset>
  )
}
