import { useCallback, useId, useState } from 'react'
import type { Preset } from '../types'

export interface ModelPickerProps {
  presets: Preset[]
  selected: string[]
  onChange: (selected: string[]) => void
  disabled?: boolean
}

export function ModelPicker({ presets, selected, onChange, disabled = false }: ModelPickerProps) {
  const [customId, setCustomId] = useState('')
  const listId = useId()

  const toggle = useCallback(
    (id: string) => {
      if (disabled) return
      if (selected.includes(id)) {
        onChange(selected.filter((s) => s !== id))
      } else {
        onChange([...selected, id])
      }
    },
    [disabled, selected, onChange],
  )

  const addCustom = () => {
    if (disabled) return
    const trimmed = customId.trim()
    if (!trimmed || selected.includes(trimmed)) return
    onChange([...selected, trimmed])
    setCustomId('')
  }

  const presetIdSet = new Set(presets.map((p) => p.id))
  const customSelected = selected.filter((id) => !presetIdSet.has(id))

  return (
    <div
      className="rounded-lg border p-4"
      style={{
        background: 'var(--panel)',
        borderColor: 'var(--panel-border)',
      }}
    >
      <h3 className="mb-3 text-sm font-semibold tracking-wide" style={{ color: 'var(--text-muted)' }}>
        モデル選択
      </h3>
      <div id={listId} className="flex max-h-48 flex-col gap-2 overflow-y-auto">
        {presets.map((p) => (
          <label
            key={p.id}
            className="flex cursor-pointer items-center gap-2 rounded px-2 py-1.5 transition-colors hover:bg-white/5"
          >
            <input
              type="checkbox"
              checked={selected.includes(p.id)}
              disabled={disabled}
              onChange={() => toggle(p.id)}
              className="accent-teal-500"
            />
            <span className="text-sm">{p.label}</span>
            <span className="ml-auto font-mono text-xs" style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
              {p.family}
            </span>
          </label>
        ))}
      </div>
      {customSelected.length > 0 && (
        <ul className="mt-3 flex flex-wrap gap-2 border-t pt-3" style={{ borderColor: 'var(--panel-border)' }}>
          {customSelected.map((id) => (
            <li key={id}>
              <span
                className="inline-flex items-center gap-1 rounded-full border px-2 py-1 text-xs"
                style={{
                  borderColor: 'var(--panel-border)',
                  fontFamily: 'var(--font-mono)',
                }}
              >
                {id}
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => toggle(id)}
                  className="rounded px-1 leading-none transition-opacity hover:opacity-80 disabled:opacity-40"
                  style={{ color: 'var(--text-muted)' }}
                  aria-label={`${id} を選択解除`}
                >
                  ×
                </button>
              </span>
            </li>
          ))}
        </ul>
      )}
      <div className="mt-3 flex gap-2 border-t pt-3" style={{ borderColor: 'var(--panel-border)' }}>
        <input
          type="text"
          value={customId}
          disabled={disabled}
          onChange={(e) => setCustomId(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && addCustom()}
          placeholder="カスタムチェックポイント ID"
          className="min-w-0 flex-1 rounded border px-3 py-2 text-sm outline-none focus:ring-1"
          style={{
            background: 'var(--bg)',
            borderColor: 'var(--panel-border)',
            fontFamily: 'var(--font-mono)',
          }}
          aria-label="カスタムチェックポイント ID"
        />
        <button
          type="button"
          disabled={disabled}
          onClick={addCustom}
          className="rounded px-3 py-2 text-sm font-medium transition-opacity hover:opacity-90 disabled:opacity-40"
          style={{ background: 'var(--accent-dim)', color: 'var(--bg)' }}
        >
          追加
        </button>
      </div>
      {selected.length > 0 && (
        <p className="mt-2 text-xs" style={{ color: 'var(--text-muted)' }}>
          選択中: {selected.length} 件
        </p>
      )}
    </div>
  )
}