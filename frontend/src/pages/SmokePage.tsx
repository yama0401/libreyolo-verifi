import { useState } from 'react'
import { smoke } from '../api'
import { ModelPicker } from '../components/ModelPicker'
import type { Preset, SmokeResult } from '../types'

type PageState = 'idle' | 'loading' | 'error' | 'done'

interface SmokePageProps {
  presets: Preset[]
}

function okBadge(ok: boolean) {
  return ok ? (
    <span style={{ color: 'var(--accent)' }}>OK</span>
  ) : (
    <span style={{ color: 'var(--danger)' }}>NG</span>
  )
}

function msCell(v: number | null) {
  if (v == null) return '—'
  return `${v.toFixed(1)}`
}

export function SmokePage({ presets }: SmokePageProps) {
  const defaultSelected = presets.filter((p) => p.default).map((p) => p.id)
  const [selected, setSelected] = useState<string[]>(defaultSelected)
  const [conf, setConf] = useState(0.25)
  const [optionalImage, setOptionalImage] = useState<File | null>(null)
  const [state, setState] = useState<PageState>('idle')
  const [errorMsg, setErrorMsg] = useState('')
  const [results, setResults] = useState<SmokeResult[]>([])

  const run = async () => {
    if (selected.length === 0) return
    setState('loading')
    setErrorMsg('')
    try {
      const data = await smoke(selected, conf, optionalImage ?? undefined)
      setResults(data.results)
      setState('done')
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e))
      setState('error')
    }
  }

  return (
    <div className="animate-fade-in space-y-6">
      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
        各モデルのロードと推論を簡易確認します。画像を指定しない場合はサンプル画像を使用します。
      </p>

      <div className="grid gap-6 lg:grid-cols-[280px_1fr]">
        <aside className="space-y-4">
          <ModelPicker presets={presets} selected={selected} onChange={setSelected} />
          <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
            信頼度しきい値
            <input
              type="range"
              min={0.05}
              max={0.95}
              step={0.05}
              value={conf}
              onChange={(e) => setConf(Number(e.target.value))}
              className="mt-1 w-full accent-teal-500"
            />
            <span className="font-mono text-xs" style={{ fontFamily: 'var(--font-mono)' }}>
              {conf.toFixed(2)}
            </span>
          </label>
          <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
            画像（任意）
            <input
              type="file"
              accept="image/*"
              className="mt-1 block w-full text-xs"
              onChange={(e) => setOptionalImage(e.target.files?.[0] ?? null)}
            />
          </label>
        </aside>

        <div className="space-y-4">
          <button
            type="button"
            disabled={selected.length === 0 || state === 'loading'}
            onClick={run}
            className="rounded px-4 py-2 text-sm font-semibold transition-opacity disabled:opacity-40"
            style={{ background: 'var(--accent)', color: 'var(--bg)' }}
          >
            {state === 'loading' ? '実行中…' : 'スモークテスト実行'}
          </button>

          {state === 'idle' && selected.length === 0 && (
            <p style={{ color: 'var(--text-muted)' }}>モデルを1つ以上選択してください。</p>
          )}

          {state === 'loading' && (
            <p style={{ color: 'var(--accent)' }}>読み込み中…</p>
          )}

          {state === 'error' && (
            <p className="text-sm" style={{ color: 'var(--danger)' }}>
              エラー: {errorMsg}
            </p>
          )}

          {(state === 'done' || (state === 'loading' && results.length > 0)) && results.length > 0 && (
            <div
              className="overflow-x-auto rounded-lg border"
              style={{ borderColor: 'var(--panel-border)', background: 'var(--panel)' }}
            >
              <table className="w-full text-left text-sm">
                <thead>
                  <tr className="border-b text-xs" style={{ borderColor: 'var(--panel-border)', color: 'var(--text-muted)' }}>
                    <th className="p-3 font-medium">モデル</th>
                    <th className="p-3 font-medium">ロード</th>
                    <th className="p-3 font-medium font-mono" style={{ fontFamily: 'var(--font-mono)' }}>
                      load ms
                    </th>
                    <th className="p-3 font-medium">推論</th>
                    <th className="p-3 font-medium font-mono" style={{ fontFamily: 'var(--font-mono)' }}>
                      infer ms
                    </th>
                    <th className="p-3 font-medium">検出数</th>
                    <th className="p-3 font-medium">詳細</th>
                  </tr>
                </thead>
                <tbody style={{ fontFamily: 'var(--font-mono)' }}>
                  {results.map((r) => (
                    <tr
                      key={r.model}
                      className="border-b last:border-b-0"
                      style={{ borderColor: 'var(--panel-border)' }}
                    >
                      <td className="max-w-[12rem] truncate p-3 text-xs">{r.model}</td>
                      <td className="p-3">{okBadge(r.load_ok)}</td>
                      <td className="p-3 text-xs">{msCell(r.load_ms)}</td>
                      <td className="p-3">{okBadge(r.infer_ok)}</td>
                      <td className="p-3 text-xs">{msCell(r.infer_ms)}</td>
                      <td className="p-3 text-xs">{r.num_detections}</td>
                      <td className="max-w-xs p-3 text-xs" style={{ color: r.error ? 'var(--danger)' : 'var(--text-muted)' }}>
                        {r.error ?? '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}