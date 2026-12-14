import { useCallback, useState } from 'react'
import { compare } from '../api'
import { DetectionTable } from '../components/DetectionTable'
import { MetricsBar } from '../components/MetricsBar'
import { ModelPicker } from '../components/ModelPicker'
import type { CompareResult, Preset } from '../types'

type PageState = 'empty' | 'loading' | 'error' | 'results'

interface ComparePageProps {
  presets: Preset[]
}

export function ComparePage({ presets }: ComparePageProps) {
  const defaultSelected = presets.filter((p) => p.default).map((p) => p.id)
  const [selected, setSelected] = useState<string[]>(defaultSelected)
  const [conf, setConf] = useState(0.25)
  const [image, setImage] = useState<File | null>(null)
  const [preview, setPreview] = useState<string | null>(null)
  const [state, setState] = useState<PageState>('empty')
  const [errorMsg, setErrorMsg] = useState('')
  const [results, setResults] = useState<CompareResult[]>([])

  const onFile = useCallback((file: File | null) => {
    setImage(file)
    if (preview) URL.revokeObjectURL(preview)
    setPreview(file ? URL.createObjectURL(file) : null)
    setState('empty')
    setResults([])
  }, [preview])

  const run = async () => {
    if (!image || selected.length === 0) return
    setState('loading')
    setErrorMsg('')
    try {
      const data = await compare(image, selected, conf)
      setResults(data.results)
      setState('results')
    } catch (e) {
      setErrorMsg(e instanceof Error ? e.message : String(e))
      setState('error')
    }
  }

  return (
    <div className="animate-fade-in space-y-6">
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
        </aside>

        <div className="space-y-4">
          <div
            className="rounded-lg border border-dashed p-6 text-center"
            style={{ borderColor: 'var(--panel-border)', background: 'var(--panel)' }}
          >
            <p className="mb-3 text-sm" style={{ color: 'var(--text-muted)' }}>
              比較用の画像をアップロード
            </p>
            <input
              type="file"
              accept="image/*"
              onChange={(e) => onFile(e.target.files?.[0] ?? null)}
              className="text-sm"
            />
            {preview && (
              <img
                src={preview}
                alt="アップロードプレビュー"
                className="mx-auto mt-4 max-h-48 rounded object-contain"
              />
            )}
          </div>

          <button
            type="button"
            disabled={!image || selected.length === 0 || state === 'loading'}
            onClick={run}
            className="rounded px-4 py-2 text-sm font-semibold transition-opacity disabled:opacity-40"
            style={{ background: 'var(--accent)', color: 'var(--bg)' }}
          >
            {state === 'loading' ? '比較中…' : '比較を実行'}
          </button>

          {state === 'empty' && !preview && (
            <p style={{ color: 'var(--text-muted)' }}>画像とモデルを選んでから実行してください。</p>
          )}

          {state === 'loading' && (
            <p style={{ color: 'var(--accent)' }}>読み込み中… 推論を実行しています。</p>
          )}

          {state === 'error' && (
            <p className="text-sm" style={{ color: 'var(--danger)' }}>
              エラー: {errorMsg}
            </p>
          )}

          {state === 'results' && (
            <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
              {results.map((r) => (
                <article
                  key={r.model}
                  className="flex flex-col gap-2 rounded-lg border p-3"
                  style={{
                    background: 'var(--panel)',
                    borderColor: 'var(--panel-border)',
                  }}
                >
                  <h4 className="truncate text-sm font-medium font-mono" style={{ fontFamily: 'var(--font-mono)' }}>
                    {r.model}
                  </h4>
                  {r.error ? (
                    <p className="text-xs" style={{ color: 'var(--danger)' }}>
                      {r.error}
                    </p>
                  ) : (
                    <>
                      <MetricsBar
                        inferenceMs={r.inference_ms}
                        detectionCount={r.detections.length}
                      />
                      {r.annotated_jpeg_base64 && (
                        <img
                          src={`data:image/jpeg;base64,${r.annotated_jpeg_base64}`}
                          alt={`${r.model} 注釈付き`}
                          className="w-full rounded object-contain"
                        />
                      )}
                      <DetectionTable detections={r.detections} />
                    </>
                  )}
                </article>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}