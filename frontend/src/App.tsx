import { useEffect, useState } from 'react'
import { fetchModels } from './api'
import { ComparePage } from './pages/ComparePage'
import { LivePage } from './pages/LivePage'
import { SmokePage } from './pages/SmokePage'
import type { Preset } from './types'

type Tab = 'compare' | 'smoke' | 'live'

function App() {
  const [tab, setTab] = useState<Tab>('compare')
  const [presets, setPresets] = useState<Preset[]>([])
  const [device, setDevice] = useState<string>('')
  const [bootError, setBootError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const data = await fetchModels()
        if (!cancelled) {
          setPresets(data.presets)
          setDevice(data.device)
        }
      } catch (e) {
        if (!cancelled) {
          setBootError(e instanceof Error ? e.message : String(e))
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  const tabClass = (t: Tab) =>
    `border-b-2 px-4 py-2 text-sm font-medium transition-colors ${
      tab === t ? 'tab-active' : 'border-transparent'
    }`

  return (
    <div className="mx-auto min-h-screen max-w-6xl px-4 py-8">
      <header className="mb-8 border-b pb-6" style={{ borderColor: 'var(--panel-border)' }}>
        <h1 className="text-3xl font-bold tracking-tight md:text-4xl" style={{ color: 'var(--text)' }}>
          LibreYOLO <span style={{ color: 'var(--accent)' }}>Verifier</span>
        </h1>
        <p className="mt-2 text-sm" style={{ color: 'var(--text-muted)' }}>
          モデル比較・スモークテスト・ライブ検証 — 産業ラボ向け UI
        </p>
        {device && (
          <p
            className="mt-1 text-xs"
            style={{ color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}
          >
            デバイス: {device}
          </p>
        )}
      </header>

      <nav className="mb-6 flex gap-1" role="tablist">
        <button type="button" role="tab" aria-selected={tab === 'compare'} className={tabClass('compare')} onClick={() => setTab('compare')}>
          比較
        </button>
        <button type="button" role="tab" aria-selected={tab === 'smoke'} className={tabClass('smoke')} onClick={() => setTab('smoke')}>
          スモークテスト
        </button>
        <button type="button" role="tab" aria-selected={tab === 'live'} className={tabClass('live')} onClick={() => setTab('live')}>
          ライブ
        </button>
      </nav>

      {loading && <p style={{ color: 'var(--accent)' }}>モデル一覧を取得中…</p>}

      {bootError && (
        <p className="mb-4 text-sm" style={{ color: 'var(--danger)' }}>
          API エラー: {bootError}（バックエンドが 8765 で起動しているか確認してください）
        </p>
      )}

      {!loading && !bootError && (
        <main key={tab} className="animate-fade-in">
          {tab === 'compare' && <ComparePage presets={presets} />}
          {tab === 'smoke' && <SmokePage presets={presets} />}
          {tab === 'live' && <LivePage presets={presets} />}
        </main>
      )}
    </div>
  )
}

export default App