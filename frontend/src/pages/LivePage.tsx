import { useCallback, useEffect, useRef, useState } from 'react'
import { liveWebSocketUrl, uploadLiveVideo } from '../api'
import { ImageLightbox } from '../components/ImageLightbox'
import { InferParamsPanel } from '../components/InferParamsPanel'
import { LiveStreamParamsPanel } from '../components/LiveStreamParamsPanel'
import { MetricsBar } from '../components/MetricsBar'
import { ModelPicker } from '../components/ModelPicker'
import type {
  InferParams,
  LiveFramePayload,
  LiveStreamParams,
  Preset,
} from '../types'
import { DEFAULT_INFER_PARAMS, DEFAULT_LIVE_STREAM_PARAMS } from '../types'

type SourceMode = 'camera' | 'video'
type RunState = 'idle' | 'starting' | 'running' | 'error'

const JPEG_QUALITY = 0.75

interface LivePageProps {
  presets: Preset[]
}

export function LivePage({ presets }: LivePageProps) {
  const defaultModel = presets.find((p) => p.default)?.id ?? presets[0]?.id ?? ''
  const [selected, setSelected] = useState<string[]>(defaultModel ? [defaultModel] : [])
  const [params, setParams] = useState<InferParams>(DEFAULT_INFER_PARAMS)
  const [streamParams, setStreamParams] = useState<LiveStreamParams>(
    DEFAULT_LIVE_STREAM_PARAMS,
  )
  const [source, setSource] = useState<SourceMode>('camera')
  const [videoFile, setVideoFile] = useState<File | null>(null)
  const [runState, setRunState] = useState<RunState>('idle')
  const [errorMsg, setErrorMsg] = useState('')
  const [frameSrc, setFrameSrc] = useState<string | null>(null)
  const [inferenceMs, setInferenceMs] = useState<number | null>(null)
  const [detectionCount, setDetectionCount] = useState(0)
  const [fps, setFps] = useState<number | null>(null)
  const [lightbox, setLightbox] = useState(false)

  const wsRef = useRef<WebSocket | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const sendTimerRef = useRef<ReturnType<typeof setInterval> | null>(null)
  const sendInFlightRef = useRef(false)
  const streamParamsRef = useRef(streamParams)
  streamParamsRef.current = streamParams

  const model = selected[0] ?? ''

  const cleanup = useCallback(() => {
    if (sendTimerRef.current) {
      clearInterval(sendTimerRef.current)
      sendTimerRef.current = null
    }
    sendInFlightRef.current = false
    if (wsRef.current) {
      const ws = wsRef.current
      wsRef.current = null
      if (ws.readyState === WebSocket.OPEN) {
        try {
          ws.send(JSON.stringify({ type: 'stop' }))
        } catch {
          /* ignore */
        }
        ws.close()
      } else if (ws.readyState === WebSocket.CONNECTING) {
        ws.close()
      }
    }
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
  }, [])

  useEffect(() => () => cleanup(), [cleanup])

  const applyFrame = (msg: LiveFramePayload) => {
    if (msg.error && !msg.jpeg_base64) {
      setErrorMsg(msg.error)
      setRunState('error')
      cleanup()
      return
    }
    if (msg.jpeg_base64) {
      setFrameSrc(`data:image/jpeg;base64,${msg.jpeg_base64}`)
    }
    setInferenceMs(msg.inference_ms)
    setDetectionCount(msg.num_detections)
    setFps(msg.fps)
    if (msg.error) {
      setErrorMsg(msg.error)
    }
  }

  const startCameraPump = useCallback((ws: WebSocket) => {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas) return

    const pump = () => {
      if (sendInFlightRef.current || ws.readyState !== WebSocket.OPEN) return
      if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return

      const vw = video.videoWidth
      const vh = video.videoHeight
      if (!vw || !vh) return

      const maxW = streamParamsRef.current.maxFrameWidth
      const scale = Math.min(1, maxW / vw)
      const w = Math.round(vw * scale)
      const h = Math.round(vh * scale)
      canvas.width = w
      canvas.height = h
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.drawImage(video, 0, 0, w, h)

      sendInFlightRef.current = true
      canvas.toBlob(
        (blob) => {
          sendInFlightRef.current = false
          if (blob && ws.readyState === WebSocket.OPEN) {
            ws.send(blob)
          }
        },
        'image/jpeg',
        JPEG_QUALITY,
      )
    }

    const intervalMs = Math.max(33, Math.round(1000 / streamParamsRef.current.sendFps))
    sendTimerRef.current = setInterval(pump, intervalMs)
  }, [])

  const startSession = async () => {
    if (!model) {
      setErrorMsg('モデルを1つ選択してください。')
      setRunState('error')
      return
    }
    if (source === 'video' && !videoFile) {
      setErrorMsg('動画ファイルを選択してください。')
      setRunState('error')
      return
    }

    cleanup()
    setErrorMsg('')
    setFrameSrc(null)
    setInferenceMs(null)
    setDetectionCount(0)
    setFps(null)
    setRunState('starting')

    try {
      let uploadId: string | undefined
      if (source === 'video' && videoFile) {
        const up = await uploadLiveVideo(videoFile)
        uploadId = up.upload_id
      }

      if (source === 'camera') {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: 'environment' },
          audio: false,
        })
        streamRef.current = stream
        const video = videoRef.current
        if (video) {
          video.srcObject = stream
          await video.play()
        }
      }

      const ws = new WebSocket(liveWebSocketUrl())
      wsRef.current = ws

      await new Promise<void>((resolve, reject) => {
        const onOpen = () => {
          ws.removeEventListener('error', onErr)
          resolve()
        }
        const onErr = () => {
          ws.removeEventListener('open', onOpen)
          reject(new Error('WebSocket 接続に失敗しました'))
        }
        ws.addEventListener('open', onOpen, { once: true })
        ws.addEventListener('error', onErr, { once: true })
      })

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data as string) as LiveFramePayload
          if (msg.error === 'Live session already active') {
            setErrorMsg('別のライブセッションが実行中です。')
            setRunState('error')
            cleanup()
            return
          }
          applyFrame(msg)
        } catch {
          /* ignore non-JSON */
        }
      }

      ws.onclose = () => {
        setRunState((prev) =>
          prev === 'starting' || prev === 'running' ? 'idle' : prev,
        )
        cleanup()
      }

      const startPayload: Record<string, unknown> = {
        type: 'start',
        model,
        conf: params.conf,
        iou: params.iou,
        max_det: params.maxDet,
        source,
      }
      if (params.imgsz != null) {
        startPayload.imgsz = params.imgsz
      }
      if (source === 'video' && uploadId) {
        startPayload.upload_id = uploadId
      }
      ws.send(JSON.stringify(startPayload))

      if (source === 'camera') {
        startCameraPump(ws)
      }

      setRunState('running')
    } catch (e) {
      cleanup()
      setErrorMsg(e instanceof Error ? e.message : String(e))
      setRunState('error')
    }
  }

  const stopSession = () => {
    cleanup()
    setRunState('idle')
  }

  const busy = runState === 'starting' || runState === 'running'

  return (
    <div className="animate-fade-in space-y-6">
      <p className="text-sm" style={{ color: 'var(--text-muted)' }}>
        カメラまたは動画でリアルタイム検出を確認します。同時に1セッションのみ実行できます。
      </p>

      <div className="grid gap-6 lg:grid-cols-[300px_1fr]">
        <aside className="space-y-4">
          <ModelPicker
            presets={presets}
            selected={selected}
            onChange={setSelected}
            disabled={busy}
          />
          <fieldset className="space-y-2 text-sm" style={{ color: 'var(--text-muted)' }}>
            <legend className="font-medium">入力ソース</legend>
            <label className="flex cursor-pointer items-center gap-2">
              <input
                type="radio"
                name="live-source"
                checked={source === 'camera'}
                disabled={busy}
                onChange={() => setSource('camera')}
                className="accent-teal-500"
              />
              カメラ
            </label>
            <label className="flex cursor-pointer items-center gap-2">
              <input
                type="radio"
                name="live-source"
                checked={source === 'video'}
                disabled={busy}
                onChange={() => setSource('video')}
                className="accent-teal-500"
              />
              動画ファイル
            </label>
          </fieldset>
          {source === 'video' && (
            <label className="block text-sm" style={{ color: 'var(--text-muted)' }}>
              動画（MP4 など）
              <input
                type="file"
                accept="video/*"
                disabled={busy}
                className="mt-1 block w-full text-xs"
                onChange={(e) => setVideoFile(e.target.files?.[0] ?? null)}
              />
            </label>
          )}
          <InferParamsPanel value={params} onChange={setParams} disabled={busy} />
          {source === 'camera' && (
            <LiveStreamParamsPanel
              value={streamParams}
              onChange={setStreamParams}
              disabled={busy}
            />
          )}
          {selected.length > 1 && (
            <p className="text-xs" style={{ color: 'var(--danger)' }}>
              ライブでは先頭のモデル ({model}) のみ使用します。
            </p>
          )}
        </aside>

        <div className="space-y-4">
          <LiveControls busy={busy} onStart={startSession} onStop={stopSession} runState={runState} />

          {runState === 'starting' && (
            <p style={{ color: 'var(--accent)' }}>セッション開始中…</p>
          )}

          {runState === 'error' && errorMsg && (
            <p className="text-sm" style={{ color: 'var(--danger)' }}>
              エラー: {errorMsg}
            </p>
          )}

          <div
            className="min-h-[240px] rounded-lg border p-4"
            style={{ borderColor: 'var(--panel-border)', background: 'var(--panel)' }}
          >
            {frameSrc ? (
              <button
                type="button"
                className="group relative mx-auto block w-full"
                onClick={() => setLightbox(true)}
                title="クリックで拡大"
              >
                <img
                  src={frameSrc}
                  alt="ライブ注釈プレビュー"
                  className="mx-auto max-h-[420px] w-full rounded object-contain transition-opacity group-hover:opacity-90"
                />
                <span
                  className="pointer-events-none absolute bottom-2 right-2 rounded px-2 py-0.5 text-[10px] opacity-80"
                  style={{ background: 'rgba(15,20,25,0.75)', color: 'var(--text)' }}
                >
                  クリックで拡大
                </span>
              </button>
            ) : (
              <p className="text-center text-sm" style={{ color: 'var(--text-muted)' }}>
                {busy ? 'フレーム待機中…' : '開始すると注釈付きフレームが表示されます。'}
              </p>
            )}
          </div>
          <ImageLightbox
            open={lightbox}
            src={frameSrc}
            title="ライブ注釈"
            onClose={() => setLightbox(false)}
          />

          <div className="flex flex-wrap items-center gap-3">
            <MetricsBar inferenceMs={inferenceMs} detectionCount={detectionCount} />
            {fps != null && fps > 0 && (
              <span
                className="rounded border px-3 py-2 text-xs"
                style={{
                  borderColor: 'var(--panel-border)',
                  fontFamily: 'var(--font-mono)',
                  color: 'var(--text-muted)',
                }}
              >
                FPS:{' '}
                <strong style={{ color: 'var(--accent)' }}>{fps.toFixed(1)}</strong>
              </span>
            )}
          </div>

          <video ref={videoRef} playsInline muted className="hidden" />
          <canvas ref={canvasRef} className="hidden" aria-hidden />
        </div>
      </div>
    </div>
  )
}

function LiveControls(props: {
  busy: boolean
  runState: RunState
  onStart: () => void
  onStop: () => void
}) {
  const { busy, runState, onStart, onStop } = props
  return (
    <div className="flex flex-wrap gap-2">
      <button
        type="button"
        disabled={busy}
        onClick={onStart}
        className="rounded px-4 py-2 text-sm font-semibold transition-opacity disabled:opacity-40"
        style={{ background: 'var(--accent)', color: 'var(--bg)' }}
      >
        {runState === 'starting' ? '開始中…' : 'ライブ開始'}
      </button>
      <button
        type="button"
        disabled={!busy}
        onClick={onStop}
        className="rounded border px-4 py-2 text-sm font-medium transition-opacity disabled:opacity-40"
        style={{ borderColor: 'var(--panel-border)', color: 'var(--text)' }}
      >
        停止
      </button>
    </div>
  )
}
