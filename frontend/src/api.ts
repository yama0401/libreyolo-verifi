import type { CompareResult, InferParams, ModelsResponse, SmokeResult } from './types'

export async function fetchModels(): Promise<ModelsResponse> {
  const r = await fetch('/api/models')
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

function appendInferParams(fd: FormData, params: InferParams) {
  fd.append('conf', String(params.conf))
  fd.append('iou', String(params.iou))
  if (params.imgsz != null) fd.append('imgsz', String(params.imgsz))
  fd.append('max_det', String(params.maxDet))
}

export async function compare(
  image: File,
  models: string[],
  params: InferParams,
): Promise<{ results: CompareResult[] }> {
  const fd = new FormData()
  fd.append('image', image)
  fd.append('models', JSON.stringify(models))
  appendInferParams(fd, params)
  const r = await fetch('/api/compare', { method: 'POST', body: fd })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function smoke(
  models: string[],
  params: InferParams,
  image?: File,
): Promise<{ results: SmokeResult[] }> {
  if (image) {
    const fd = new FormData()
    fd.append('models', JSON.stringify(models))
    appendInferParams(fd, params)
    fd.append('image', image)
    const r = await fetch('/api/smoke', { method: 'POST', body: fd })
    if (!r.ok) throw new Error(await r.text())
    return r.json()
  }
  const r = await fetch('/api/smoke', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      models,
      conf: params.conf,
      iou: params.iou,
      imgsz: params.imgsz,
      max_det: params.maxDet,
    }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

/** WebSocket URL for live inference (via Vite / reverse-proxy host). */
export function liveWebSocketUrl(): string {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  return `${proto}://${location.host}/api/live`
}

export async function uploadLiveVideo(video: File): Promise<{ upload_id: string }> {
  const fd = new FormData()
  fd.append('video', video)
  const r = await fetch('/api/live/upload', { method: 'POST', body: fd })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}
