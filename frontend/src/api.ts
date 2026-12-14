import type { CompareResult, ModelsResponse, SmokeResult } from './types'

export async function fetchModels(): Promise<ModelsResponse> {
  const r = await fetch('/api/models')
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function compare(
  image: File,
  models: string[],
  conf: number,
): Promise<{ results: CompareResult[] }> {
  const fd = new FormData()
  fd.append('image', image)
  fd.append('models', JSON.stringify(models))
  fd.append('conf', String(conf))
  const r = await fetch('/api/compare', { method: 'POST', body: fd })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}

export async function smoke(
  models: string[],
  conf: number,
  image?: File,
): Promise<{ results: SmokeResult[] }> {
  if (image) {
    const fd = new FormData()
    fd.append('models', JSON.stringify(models))
    fd.append('conf', String(conf))
    fd.append('image', image)
    const r = await fetch('/api/smoke', { method: 'POST', body: fd })
    if (!r.ok) throw new Error(await r.text())
    return r.json()
  }
  const r = await fetch('/api/smoke', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ models, conf }),
  })
  if (!r.ok) throw new Error(await r.text())
  return r.json()
}