export interface Preset {
  id: string
  label: string
  family: string
  default?: boolean
}

export interface ModelsResponse {
  presets: Preset[]
  device: string
}

export interface Detection {
  label: string
  conf: number
  xyxy: [number, number, number, number]
}

export interface CompareResult {
  model: string
  inference_ms: number | null
  annotated_jpeg_base64: string | null
  detections: Detection[]
  error: string | null
}

export interface SmokeResult {
  model: string
  load_ok: boolean
  load_ms: number | null
  infer_ok: boolean
  infer_ms: number | null
  num_detections: number
  error: string | null
}

export interface LiveFramePayload {
  jpeg_base64: string | null
  inference_ms: number | null
  fps: number
  num_detections: number
  detections: Detection[]
  error?: string
}