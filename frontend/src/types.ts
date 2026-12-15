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
  xyxy: [number, number, number, number] | number[]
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

/** Shared LibreYOLO predict knobs shown in the UI. */
export interface InferParams {
  conf: number
  iou: number
  /** null = model native size */
  imgsz: number | null
  maxDet: number
}

export const DEFAULT_INFER_PARAMS: InferParams = {
  conf: 0.25,
  iou: 0.45,
  imgsz: null,
  maxDet: 300,
}

export interface LiveStreamParams {
  /** Target send rate for camera JPEG frames */
  sendFps: number
  /** Max width of camera frames before send */
  maxFrameWidth: number
}

export const DEFAULT_LIVE_STREAM_PARAMS: LiveStreamParams = {
  sendFps: 12,
  maxFrameWidth: 640,
}
