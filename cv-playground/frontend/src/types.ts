export interface ParamSpec {
  name: string
  label?: string
  type: 'int' | 'float' | 'select'
  min?: number
  max?: number
  step?: number
  default?: number | string
  options?: string[]
  group?: string
}

export interface TaskMeta {
  id: string
  name: string
  project: string
  description: string
  params: ParamSpec[]
  input: string
  output: string
  result_tab?: 'auto' | 'input' | 'compare' | 'output'
  docs: Record<string, string>
}

export interface PipelineStep {
  title: string
  image: string
  params: Record<string, unknown>
}

export interface TaskResult {
  image: string | null
  data: Record<string, unknown>
  steps?: PipelineStep[]
  runtime?: {
    source: 'custom' | 'bundled'
    fallback: boolean
    message: string
  }
}

export interface ChannelStats {
  mean: number[]
  std: number[]
  min: number[]
  max: number[]
}

export interface AnalyzeResult {
  info: {
    width: number
    height: number
    channels: number
    dtype: string
    pixels: number
    bytes: number
  }
  stats: {
    bgr: ChannelStats
    hsv: ChannelStats
    gray: { mean: number; std: number; min: number; max: number }
    sharpness: number
  }
  histograms: Record<'gray' | 'b' | 'g' | 'r' | 'h' | 's' | 'v', number[]>
  channels: Record<'gray' | 'b' | 'g' | 'r' | 'h' | 's' | 'v', string>
}
