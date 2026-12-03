import { useEffect, useState } from 'react'
import { TimerIcon, TriangleAlertIcon } from 'lucide-react'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { CameraCapture } from '@/components/camera-capture'
import { DropZone } from '@/components/drop-zone'
import { HistogramChart } from '@/components/histogram-chart'
import type { AnalyzeResult, ChannelStats } from '@/types'

const CHANNEL_COLORS = {
  b: '#3b82f6',
  g: '#22c55e',
  r: '#ef4444',
  h: '#d946ef',
  s: '#14b8a6',
  v: '#eab308',
  gray: '#9ca3af',
} as const

function fmtBytes(n: number) {
  if (n < 1024) return `${n} B`
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`
  return `${(n / 1024 / 1024).toFixed(2)} MB`
}

function StatItem({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col gap-0.5 rounded-lg border bg-muted/30 px-3 py-2">
      <span className="text-[11px] text-muted-foreground">{label}</span>
      <span className="truncate font-mono text-sm font-medium">{value}</span>
    </div>
  )
}

function ChannelCell({
  label,
  src,
  sub,
}: {
  label: string
  src: string
  sub?: string
}) {
  return (
    <figure className="flex min-w-0 flex-col gap-1.5">
      <div className="checkerboard aspect-[4/3] overflow-hidden rounded-lg border">
        <img src={src} alt={label} className="size-full object-contain" />
      </div>
      <figcaption className="flex items-baseline justify-between gap-2">
        <span className="truncate text-xs font-medium">{label}</span>
        {sub && (
          <span className="shrink-0 font-mono text-[11px] text-muted-foreground">
            {sub}
          </span>
        )}
      </figcaption>
    </figure>
  )
}

interface ChannelRow {
  name: string
  color: string
  stats: ChannelStats
  i: number
  note?: string
}

export function AnalyticsPanel({
  file,
  previewUrl,
  fileName,
  onFile,
  onClear,
}: {
  file: File | null
  previewUrl: string | null
  fileName?: string | null
  onFile: (f: File) => void
  onClear: () => void
}) {
  const [result, setResult] = useState<AnalyzeResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [elapsedMs, setElapsedMs] = useState<number | null>(null)
  const [cameraOpen, setCameraOpen] = useState(false)
  const [prevFile, setPrevFile] = useState(file)

  if (prevFile !== file) {
    setPrevFile(file)
    setResult(null)
    setError(null)
    setElapsedMs(null)
    setLoading(Boolean(file))
  }

  useEffect(() => {
    if (!file) return
    const ctl = new AbortController()
    const fd = new FormData()
    fd.append('file', file)
    const t0 = performance.now()
    fetch('/api/analyze', { method: 'POST', body: fd, signal: ctl.signal })
      .then(async (res) => {
        const body = await res.json().catch(() => null)
        if (!res.ok) throw new Error(body?.detail ?? `HTTP ${res.status}`)
        return body as AnalyzeResult
      })
      .then((body) => {
        setResult(body)
        setElapsedMs(performance.now() - t0)
      })
      .catch((e) => {
        if ((e as Error).name !== 'AbortError') {
          setResult(null)
          setError(e instanceof Error ? e.message : String(e))
        }
      })
      .finally(() => setLoading(false))
    return () => ctl.abort()
  }, [file])

  const img = (b64: string) => `data:image/png;base64,${b64}`

  return (
    <div className="flex flex-col gap-4">
      <Card>
        <CardHeader>
          <div className="flex items-center justify-between gap-3">
            <div className="flex flex-col gap-1">
              <CardTitle>Image analytics</CardTitle>
              <CardDescription>
                Drop an image to inspect its structure, channels and histograms.
              </CardDescription>
            </div>
            {elapsedMs != null && !loading && (
              <Badge variant="secondary" className="shrink-0 font-mono">
                <TimerIcon data-icon="inline-start" />
                {elapsedMs < 1000
                  ? `${Math.round(elapsedMs)} ms`
                  : `${(elapsedMs / 1000).toFixed(2)} s`}
              </Badge>
            )}
          </div>
        </CardHeader>
        <CardContent className="flex flex-col gap-3">
          {cameraOpen ? (
            <div className="h-72">
              <CameraCapture
                className="h-full w-full"
                onCapture={(f) => {
                  onFile(f)
                  setCameraOpen(false)
                }}
                onClose={() => setCameraOpen(false)}
              />
            </div>
          ) : (
            <DropZone
              previewUrl={previewUrl}
              fileName={fileName}
              onFile={onFile}
              onClear={onClear}
              onOpenCamera={() => setCameraOpen(true)}
              className="h-72 w-full"
            />
          )}
          {error && (
            <Alert variant="destructive">
              <TriangleAlertIcon />
              <AlertTitle>Analysis failed</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
        </CardContent>
      </Card>

      {loading && (
        <Card>
          <CardContent className="flex flex-col gap-3 pt-6">
            <Skeleton className="h-24 w-full" />
            <Skeleton className="h-40 w-full" />
          </CardContent>
        </Card>
      )}

      {result && file && (
        <>
          <Card>
            <CardHeader>
              <CardTitle>Overview</CardTitle>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
              <StatItem
                label="Dimensions"
                value={`${result.info.width} x ${result.info.height} px`}
              />
              <StatItem
                label="Aspect ratio"
                value={(result.info.width / result.info.height).toFixed(3)}
              />
              <StatItem
                label="Channels"
                value={`${result.info.channels} (BGR)`}
              />
              <StatItem label="dtype" value={result.info.dtype} />
              <StatItem
                label="Total pixels"
                value={result.info.pixels.toLocaleString('en-US')}
              />
              <StatItem
                label="Buffer size"
                value={fmtBytes(result.info.bytes)}
              />
              <StatItem
                label="Brightness (gray mean)"
                value={result.stats.gray.mean.toFixed(2)}
              />
              <StatItem
                label="Contrast (gray std)"
                value={result.stats.gray.std.toFixed(2)}
              />
              <StatItem
                label="Sharpness (Laplacian var)"
                value={result.stats.sharpness.toFixed(1)}
              />
              <StatItem label="File name" value={file.name} />
              <StatItem label="File size" value={fmtBytes(file.size)} />
              <StatItem
                label="File type"
                value={file.type || 'unknown'}
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Channels</CardTitle>
              <CardDescription>
                BGR channels shown tinted; HSV split into H (hue colorized), S
                and V (grayscale).
              </CardDescription>
            </CardHeader>
            <CardContent className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              {previewUrl && (
                <ChannelCell label="Original" src={previewUrl} />
              )}
              <ChannelCell
                label="Gray"
                src={img(result.channels.gray)}
                sub={`mean ${result.stats.gray.mean.toFixed(1)}`}
              />
              <ChannelCell
                label="Blue"
                src={img(result.channels.b)}
                sub={`mean ${result.stats.bgr.mean[0].toFixed(1)}`}
              />
              <ChannelCell
                label="Green"
                src={img(result.channels.g)}
                sub={`mean ${result.stats.bgr.mean[1].toFixed(1)}`}
              />
              <ChannelCell
                label="Red"
                src={img(result.channels.r)}
                sub={`mean ${result.stats.bgr.mean[2].toFixed(1)}`}
              />
              <ChannelCell
                label="Hue"
                src={img(result.channels.h)}
                sub={`mean ${result.stats.hsv.mean[0].toFixed(1)}`}
              />
              <ChannelCell
                label="Sat"
                src={img(result.channels.s)}
                sub={`mean ${result.stats.hsv.mean[1].toFixed(1)}`}
              />
              <ChannelCell
                label="Value"
                src={img(result.channels.v)}
                sub={`mean ${result.stats.hsv.mean[2].toFixed(1)}`}
              />
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Per-channel statistics</CardTitle>
            </CardHeader>
            <CardContent>
              <table className="w-full text-sm">
                <thead>
                  <tr className="border-b text-xs text-muted-foreground">
                    <th className="py-1.5 pr-4 text-left font-medium">
                      Channel
                    </th>
                    <th className="py-1.5 pr-4 text-right font-medium">Mean</th>
                    <th className="py-1.5 pr-4 text-right font-medium">Std</th>
                    <th className="py-1.5 pr-4 text-right font-medium">Min</th>
                    <th className="py-1.5 text-right font-medium">Max</th>
                  </tr>
                </thead>
                <tbody>
                  {(
                    [
                      { name: 'B', color: CHANNEL_COLORS.b, stats: result.stats.bgr, i: 0 },
                      { name: 'G', color: CHANNEL_COLORS.g, stats: result.stats.bgr, i: 1 },
                      { name: 'R', color: CHANNEL_COLORS.r, stats: result.stats.bgr, i: 2 },
                      { name: 'H', color: CHANNEL_COLORS.h, stats: result.stats.hsv, i: 0, note: '0-179' },
                      { name: 'S', color: CHANNEL_COLORS.s, stats: result.stats.hsv, i: 1 },
                      { name: 'V', color: CHANNEL_COLORS.v, stats: result.stats.hsv, i: 2 },
                    ] satisfies ChannelRow[]
                  ).map((row) => (
                    <tr key={row.name} className="border-b last:border-0">
                      <td className="py-1.5 pr-4">
                        <span className="flex items-center gap-2 font-medium">
                          <span
                            className="size-2 shrink-0 rounded-full"
                            style={{ backgroundColor: row.color }}
                          />
                          {row.name}
                          {row.note && (
                            <span className="font-mono text-[10px] text-muted-foreground">
                              {row.note}
                            </span>
                          )}
                        </span>
                      </td>
                      <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                        {row.stats.mean[row.i].toFixed(2)}
                      </td>
                      <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                        {row.stats.std[row.i].toFixed(2)}
                      </td>
                      <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                        {row.stats.min[row.i]}
                      </td>
                      <td className="py-1.5 text-right font-mono tabular-nums">
                        {row.stats.max[row.i]}
                      </td>
                    </tr>
                  ))}
                  <tr className="border-b last:border-0">
                    <td className="py-1.5 pr-4">
                      <span className="flex items-center gap-2 font-medium">
                        <span
                          className="size-2 shrink-0 rounded-full"
                          style={{ backgroundColor: CHANNEL_COLORS.gray }}
                        />
                        Gray
                      </span>
                    </td>
                    <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                      {result.stats.gray.mean.toFixed(2)}
                    </td>
                    <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                      {result.stats.gray.std.toFixed(2)}
                    </td>
                    <td className="py-1.5 pr-4 text-right font-mono tabular-nums">
                      {result.stats.gray.min}
                    </td>
                    <td className="py-1.5 text-right font-mono tabular-nums">
                      {result.stats.gray.max}
                    </td>
                  </tr>
                </tbody>
              </table>
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Histograms</CardTitle>
              <CardDescription>
                Pixel value distribution; H is binned over 0-179.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-3">
              <div className="flex flex-col gap-1.5">
                <p className="text-sm font-medium">Intensity</p>
                <HistogramChart
                  series={[
                    {
                      name: 'gray',
                      color: CHANNEL_COLORS.gray,
                      values: result.histograms.gray,
                    },
                  ]}
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <p className="text-sm font-medium">RGB</p>
                <HistogramChart
                  series={[
                    {
                      name: 'B',
                      color: CHANNEL_COLORS.b,
                      values: result.histograms.b,
                    },
                    {
                      name: 'G',
                      color: CHANNEL_COLORS.g,
                      values: result.histograms.g,
                    },
                    {
                      name: 'R',
                      color: CHANNEL_COLORS.r,
                      values: result.histograms.r,
                    },
                  ]}
                />
              </div>
              <div className="flex flex-col gap-1.5">
                <p className="text-sm font-medium">HSV</p>
                <HistogramChart
                  series={[
                    {
                      name: 'H (0-179)',
                      color: CHANNEL_COLORS.h,
                      values: result.histograms.h,
                    },
                    {
                      name: 'S',
                      color: CHANNEL_COLORS.s,
                      values: result.histograms.s,
                    },
                    {
                      name: 'V',
                      color: CHANNEL_COLORS.v,
                      values: result.histograms.v,
                    },
                  ]}
                />
              </div>
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}
