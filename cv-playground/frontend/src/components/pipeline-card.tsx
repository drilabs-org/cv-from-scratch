import { useState } from 'react'
import { DownloadIcon, WorkflowIcon } from 'lucide-react'
import { Button } from '@/components/ui/button'
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from '@/components/ui/card'
import type { PipelineStep } from '@/types'

const COLS = 4
const CELL_W = 460
const IMG_H = 320
const PAD = 16
const TITLE_H = 34
const PARAM_LINE_H = 18

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image()
    img.onload = () => resolve(img)
    img.onerror = reject
    img.src = src
  })
}

function formatParams(params: Record<string, unknown>): string[] {
  return Object.entries(params).map(([k, v]) => `${k} = ${String(v)}`)
}

async function exportPng(steps: PipelineStep[], name: string) {
  const images = await Promise.all(
    steps.map((s) => loadImage(`data:image/png;base64,${s.image}`)),
  )
  const cols = Math.min(COLS, steps.length)
  const rows = Math.ceil(steps.length / cols)
  const paramLines = steps.map((s) => formatParams(s.params))
  const maxLines = Math.max(1, ...paramLines.map((l) => l.length))
  const cellH = TITLE_H + IMG_H + maxLines * PARAM_LINE_H + PAD

  const canvas = document.createElement('canvas')
  canvas.width = cols * CELL_W
  canvas.height = rows * cellH
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.fillStyle = '#ffffff'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  ctx.textAlign = 'center'

  steps.forEach((s, i) => {
    const x = (i % cols) * CELL_W
    const y = Math.floor(i / cols) * cellH
    const img = images[i]

    ctx.fillStyle = '#111111'
    ctx.font = '600 15px system-ui, sans-serif'
    ctx.fillText(s.title, x + CELL_W / 2, y + 22)

    const scale = Math.min((CELL_W - 2 * PAD) / img.width, IMG_H / img.height)
    const dw = img.width * scale
    const dh = img.height * scale
    ctx.drawImage(
      img,
      x + (CELL_W - dw) / 2,
      y + TITLE_H + (IMG_H - dh) / 2,
      dw,
      dh,
    )

    ctx.fillStyle = '#555555'
    ctx.font = '12px ui-monospace, monospace'
    paramLines[i].forEach((line, j) => {
      ctx.fillText(line, x + CELL_W / 2, y + TITLE_H + IMG_H + 16 + j * PARAM_LINE_H)
    })
  })

  const a = document.createElement('a')
  a.href = canvas.toDataURL('image/png')
  a.download = `${name}-pipeline.png`
  a.click()
}

export function PipelineCard({
  steps,
  taskId,
}: {
  steps: PipelineStep[]
  taskId: string
}) {
  const [exporting, setExporting] = useState(false)
  const onExport = () => {
    setExporting(true)
    exportPng(steps, taskId).finally(() => setExporting(false))
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <WorkflowIcon className="size-4 text-muted-foreground" />
          Pipeline
        </CardTitle>
        <CardDescription>
          Every processing step with the config that produced it.
        </CardDescription>
        <CardAction>
          <Button
            variant="outline"
            size="sm"
            onClick={onExport}
            disabled={exporting}
          >
            <DownloadIcon data-icon="inline-start" />
            Export PNG
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
          {steps.map((s, i) => (
            <figure key={i} className="flex min-w-0 flex-col gap-1.5">
              <div className="checkerboard aspect-[4/3] overflow-hidden rounded-lg bg-neutral-950 ring-1 ring-foreground/10">
                <img
                  src={`data:image/png;base64,${s.image}`}
                  alt={s.title}
                  className="h-full w-full object-contain"
                  draggable={false}
                />
              </div>
              <figcaption className="text-xs leading-tight font-medium">
                {s.title}
              </figcaption>
              <div className="flex flex-col">
                {formatParams(s.params).map((line, j) => (
                  <span
                    key={j}
                    className="font-mono text-[11px] leading-tight text-muted-foreground"
                  >
                    {line}
                  </span>
                ))}
              </div>
            </figure>
          ))}
        </div>
      </CardContent>
    </Card>
  )
}
