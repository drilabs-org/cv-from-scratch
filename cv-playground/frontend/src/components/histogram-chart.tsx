export interface HistSeries {
  name: string
  color: string
  values: number[]
}

const W = 256
const H = 100

export function HistogramChart({
  series,
  xMax = '255',
  height = 96,
}: {
  series: HistSeries[]
  xMax?: string
  height?: number
}) {
  const max = Math.max(1, ...series.flatMap((s) => s.values))
  const points = (values: number[]) =>
    values
      .map(
        (v, i) =>
          `${((i / Math.max(1, values.length - 1)) * W).toFixed(1)},${(
            H - (v / max) * (H - 6) - 2
          ).toFixed(1)}`,
      )
      .join(' ')

  return (
    <div className="flex flex-col gap-1">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="w-full rounded-md bg-muted/40"
        style={{ height }}
        role="img"
      >
        {series.map((s) => {
          const pts = points(s.values)
          return (
            <g key={s.name}>
              <polygon
                points={`0,${H} ${pts} ${W},${H}`}
                fill={s.color}
                fillOpacity={0.12}
              />
              <polyline
                points={pts}
                fill="none"
                stroke={s.color}
                strokeWidth={1.4}
                strokeLinejoin="round"
              />
            </g>
          )
        })}
      </svg>
      <div className="flex items-center justify-between font-mono text-[10px] text-muted-foreground">
        <span>0</span>
        <span>{xMax}</span>
      </div>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-0.5">
        {series.map((s) => (
          <span
            key={s.name}
            className="flex items-center gap-1.5 text-[11px] text-muted-foreground"
          >
            <span
              className="size-2 shrink-0 rounded-full"
              style={{ backgroundColor: s.color }}
            />
            {s.name}
          </span>
        ))}
      </div>
    </div>
  )
}
