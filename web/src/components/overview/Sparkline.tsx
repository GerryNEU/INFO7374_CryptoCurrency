import { useId } from 'react'

/** A small inline SVG line of closes (display only: it scales the server's points to the box). */
export function Sparkline({ points, color, label, height = 56 }: { points: [string, number][]; color: string; label: string; height?: number }) {
  const id = useId()
  if (points.length < 2) return <div style={{ height }} />
  const W = 240
  const ys = points.map((p) => p[1])
  const lo = Math.min(...ys)
  const hi = Math.max(...ys)
  const span = hi - lo || 1
  const xy = points.map((p, i) => [(i / (points.length - 1)) * W, height - 4 - ((p[1] - lo) / span) * (height - 8)] as const)
  const line = xy.map(([x, y], i) => `${i ? 'L' : 'M'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ')
  const area = `${line} L${W},${height} L0,${height} Z`
  return (
    <svg viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" className="block w-full" style={{ height }} role="img" aria-label={label}>
      <defs>
        <linearGradient id={id} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0" stopColor={color} stopOpacity="0.28" />
          <stop offset="1" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={`url(#${id})`} />
      <path d={line} fill="none" stroke={color} strokeWidth="1.75" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
    </svg>
  )
}
