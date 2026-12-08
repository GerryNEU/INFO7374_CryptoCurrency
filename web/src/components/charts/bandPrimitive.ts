/**
 * Forecast-interval band: fills between a lower and an upper value per day (spec 013 research R6).
 *
 * A series primitive (Lightweight Charts plugin API) attached to the forecast series, so it shares
 * that series' price scale and is drawn below the lines. It also feeds the autoscale (spec 017), so
 * the visible part of the band always fits in the pane instead of being clipped at the edges.
 */

import type {
  AutoscaleInfo,
  IPrimitivePaneRenderer,
  IPrimitivePaneView,
  ISeriesPrimitive,
  SeriesAttachedParameter,
  Time,
} from 'lightweight-charts'

type CanvasRenderingTarget2D = Parameters<IPrimitivePaneRenderer['draw']>[0]

/** Any chart time as seconds, so band days can be compared with the visible range. */
function toSeconds(t: Time): number {
  if (typeof t === 'number') return t
  if (typeof t === 'string') return Date.parse(t) / 1000
  return Date.UTC(t.year, t.month - 1, t.day) / 1000
}

export interface BandPoint {
  time: Time
  lower: number
  upper: number
}

class BandRenderer implements IPrimitivePaneRenderer {
  private readonly points: { x: number; lo: number; hi: number }[]
  private readonly fill: string

  constructor(points: { x: number; lo: number; hi: number }[], fill: string) {
    this.points = points
    this.fill = fill
  }

  draw(): void {}

  drawBackground(target: CanvasRenderingTarget2D): void {
    if (this.points.length < 2) return
    target.useBitmapCoordinateSpace(({ context: ctx, horizontalPixelRatio: hr, verticalPixelRatio: vr }) => {
      ctx.beginPath()
      this.points.forEach((p, i) => (i === 0 ? ctx.moveTo(p.x * hr, p.hi * vr) : ctx.lineTo(p.x * hr, p.hi * vr)))
      for (let i = this.points.length - 1; i >= 0; i -= 1) ctx.lineTo(this.points[i].x * hr, this.points[i].lo * vr)
      ctx.closePath()
      ctx.fillStyle = this.fill
      ctx.fill()
    })
  }
}

class BandView implements IPrimitivePaneView {
  private readonly source: BandPrimitive

  constructor(source: BandPrimitive) {
    this.source = source
  }

  zOrder() {
    return 'bottom' as const
  }

  renderer(): IPrimitivePaneRenderer | null {
    const p = this.source.param
    if (!p) return null
    const ts = p.chart.timeScale()
    const pts: { x: number; lo: number; hi: number }[] = []
    for (const b of this.source.data) {
      const x = ts.timeToCoordinate(b.time)
      const lo = p.series.priceToCoordinate(b.lower)
      const hi = p.series.priceToCoordinate(b.upper)
      if (x === null || lo === null || hi === null) continue
      pts.push({ x, lo, hi })
    }
    return new BandRenderer(pts, this.source.fill)
  }
}

export class BandPrimitive implements ISeriesPrimitive<Time> {
  param: SeriesAttachedParameter<Time> | null = null
  private readonly views: BandView[]

  data: BandPoint[]
  fill: string
  private secs: number[]

  constructor(data: BandPoint[], fill: string) {
    this.data = data
    this.fill = fill
    this.secs = data.map((b) => toSeconds(b.time))
    this.views = [new BandView(this)]
  }

  /** The band's low and high over the visible days, merged into the series' own autoscale range. */
  autoscaleInfo(): AutoscaleInfo | null {
    const range = this.param?.chart.timeScale().getVisibleRange()
    if (!range || this.data.length === 0) return null
    const from = toSeconds(range.from)
    const to = toSeconds(range.to)
    let lo = Infinity
    let hi = -Infinity
    for (let i = 0; i < this.data.length; i += 1) {
      const t = this.secs[i]
      if (t < from || t > to) continue
      const b = this.data[i]
      if (Number.isFinite(b.lower) && b.lower < lo) lo = b.lower
      if (Number.isFinite(b.upper) && b.upper > hi) hi = b.upper
    }
    return Number.isFinite(lo) && Number.isFinite(hi) ? { priceRange: { minValue: lo, maxValue: hi } } : null
  }

  attached(param: SeriesAttachedParameter<Time>): void {
    this.param = param
  }

  detached(): void {
    this.param = null
  }

  paneViews(): readonly IPrimitivePaneView[] {
    return this.views
  }

  update(data: BandPoint[], fill: string): void {
    this.data = data
    this.fill = fill
    this.secs = data.map((b) => toSeconds(b.time))
    this.param?.requestUpdate()
  }
}
