/**
 * Time-series chart on TradingView Lightweight Charts (spec 013 research R6, FR-022).
 *
 * Renders view-model Series from the API: lines, step lines, baseline areas, single markers and an
 * interval band. Colour comes from `color_key` through the theme palette (colour follows the entity).
 * Crosshair with a value legend, zoom and pan are built in. The chart only formats values for display;
 * every figure comes from the server.
 */

import {
  BaselineSeries,
  ColorType,
  createChart,
  CrosshairMode,
  LineSeries,
  LineStyle,
  LineType,
  type IChartApi,
  type ISeriesApi,
  type MouseEventParams,
  type SeriesType,
  type Time,
} from 'lightweight-charts'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { Series } from '@/api/types'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'
import { chrome, seriesStyle, withAlpha, type Theme } from '@/theme/palette'
import { BandPrimitive } from './bandPrimitive'
import { formatValue, type ValueFormat } from './format'

export interface ChartHandle {
  chart: IChartApi
  /** The series the crosshair snaps to when another panel drives it. */
  main: ISeriesApi<SeriesType>
  valueAt: (time: string) => number | null
}

interface Props {
  series: Series[]
  format: ValueFormat
  height?: number
  ariaLabel: string
  className?: string
  /** Show the legend with toggles above the plot (>= 2 series). */
  legend?: boolean
  baseline?: number
  onReady?: (handle: ChartHandle | null) => void
  fitContent?: boolean
  /** Range presets above the plot; the chart opens on `initialRange` (a preset key). */
  ranges?: boolean
  initialRange?: RangeKey
}

export type RangeKey = '3M' | '6M' | '1Y' | 'All'
const RANGE_DAYS: Record<RangeKey, number | null> = { '3M': 92, '6M': 183, '1Y': 365, All: null }

function shiftDays(iso: string, days: number): string {
  const d = new Date(`${iso}T00:00:00Z`)
  d.setUTCDate(d.getUTCDate() - days)
  return d.toISOString().slice(0, 10)
}

interface Hover {
  time: string
  values: { key: string; label: string; color: string; text: string }[]
}

function chartOptions(theme: Theme, format: ValueFormat) {
  const c = chrome(theme)
  return {
    autoSize: true,
    layout: {
      background: { type: ColorType.Solid, color: c.surface },
      textColor: c.muted,
      fontFamily: "'JetBrains Mono Variable', ui-monospace, monospace",
      fontSize: 11,
      attributionLogo: false,
    },
    grid: { vertLines: { visible: false }, horzLines: { color: c.grid } },
    rightPriceScale: { borderColor: c.ink, scaleMargins: { top: 0.08, bottom: 0.08 } },
    timeScale: { borderColor: c.ink, rightOffset: 4, minBarSpacing: 0.2 },
    crosshair: {
      mode: CrosshairMode.Normal,
      vertLine: { color: c.crosshair, width: 1 as const, style: LineStyle.Dashed, labelBackgroundColor: c.axis },
      horzLine: { color: c.crosshair, width: 1 as const, style: LineStyle.Dashed, labelBackgroundColor: c.axis },
    },
    localization: { priceFormatter: (v: number) => formatValue(v, format, true) },
  }
}

function toData(s: Series) {
  return (s.points ?? []).map(([t, v]) => (v === null ? { time: t as Time } : { time: t as Time, value: v }))
}

export function TimeSeriesChart({
  series, format, height = 380, ariaLabel, className, legend = true, baseline, onReady, fitContent = true,
  ranges = false, initialRange = 'All',
}: Props) {
  const [range, setRange] = useState<RangeKey>(initialRange)
  const chartRef = useRef<IChartApi | null>(null)
  const theme = useUi((s) => s.theme)
  const box = useRef<HTMLDivElement>(null)
  const [hidden, setHidden] = useState<Set<string>>(() => new Set(series.filter((s) => s.hidden).map((s) => s.key)))
  const [hover, setHover] = useState<Hover | null>(null)
  const hiddenRef = useRef(hidden)
  const apisRef = useRef(new Map<string, ISeriesApi<SeriesType>>())
  const plotted = useMemo(() => series.filter((s) => s.kind !== 'band'), [series])
  const band = useMemo(() => series.find((s) => s.kind === 'band'), [series])

  useEffect(() => {
    const el = box.current
    if (!el) return
    const chart = createChart(el, chartOptions(theme, format))
    const apis = new Map<string, ISeriesApi<SeriesType>>()
    apisRef.current = apis
    const lookup = new Map<string, Map<string, number>>()
    for (const s of plotted) {
      const st = { ...seriesStyle(s.color_key, theme), ...(s.dashed ? { dashed: true } : {}) }
      const common = { priceLineVisible: false, lastValueVisible: false, visible: !hiddenRef.current.has(s.key), title: '' }
      let api: ISeriesApi<SeriesType>
      if (s.kind === 'area') {
        api = chart.addSeries(BaselineSeries, {
          ...common,
          baseValue: { type: 'price', price: baseline ?? 0 },
          topLineColor: st.color, bottomLineColor: st.color, lineWidth: 2,
          topFillColor1: withAlpha(st.color, 0.04), topFillColor2: withAlpha(st.color, 0.04),
          bottomFillColor1: withAlpha(st.color, 0.05), bottomFillColor2: withAlpha(st.color, 0.28),
        })
      } else {
        api = chart.addSeries(LineSeries, {
          ...common,
          color: st.color,
          lineWidth: (s.kind === 'marker' ? 2 : st.width >= 2 ? 2 : 1) as 1 | 2,
          lineStyle: st.dashed ? LineStyle.Dashed : LineStyle.Solid,
          lineType: s.kind === 'step' ? LineType.WithSteps : LineType.Simple,
          lineVisible: s.kind !== 'marker',
          pointMarkersVisible: s.kind === 'marker',
          pointMarkersRadius: s.kind === 'marker' ? 5 : undefined,
          crosshairMarkerRadius: 4,
          crosshairMarkerBorderColor: chrome(theme).surface,
        })
      }
      api.setData(toData(s))
      apis.set(s.key, api)
      lookup.set(s.key, new Map((s.points ?? []).filter(([, v]) => v !== null).map(([t, v]) => [t, v as number])))
    }
    const main = apis.get('forecast') ?? apis.values().next().value
    let primitive: BandPrimitive | null = null
    if (band && main) {
      const pts = (band.band ?? [])
        .filter(([, lo, hi]) => lo !== null && hi !== null)
        .map(([t, lo, hi]) => ({ time: t as Time, lower: lo as number, upper: hi as number }))
      primitive = new BandPrimitive(pts, withAlpha(seriesStyle(band.color_key, theme).color, theme === 'dark' ? 0.13 : 0.14))
      main.attachPrimitive(primitive)
    }
    if (baseline !== undefined && main) {
      main.createPriceLine({ price: baseline, color: chrome(theme).axis, lineWidth: 1, lineStyle: LineStyle.Solid, axisLabelVisible: false, title: '' })
    }
    chartRef.current = chart
    if (fitContent) chart.timeScale().fitContent()

    const onMove = (p: MouseEventParams<Time>) => {
      if (!p.time) return setHover(null)
      const t = String(p.time)
      setHover({
        time: t,
        values: plotted
          .filter((s) => !hiddenRef.current.has(s.key))
          .map((s) => {
            const v = lookup.get(s.key)?.get(t)
            return { key: s.key, label: s.label, color: seriesStyle(s.color_key, theme).color, text: v === undefined ? '—' : formatValue(v, format) }
          }),
      })
    }
    chart.subscribeCrosshairMove(onMove)
    onReady?.(main ? { chart, main, valueAt: (t) => lookup.get(plotted.find((s) => apis.get(s.key) === main)?.key ?? '')?.get(t) ?? null } : null)
    return () => {
      onReady?.(null)
      chart.unsubscribeCrosshairMove(onMove)
      chartRef.current = null
      chart.remove()
    }
  }, [plotted, band, theme, format, baseline, fitContent, onReady])

  const [firstTime, lastTime] = useMemo(() => {
    const times = plotted.flatMap((s) => (s.points ?? []).map(([t]) => t))
    if (!times.length) return [null, null]
    return [times.reduce((m, t) => (t < m ? t : m)), times.reduce((m, t) => (t > m ? t : m))]
  }, [plotted])

  // Apply the selected range preset (after every rebuild too, e.g. a theme change).
  useEffect(() => {
    const chart = chartRef.current
    if (!ranges || !chart || !lastTime || !firstTime) return
    const days = RANGE_DAYS[range]
    if (days === null) chart.timeScale().fitContent()
    else {
      const from = shiftDays(lastTime, days)
      chart.timeScale().setVisibleRange({ from: (from < firstTime ? firstTime : from) as Time, to: lastTime as Time })
    }
  }, [range, ranges, lastTime, firstTime, plotted, theme])

  // Legend toggles change visibility without recreating the chart (zoom and pan are kept).
  useEffect(() => {
    hiddenRef.current = hidden
    for (const [key, api] of apisRef.current) api.applyOptions({ visible: !hidden.has(key) })
  }, [hidden])

  const toggle = (key: string) =>
    setHidden((prev) => {
      const next = new Set(prev)
      if (next.has(key)) next.delete(key)
      else next.add(key)
      return next
    })

  return (
    <figure className={cn('relative', className)} aria-label={ariaLabel}>
      {ranges && (
        <div className="absolute -top-10 right-0 flex gap-0.5 rounded-lg border border-border bg-sunken p-0.5" role="group" aria-label="Visible range">
          {(Object.keys(RANGE_DAYS) as RangeKey[]).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={range === k}
              onClick={() => setRange(k)}
              className={cn('num h-6 rounded-md px-2 text-[11px] font-medium transition-colors', range === k ? 'bg-raised text-ink shadow-[inset_0_0_0_1px_var(--border-strong)]' : 'text-muted hover:text-ink')}
            >
              {k}
            </button>
          ))}
        </div>
      )}
      {legend && plotted.length > 1 && (
        <div className="mb-2 flex flex-wrap items-center gap-x-1 gap-y-1" role="group" aria-label="Series">
          {plotted.map((s) => {
            const st = { ...seriesStyle(s.color_key, theme), ...(s.dashed ? { dashed: true } : {}) }
            const off = hidden.has(s.key)
            return (
              <button
                key={s.key}
                type="button"
                aria-pressed={!off}
                onClick={() => toggle(s.key)}
                className={cn('inline-flex h-7 items-center gap-2 rounded-md px-2 text-xs transition-colors hover:bg-raised', off ? 'text-muted line-through decoration-[var(--ink-faint)]' : 'text-ink')}
              >
                <span
                  aria-hidden
                  className="inline-block h-0.5 w-4 rounded-full"
                  style={{
                    background: off ? 'var(--ink-faint)' : st.dashed ? `repeating-linear-gradient(90deg, ${st.color} 0 4px, transparent 4px 7px)` : st.color,
                  }}
                />
                {s.label}
              </button>
            )
          })}
          {band && (
            <span className="inline-flex h-7 items-center gap-2 px-2 text-xs text-muted">
              <span aria-hidden className="inline-block size-3 rounded-sm" style={{ background: withAlpha(seriesStyle(band.color_key, theme).color, 0.3) }} />
              {band.label}
            </span>
          )}
        </div>
      )}
      <div className="relative">
        <div ref={box} style={{ height }} className="w-full" data-testid="chart-canvas" />
        {hover && (
          <div className="pointer-events-none absolute top-2 left-2 z-10 rounded-lg border border-border bg-raised/95 px-3 py-2 text-xs shadow-lg backdrop-blur" aria-hidden>
            <div className="num mb-1 text-muted">{hover.time}</div>
            {hover.values.map((v) => (
              <div key={v.key} className="flex items-center gap-2">
                <span className="inline-block size-2 rounded-full" style={{ background: v.color }} />
                <span className="text-muted">{v.label}</span>
                <span className="num ml-auto pl-3 text-ink">{v.text}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      <figcaption className="sr-only">{ariaLabel}</figcaption>
    </figure>
  )
}
