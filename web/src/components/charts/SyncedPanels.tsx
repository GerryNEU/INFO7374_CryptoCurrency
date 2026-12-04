/**
 * Stacked panels that share one time range and one crosshair (FR-022): zooming or hovering any
 * panel moves the others to the same dates.
 */

import type { IRange, MouseEventParams, Time } from 'lightweight-charts'
import { useCallback, useMemo, useRef, type ReactNode } from 'react'
import type { Series } from '@/api/types'
import { TimeSeriesChart, type ChartHandle } from './TimeSeriesChart'
import type { ValueFormat } from './format'

export interface Panel {
  key: string
  title: ReactNode
  series: Series[]
  format: ValueFormat
  height: number
  baseline?: number
  ariaLabel: string
}

export function syncCharts(handles: (ChartHandle | null)[]): () => void {
  const live = handles.filter((h): h is ChartHandle => h !== null)
  let syncing = false
  const cleanups: (() => void)[] = []
  for (const source of live) {
    const onRange = (r: IRange<Time> | null) => {
      if (syncing || !r) return
      syncing = true
      for (const other of live) if (other !== source) other.chart.timeScale().setVisibleRange(r)
      syncing = false
    }
    const onMove = (p: MouseEventParams<Time>) => {
      for (const other of live) {
        if (other === source) continue
        if (!p.time) other.chart.clearCrosshairPosition()
        else other.chart.setCrosshairPosition(other.valueAt(String(p.time)) ?? 0, p.time, other.main)
      }
    }
    source.chart.timeScale().subscribeVisibleTimeRangeChange(onRange)
    source.chart.subscribeCrosshairMove(onMove)
    cleanups.push(() => {
      source.chart.timeScale().unsubscribeVisibleTimeRangeChange(onRange)
      source.chart.unsubscribeCrosshairMove(onMove)
    })
  }
  return () => cleanups.forEach((c) => c())
}

export function SyncedPanels({ panels }: { panels: Panel[] }) {
  const handles = useRef<(ChartHandle | null)[]>(panels.map(() => null))
  const unsync = useRef<() => void>(() => {})
  const resync = useCallback(() => {
    unsync.current()
    unsync.current = syncCharts(handles.current)
  }, [])
  const keys = panels.map((p) => p.key).join('|')
  const onReady = useMemo(
    () => keys.split('|').map((_, i) => (h: ChartHandle | null) => {
      handles.current[i] = h
      resync()
    }),
    [keys, resync],
  )
  return (
    <div className="space-y-4">
      {panels.map((p, i) => (
        <section key={p.key} className="card p-4">
          <h2 className="mb-2 text-sm font-medium text-ink">{p.title}</h2>
          <TimeSeriesChart series={p.series} format={p.format} height={p.height} baseline={p.baseline}
            ariaLabel={p.ariaLabel} onReady={onReady[i]} ranges={i === 0} />
        </section>
      ))}
    </div>
  )
}
