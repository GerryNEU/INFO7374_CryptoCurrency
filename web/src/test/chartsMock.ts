/** A stand-in for lightweight-charts in jsdom (no canvas): records calls so tests can assert on them. */

import { vi } from 'vitest'

export interface MockSeries {
  data: unknown[]
  options: Record<string, unknown>
  setData: (d: unknown[]) => void
  applyOptions: (o: Record<string, unknown>) => void
  attachPrimitive: (p: unknown) => void
  createPriceLine: () => void
  priceToCoordinate: () => number
}

export interface MockChart {
  series: MockSeries[]
  ranges: unknown[]
  crosshair: unknown[]
  rangeHandlers: ((r: unknown) => void)[]
  crosshairHandlers: ((p: unknown) => void)[]
}

export const charts: MockChart[] = []

function makeSeries(options: Record<string, unknown>): MockSeries {
  const s: MockSeries = {
    data: [],
    options: { ...options },
    setData: (d) => { s.data = d },
    applyOptions: (o) => { Object.assign(s.options, o) },
    attachPrimitive: () => {},
    createPriceLine: () => {},
    priceToCoordinate: () => 0,
  }
  return s
}

export function createChart() {
  const rec: MockChart = { series: [], ranges: [], crosshair: [], rangeHandlers: [], crosshairHandlers: [] }
  charts.push(rec)
  const timeScale = {
    fitContent: vi.fn<() => void>(),
    setVisibleRange: (r: unknown) => rec.ranges.push(r),
    setVisibleLogicalRange: (r: unknown) => rec.ranges.push(r),
    getVisibleLogicalRange: () => ({ from: 0, to: 10 }),
    subscribeVisibleLogicalRangeChange: (h: (r: unknown) => void) => rec.rangeHandlers.push(h),
    unsubscribeVisibleLogicalRangeChange: () => {},
    subscribeVisibleTimeRangeChange: (h: (r: unknown) => void) => rec.rangeHandlers.push(h),
    unsubscribeVisibleTimeRangeChange: (h: (r: unknown) => void) => {
      rec.rangeHandlers = rec.rangeHandlers.filter((x) => x !== h)
    },
    getVisibleRange: () => null,
    timeToCoordinate: () => 0,
  }
  return {
    addSeries: (_def: unknown, options: Record<string, unknown> = {}) => {
      const s = makeSeries(options)
      rec.series.push(s)
      return s
    },
    timeScale: () => timeScale,
    subscribeCrosshairMove: (h: (p: unknown) => void) => rec.crosshairHandlers.push(h),
    unsubscribeCrosshairMove: (h: (p: unknown) => void) => {
      rec.crosshairHandlers = rec.crosshairHandlers.filter((x) => x !== h)
    },
    setCrosshairPosition: (...args: unknown[]) => rec.crosshair.push(args),
    clearCrosshairPosition: () => rec.crosshair.push('clear'),
    applyOptions: () => {},
    remove: () => {},
  }
}

export const LineSeries = 'Line'
export const BaselineSeries = 'Baseline'
export const AreaSeries = 'Area'
export const HistogramSeries = 'Histogram'
export const ColorType = { Solid: 'solid' }
export const CrosshairMode = { Normal: 0, Magnet: 1 }
export const LineStyle = { Solid: 0, Dotted: 1, Dashed: 2 }
export const LineType = { Simple: 0, WithSteps: 1 }
