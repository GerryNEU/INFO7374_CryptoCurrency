import { describe, expect, it, vi } from 'vitest'
import { syncCharts } from './SyncedPanels'
import type { ChartHandle } from './TimeSeriesChart'

function fakeHandle(name: string) {
  const rangeHandlers: ((r: unknown) => void)[] = []
  const moveHandlers: ((p: unknown) => void)[] = []
  const timeScale = {
    setVisibleRange: vi.fn<(r: unknown) => void>(),
    subscribeVisibleTimeRangeChange: (h: (r: unknown) => void) => rangeHandlers.push(h),
    unsubscribeVisibleTimeRangeChange: vi.fn<() => void>(),
  }
  const chart = {
    timeScale: () => timeScale,
    subscribeCrosshairMove: (h: (p: unknown) => void) => moveHandlers.push(h),
    unsubscribeCrosshairMove: vi.fn<() => void>(),
    setCrosshairPosition: vi.fn<(...a: unknown[]) => void>(),
    clearCrosshairPosition: vi.fn<() => void>(),
  }
  const handle = { chart, main: { name }, valueAt: (t: string) => (t === '2026-01-02' ? 1.5 : null) } as unknown as ChartHandle
  return { handle, timeScale, chart, rangeHandlers, moveHandlers }
}

describe('syncCharts (FR-022)', () => {
  it('applies one panel’s range and crosshair to the others', () => {
    const [a, b, c] = [fakeHandle('a'), fakeHandle('b'), fakeHandle('c')]
    const unsync = syncCharts([a.handle, b.handle, c.handle])
    const range = { from: '2026-01-01', to: '2026-02-01' }
    a.rangeHandlers[0](range)
    expect(b.timeScale.setVisibleRange).toHaveBeenCalledWith(range)
    expect(c.timeScale.setVisibleRange).toHaveBeenCalledWith(range)
    expect(a.timeScale.setVisibleRange).not.toHaveBeenCalled()
    b.moveHandlers[0]({ time: '2026-01-02' })
    expect(a.chart.setCrosshairPosition).toHaveBeenCalledWith(1.5, '2026-01-02', a.handle.main)
    expect(c.chart.setCrosshairPosition).toHaveBeenCalled()
    b.moveHandlers[0]({ time: undefined })
    expect(a.chart.clearCrosshairPosition).toHaveBeenCalled()
    unsync()
    expect(a.timeScale.unsubscribeVisibleTimeRangeChange).toHaveBeenCalled()
  })

  it('ignores panels that are not mounted', () => {
    const a = fakeHandle('a')
    expect(() => syncCharts([a.handle, null, null])()).not.toThrow()
  })
})
