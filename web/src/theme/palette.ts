/**
 * Series colours by entity (spec 013 contracts/ui.md "Visual system").
 *
 * Colour follows the entity, never its rank: each model keeps its slot (registry order, the same
 * order as src/app/theme.py ENTITY_ORDER) on every page. Reference series use neutral inks.
 * Broadsheet print palette, validated with the data-viz palette validator (adjacent pairs):
 *   paper on #ffffff: band, chroma, CVD (worst ΔE 9.8), normal-vision (21.4) PASS; the ochre slot is
 *   2.8:1, so every chart has a legend and the same figures are always in a table (relief rule).
 *   night on #121212: band, chroma, CVD (11.2), normal-vision (18.5) and 3:1 contrast PASS.
 */

export type Theme = 'dark' | 'light'

export const ENTITY_ORDER = ['garch', 'kalman', 'rnn', 'lstm', 'rnn_dir', 'lstm_dir'] as const
export const NAIVE_KEY = 'naive (baseline)'
export const BUY_HOLD_KEY = 'buy_and_hold'

const SERIES: Record<Theme, string[]> = {
  light: ['#0b62b0', '#d4572a', '#138a72', '#c49300', '#a3488f', '#3d8c2f'],
  dark: ['#4b9be6', '#e0703f', '#1fae92', '#c39508', '#c46bb2', '#5bb24a'],
}

export interface ChartChrome {
  surface: string
  ink: string
  muted: string
  grid: string
  axis: string
  crosshair: string
  pos: string
  neg: string
  bandFill: string
}

const CHROME: Record<Theme, ChartChrome> = {
  dark: {
    surface: '#141414', ink: '#ece9e2', muted: '#a8a49b', grid: '#232220', axis: '#6b675f',
    crosshair: '#8a857b', pos: '#5fc07a', neg: '#f07a6c', bandFill: 'rgba(75, 155, 230, 0.16)',
  },
  light: {
    surface: '#ffffff', ink: '#111111', muted: '#57534c', grid: '#ece9e2', axis: '#8a857b',
    crosshair: '#57534c', pos: '#0a7a3c', neg: '#b8332a', bandFill: 'rgba(11, 98, 176, 0.12)',
  },
}

/** Reference series: actual values and buy-and-hold in primary ink, naive in secondary ink. */
export interface SeriesStyle {
  color: string
  dashed: boolean
  width: number
}

export function chrome(theme: Theme): ChartChrome {
  return CHROME[theme]
}

export function seriesStyle(colorKey: string, theme: Theme): SeriesStyle {
  const c = CHROME[theme]
  if (colorKey === 'actual') return { color: c.ink, dashed: false, width: 1.5 }
  if (colorKey === NAIVE_KEY) return { color: c.muted, dashed: true, width: 1.5 }
  if (colorKey === BUY_HOLD_KEY) return { color: c.ink, dashed: true, width: 1.5 }
  const i = (ENTITY_ORDER as readonly string[]).indexOf(colorKey)
  if (i >= 0) return { color: SERIES[theme][i], dashed: false, width: 2 }
  return { color: c.muted, dashed: false, width: 2 } // unknown keys never get a cycled hue
}

export function entityColor(colorKey: string, theme: Theme): string {
  return seriesStyle(colorKey, theme).color
}

/** Translucent version of a hex colour for area fills. */
export function withAlpha(hex: string, alpha: number): string {
  const h = hex.replace('#', '')
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16))
  return `rgba(${r}, ${g}, ${b}, ${alpha})`
}

/** One-hue sequential ramp (blue, light → dark) for the confusion matrix. */
export const SEQUENTIAL: Record<Theme, string[]> = {
  light: ['#f4f2ec', '#d6e4f2', '#a9c7e6', '#6f9fd1', '#2f6fb0', '#0b4a86'],
  dark: ['#1c1c1c', '#14304d', '#1c4673', '#285f9a', '#3a7cc0', '#73b0ec'],
}
