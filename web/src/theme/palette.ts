/**
 * Series colours by entity (spec 013 contracts/ui.md "Visual system").
 *
 * Colour follows the entity, never its rank: each model keeps its slot (registry order, the same
 * order as src/app/theme.py ENTITY_ORDER) on every page. Reference series use neutral inks.
 * Validated with the data-viz palette validator (adjacent pairs):
 *   dark  on #10141b: band, chroma, CVD (worst ΔE 10.1), normal-vision (21.1) and 3:1 contrast PASS
 *   light on #ffffff: band, chroma, CVD (11.8), normal-vision (20.5) PASS; four slots < 3:1, so every
 *   chart has a legend and the same figures are always in a table (relief rule).
 */

export type Theme = 'dark' | 'light'

export const ENTITY_ORDER = ['garch', 'kalman', 'rnn', 'lstm', 'rnn_dir', 'lstm_dir'] as const
export const NAIVE_KEY = 'naive (baseline)'
export const BUY_HOLD_KEY = 'buy_and_hold'

const SERIES: Record<Theme, string[]> = {
  light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17'],
  dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23'],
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
    surface: '#10141b', ink: '#e6e9ef', muted: '#9aa3b2', grid: '#1c232e', axis: '#323c4b',
    crosshair: '#5f6878', pos: '#4fc76a', neg: '#f27575', bandFill: 'rgba(51, 140, 237, 0.16)',
  },
  light: {
    surface: '#ffffff', ink: '#151a22', muted: '#596273', grid: '#e9ecf1', axis: '#c2c9d3',
    crosshair: '#9aa2ae', pos: '#00701a', neg: '#b3261e', bandFill: 'rgba(37, 125, 224, 0.14)',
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
  light: ['#f6f8fb', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd'],
  dark: ['#161b24', '#0f2a4d', '#14407a', '#1b5aa8', '#2a78dc', '#5aa2f2'],
}
