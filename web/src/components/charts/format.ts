/** Display formatting of raw chart values (tooltips and axes only; tables use the server's text). */

export type ValueFormat = 'pct' | 'price' | 'equity' | 'exposure' | 'plain'

export function formatValue(raw: number, format: ValueFormat, axis = false): string {
  if (!Number.isFinite(raw)) return 'n/a'
  const digits = format === 'pct' ? (axis ? 3 : 4) : 8
  const v = Math.abs(raw) < 10 ** -digits ? 0 : raw // never show "-0.0%"
  switch (format) {
    case 'pct':
      return `${(v * 100).toFixed(axis ? 1 : 2)}%`
    case 'price':
      return v.toLocaleString('en-US', { maximumFractionDigits: Math.abs(v) >= 100 ? 2 : 4 })
    case 'equity':
      return v.toFixed(axis ? 2 : 3)
    case 'exposure':
      return axis ? v.toFixed(1) : `${(v * 100).toFixed(0)}%`
    default:
      return v.toLocaleString('en-US', { maximumSignificantDigits: 4 })
  }
}
