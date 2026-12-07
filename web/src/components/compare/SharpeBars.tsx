import type { SharpeBar } from '@/api/types'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'
import { chrome, entityColor } from '@/theme/palette'

/**
 * Sharpe ranking, best on top (spec 008): horizontal bars from a zero line in the middle, each model
 * in its own colour, references in grey, the server's value text at the bar end. The scale is
 * symmetric around zero (spec 017), so a negative Sharpe always reads as "left of zero" and the
 * longest bar is never mistaken for the best. Bar lengths only scale the server's values.
 */
export function SharpeBars({ bars, basis }: { bars: SharpeBar[]; basis: 'net' | 'gross' }) {
  const theme = useUi((s) => s.theme)
  const c = chrome(theme)
  const vals = bars.map((b) => (typeof b.value.value === 'number' ? b.value.value : 0))
  const reach = Math.max(...vals.map((v) => Math.abs(v))) || 1
  const lo = -reach
  const span = 2 * reach
  const zero = 50
  return (
    <figure aria-label={`Sharpe ratio (${basis}) by model, best first`}>
      <ol className="space-y-2">
        {bars.map((b, i) => {
          const v = vals[i]
          const left = v >= 0 ? zero : ((v - lo) / span) * 100
          const width = (Math.abs(v) / span) * 100
          const color = b.reference ? (b.key === 'buy_and_hold' ? c.muted : c.axis) : entityColor(b.key, theme)
          return (
            <li key={b.key} className="grid grid-cols-[140px_minmax(0,1fr)_56px] items-center gap-3 text-sm">
              <span className={cn('truncate', b.reference ? 'text-muted' : 'text-ink')}>{b.label}</span>
              <span className="relative h-6 rounded-md bg-sunken" aria-hidden>
                <span className="absolute inset-y-0 w-px bg-[var(--axis)]" style={{ left: `${zero}%` }} />
                <span
                  className="absolute inset-y-1 rounded-[4px] transition-all duration-500"
                  style={{ left: `${left}%`, width: `${Math.max(width, 0.4)}%`, background: color }}
                />
              </span>
              <span className={cn('num text-right', b.value.tone === 'neg' ? 'text-neg' : b.value.tone === 'pos' ? 'text-pos' : 'text-muted')}>{b.value.text}</span>
            </li>
          )
        })}
      </ol>
      <figcaption className="mt-2 grid grid-cols-[140px_minmax(0,1fr)_56px] gap-3 text-[11px] text-muted">
        <span />
        <span className="grid grid-cols-3">
          <span>← worse</span>
          <span className="num text-center">0</span>
          <span className="text-right">better →</span>
        </span>
        <span />
      </figcaption>
    </figure>
  )
}
