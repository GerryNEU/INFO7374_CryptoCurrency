import { ArrowDownRight, ArrowUpRight, CircleHelp, Minus } from 'lucide-react'
import type { Kpi } from '@/api/types'
import { Tooltip } from '@/components/ui/Tooltip'
import { cn } from '@/lib/cn'
import { CountUp } from './CountUp'

/**
 * One KPI (mirrors st.metric): the server's value text, its delta text, and the delta colour from
 * `good` (green when the change is good, red when bad, grey when "same as").
 */
export function KpiCard({ kpi, accent }: { kpi: Kpi; accent?: boolean }) {
  const d = kpi.delta
  const tone = !d || d.good === null ? 'text-muted' : d.good ? 'text-pos' : 'text-neg'
  const Arrow = !d ? null : d.direction === 'up' ? ArrowUpRight : d.direction === 'down' ? ArrowDownRight : Minus
  return (
    <div
      className={cn(
        'card relative overflow-hidden px-4 py-3.5',
        accent && 'before:absolute before:inset-x-0 before:top-0 before:h-px before:bg-gradient-to-r before:from-transparent before:via-accent before:to-transparent',
      )}
    >
      <div className="flex items-center gap-1.5">
        <span className="eyebrow">{kpi.label}</span>
        {kpi.help && (
          <Tooltip content={kpi.help}>
            <button type="button" aria-label={`About ${kpi.label}`} className="text-faint hover:text-muted">
              <CircleHelp className="size-3.5" aria-hidden />
            </button>
          </Tooltip>
        )}
      </div>
      <div className="num mt-1.5 text-[26px] leading-none font-semibold tracking-tight text-ink">
        <CountUp text={kpi.value.text} value={typeof kpi.value.value === 'number' ? kpi.value.value : null} />
      </div>
      {d && Arrow && (
        <div className={cn('mt-2 flex items-center gap-1 text-xs font-medium', tone)}>
          <Arrow className="size-3.5" aria-hidden />
          <span>{d.text}</span>
        </div>
      )}
    </div>
  )
}

export function KpiStrip({ kpis, className }: { kpis: Kpi[]; className?: string }) {
  return (
    <div className={cn('grid grid-cols-2 gap-3 md:grid-cols-3', kpis.length === 4 && 'lg:grid-cols-4', kpis.length >= 5 && 'xl:grid-cols-5', className)}>
      {kpis.map((k, i) => (
        <KpiCard key={k.key} kpi={k} accent={i === 0} />
      ))}
    </div>
  )
}
