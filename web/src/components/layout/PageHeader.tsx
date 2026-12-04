import { History } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Header } from '@/api/types'
import { Chip } from '@/components/ui/Chip'

export function PageHeader({ header, eyebrow, stale, staleText, actions }: {
  header: Header
  eyebrow: string
  stale?: boolean
  staleText?: string
  actions?: ReactNode
}) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-3 border-b border-border pb-4">
      <div className="min-w-0 space-y-2">
        <p className="eyebrow">{eyebrow}</p>
        <h1 className="serif text-[30px] leading-tight font-bold tracking-tight text-ink">{header.title}</h1>
        <div className="flex flex-wrap gap-1.5">
          {header.chips.map((c, i) => (
            <Chip key={c} accent={i === 0}>
              {c}
            </Chip>
          ))}
        </div>
      </div>
      <div className="flex items-center gap-2">
        {stale && (
          <span role="status" className="inline-flex items-center gap-1.5 rounded-lg border border-warn/40 bg-warn-soft px-2.5 py-1.5 text-xs font-medium text-warn">
            <History className="size-3.5" aria-hidden />
            {staleText ?? 'Out of date'}
          </span>
        )}
        {actions}
      </div>
    </div>
  )
}
