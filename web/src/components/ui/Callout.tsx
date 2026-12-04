import { CircleAlert, Info, TriangleAlert } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'

const STYLES = {
  info: { box: 'border-accent/30 bg-accent-soft', icon: Info, ink: 'text-accent-ink', label: 'Note' },
  warn: { box: 'border-warn/35 bg-warn-soft', icon: TriangleAlert, ink: 'text-warn', label: 'Warning' },
  error: { box: 'border-neg/35 bg-neg-soft', icon: CircleAlert, ink: 'text-neg', label: 'Error' },
}

/** A status message: icon + label + text, never colour alone. */
export function Callout({ tone = 'info', title, children, action, className }: {
  tone?: keyof typeof STYLES
  title?: ReactNode
  children?: ReactNode
  action?: ReactNode
  className?: string
}) {
  const s = STYLES[tone]
  const Icon = s.icon
  return (
    <div role={tone === 'error' ? 'alert' : 'status'} className={cn('flex gap-3 rounded-xl border px-4 py-3 text-sm', s.box, className)}>
      <Icon className={cn('mt-0.5 size-4 shrink-0', s.ink)} aria-label={s.label} />
      <div className="min-w-0 flex-1 space-y-1">
        {title && <p className="font-medium text-ink">{title}</p>}
        {children && <div className="leading-relaxed text-muted">{children}</div>}
      </div>
      {action}
    </div>
  )
}
