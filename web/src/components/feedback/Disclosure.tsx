import { ChevronDown } from 'lucide-react'
import { useId, useState, type ReactNode } from 'react'
import { cn } from '@/lib/cn'

/** A collapsible section (How to read, Data quality, Report). */
export function Disclosure({ title, icon, children, defaultOpen = false, meta }: {
  title: string
  icon?: ReactNode
  children: ReactNode
  defaultOpen?: boolean
  meta?: ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  const id = useId()
  return (
    <section className="card">
      <button
        type="button"
        aria-expanded={open}
        aria-controls={id}
        onClick={() => setOpen((o) => !o)}
        className="flex w-full items-center gap-2.5 px-4 py-3 text-left text-sm font-medium text-ink"
      >
        {icon}
        <span>{title}</span>
        {meta && <span className="text-xs font-normal text-muted">{meta}</span>}
        <ChevronDown className={cn('ml-auto size-4 text-muted transition-transform', open && 'rotate-180')} aria-hidden />
      </button>
      {open && (
        <div id={id} className="border-t border-border px-4 py-3">
          {children}
        </div>
      )}
    </section>
  )
}
