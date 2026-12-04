import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'

export function Chip({ children, accent, className }: { children: ReactNode; accent?: boolean; className?: string }) {
  return (
    <span
      className={cn(
        'inline-flex h-6 items-center rounded-md border px-2 text-xs font-medium whitespace-nowrap',
        accent ? 'border-accent/40 bg-accent-soft text-accent-ink' : 'border-border bg-raised text-muted',
        className,
      )}
    >
      {children}
    </span>
  )
}
