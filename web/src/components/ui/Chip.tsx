import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'

export function Chip({ children, accent, className }: { children: ReactNode; accent?: boolean; className?: string }) {
  return (
    <span
      className={cn(
        'num inline-flex h-6 items-center rounded-md border px-2 text-[11px] font-medium whitespace-nowrap',
        accent ? 'border-transparent bg-accent-soft text-accent-ink' : 'border-border bg-raised text-muted',
        className,
      )}
    >
      {children}
    </span>
  )
}
