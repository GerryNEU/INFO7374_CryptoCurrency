import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'

export function Chip({ children, accent, className }: { children: ReactNode; accent?: boolean; className?: string }) {
  return (
    <span
      className={cn(
        'inline-flex h-6 items-center border px-2 text-xs font-medium whitespace-nowrap',
        accent ? 'border-rule bg-ink text-surface' : 'border-border bg-surface text-muted',
        className,
      )}
    >
      {children}
    </span>
  )
}
