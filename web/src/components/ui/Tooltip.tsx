import { Tooltip as T } from 'radix-ui'
import type { ReactNode } from 'react'

export function TooltipProvider({ children }: { children: ReactNode }) {
  return <T.Provider delayDuration={200}>{children}</T.Provider>
}

export function Tooltip({ content, children }: { content: ReactNode; children: ReactNode }) {
  if (!content) return <>{children}</>
  return (
    <T.Root>
      <T.Trigger asChild>{children}</T.Trigger>
      <T.Portal>
        <T.Content sideOffset={6} className="z-50 max-w-xs rounded-lg border border-border-strong bg-raised px-3 py-2 text-xs leading-relaxed text-ink shadow-xl">
          {content}
          <T.Arrow className="fill-[var(--surface-raised)]" />
        </T.Content>
      </T.Portal>
    </T.Root>
  )
}
