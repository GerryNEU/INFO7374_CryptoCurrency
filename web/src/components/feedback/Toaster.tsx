import { CircleCheck, CircleAlert, Info, TriangleAlert, X } from 'lucide-react'
import { cn } from '@/lib/cn'
import { useToasts } from '@/state/toasts'

const ICON = { info: Info, success: CircleCheck, warn: TriangleAlert, error: CircleAlert }
const INK = { info: 'text-accent-ink', success: 'text-pos', warn: 'text-warn', error: 'text-neg' }

export function Toaster() {
  const toasts = useToasts((s) => s.toasts)
  const dismiss = useToasts((s) => s.dismiss)
  return (
    <div aria-live="polite" role="status" className="pointer-events-none fixed right-4 bottom-4 z-[60] flex w-[min(380px,calc(100vw-2rem))] flex-col gap-2">
      {toasts.map((t) => {
        const Icon = ICON[t.tone]
        return (
          <div key={t.id} className="pointer-events-auto flex gap-3 rounded-xl border border-border-strong bg-raised px-4 py-3 text-sm shadow-2xl">
            <Icon className={cn('mt-0.5 size-4 shrink-0', INK[t.tone])} aria-hidden />
            <div className="min-w-0 flex-1">
              <p className="font-medium text-ink">{t.title}</p>
              {t.body && <p className="mt-0.5 text-xs text-muted">{t.body}</p>}
            </div>
            <button type="button" onClick={() => dismiss(t.id)} aria-label="Dismiss" className="text-muted hover:text-ink">
              <X className="size-4" aria-hidden />
            </button>
          </div>
        )
      })}
    </div>
  )
}
