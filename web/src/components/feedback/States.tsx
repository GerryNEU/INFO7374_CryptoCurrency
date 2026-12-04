import type { LucideIcon } from 'lucide-react'
import type { ReactNode } from 'react'
import { CircleAlert } from 'lucide-react'

export function EmptyState({ icon: Icon, title, body, action }: { icon: LucideIcon; title: string; body?: ReactNode; action?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center px-6 py-14 text-center">
      <span className="mb-4 grid size-12 place-items-center rounded-2xl border border-border bg-raised text-accent-ink">
        <Icon className="size-5" aria-hidden />
      </span>
      <h2 className="text-base font-semibold text-ink">{title}</h2>
      {body && <div className="mt-1.5 max-w-md text-sm leading-relaxed text-muted">{body}</div>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}

export function ErrorState({ step, message, hint, action }: { step?: string; message: string; hint?: string | null; action?: ReactNode }) {
  return (
    <div role="alert" className="card flex gap-3 border-neg/35 px-5 py-4">
      <CircleAlert className="mt-0.5 size-5 shrink-0 text-neg" aria-label="Error" />
      <div className="min-w-0 flex-1">
        <p className="font-medium text-ink">
          {step && <span className="eyebrow mr-2 text-neg">{step}</span>}
          {message}
        </p>
        {hint && <p className="mt-1 text-sm text-muted">{hint}</p>}
        {action && <div className="mt-3">{action}</div>}
      </div>
    </div>
  )
}
