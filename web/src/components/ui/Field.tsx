import type { ReactNode } from 'react'
import { CircleAlert } from 'lucide-react'

interface Props {
  id: string
  label: string
  errors?: string[]
  hint?: ReactNode
  children: ReactNode
  as?: 'label' | 'div'
}

/** A labelled control with its own error slot (FR-002: errors appear under the field they name). */
export function Field({ id, label, errors = [], hint, children, as = 'label' }: Props) {
  const Label = as
  return (
    <div className="space-y-1.5">
      <Label {...(as === 'label' ? { htmlFor: id } : { id: `${id}-label` })} className="block text-xs font-medium text-muted">
        {label}
      </Label>
      {children}
      {hint && !errors.length && <div className="text-xs leading-relaxed text-muted">{hint}</div>}
      {errors.length > 0 && (
        <p id={`${id}-error`} role="alert" className="flex gap-1.5 text-xs leading-relaxed text-neg">
          <CircleAlert className="mt-px size-3.5 shrink-0" aria-hidden />
          <span>{errors.join(' ')}</span>
        </p>
      )}
    </div>
  )
}
