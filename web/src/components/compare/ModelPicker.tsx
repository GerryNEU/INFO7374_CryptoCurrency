import { Check } from 'lucide-react'
import type { Meta } from '@/api/types'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'
import { entityColor } from '@/theme/palette'

/** Multi-select model chips (each model keeps its colour); classifiers are offered, not preselected. */
export function ModelPicker({ meta, value, onChange, errors }: {
  meta: Meta
  value: string[]
  onChange: (models: string[]) => void
  errors?: string[]
}) {
  const theme = useUi((s) => s.theme)
  const toggle = (key: string) =>
    onChange(value.includes(key) ? value.filter((k) => k !== key) : meta.models.map((m) => m.key).filter((k) => k === key || value.includes(k)))
  return (
    <fieldset className="space-y-2" aria-describedby={errors?.length ? 'models-error' : undefined}>
      <legend className="mb-1.5 text-xs font-medium text-muted">Models to compare</legend>
      <div className="flex flex-wrap gap-1.5">
        {meta.models.map((m) => {
          const on = value.includes(m.key)
          return (
            <button
              key={m.key}
              type="button"
              role="checkbox"
              aria-checked={on}
              onClick={() => toggle(m.key)}
              className={cn(
                'inline-flex h-8 items-center gap-2 rounded-lg border px-2.5 text-xs font-medium transition-colors',
                on ? 'border-border-strong bg-raised text-ink' : 'border-border bg-sunken text-muted hover:text-ink',
              )}
            >
              <span aria-hidden className="grid size-3.5 place-items-center rounded-[4px] border" style={{ borderColor: entityColor(m.key, theme), background: on ? entityColor(m.key, theme) : 'transparent' }}>
                {on && <Check className="size-2.5 text-white" strokeWidth={3} />}
              </span>
              {m.label}
            </button>
          )
        })}
      </div>
      {errors?.length ? <p id="models-error" role="alert" className="text-xs text-neg">{errors.join(' ')}</p> : null}
    </fieldset>
  )
}
