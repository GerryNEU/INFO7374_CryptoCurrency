import { Select as S } from 'radix-ui'
import { Check, ChevronDown } from 'lucide-react'
import type { ReactNode } from 'react'
import { cn } from '@/lib/cn'

export interface SelectOption {
  value: string
  label: string
  hint?: ReactNode
}

interface Props {
  id: string
  label: string
  value: string
  options: SelectOption[]
  onChange: (value: string) => void
  invalid?: boolean
  'aria-describedby'?: string
}

export function Select({ id, label, value, options, onChange, invalid, ...rest }: Props) {
  return (
    <S.Root value={value} onValueChange={onChange}>
      <S.Trigger
        id={id}
        aria-label={label}
        aria-invalid={invalid || undefined}
        aria-describedby={rest['aria-describedby']}
        className={cn(
          'flex h-9 w-full items-center justify-between gap-2 rounded-lg border bg-sunken px-3 text-sm text-ink transition-colors hover:border-border-strong',
          invalid ? 'border-neg/60' : 'border-border',
        )}
      >
        <S.Value />
        <S.Icon>
          <ChevronDown className="size-4 text-muted" aria-hidden />
        </S.Icon>
      </S.Trigger>
      <S.Portal>
        <S.Content
          position="popper"
          sideOffset={6}
          className="z-50 max-h-[var(--radix-select-content-available-height)] min-w-[var(--radix-select-trigger-width)] overflow-hidden rounded-xl border border-border-strong bg-raised p-1 shadow-2xl"
        >
          <S.Viewport>
            {options.map((o) => (
              <S.Item
                key={o.value}
                value={o.value}
                className="relative flex cursor-default flex-col rounded-lg py-2 pr-8 pl-3 text-sm text-ink outline-none select-none data-[highlighted]:bg-accent-soft"
              >
                <S.ItemText>{o.label}</S.ItemText>
                {o.hint && <span className="text-xs text-muted">{o.hint}</span>}
                <S.ItemIndicator className="absolute top-2.5 right-2.5">
                  <Check className="size-4 text-accent-ink" aria-hidden />
                </S.ItemIndicator>
              </S.Item>
            ))}
          </S.Viewport>
        </S.Content>
      </S.Portal>
    </S.Root>
  )
}
