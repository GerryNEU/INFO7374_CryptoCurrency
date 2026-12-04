import { ToggleGroup } from 'radix-ui'
import { cn } from '@/lib/cn'

export interface SegmentedOption {
  value: string
  label: string
}

interface Props {
  label: string
  value: string
  options: SegmentedOption[]
  onChange: (value: string) => void
  id?: string
  disabled?: boolean
  className?: string
  'aria-describedby'?: string
}

/** Single-choice segmented control (keyboard: arrows move, Space/Enter select). */
export function Segmented({ label, value, options, onChange, id, disabled, className, ...rest }: Props) {
  return (
    <ToggleGroup.Root
      type="single"
      id={id}
      aria-label={label}
      aria-describedby={rest['aria-describedby']}
      value={value}
      disabled={disabled}
      onValueChange={(v) => v && onChange(v)}
      className={cn('grid auto-cols-fr grid-flow-col gap-1 rounded-lg border border-border bg-sunken p-1', className)}
    >
      {options.map((o) => (
        <ToggleGroup.Item
          key={o.value}
          value={o.value}
          className="h-7 rounded-md px-2 text-xs font-medium text-muted transition-colors hover:text-ink data-[state=on]:bg-raised data-[state=on]:text-ink data-[state=on]:shadow-[inset_0_0_0_1px_var(--border-strong)]"
        >
          {o.label}
        </ToggleGroup.Item>
      ))}
    </ToggleGroup.Root>
  )
}
