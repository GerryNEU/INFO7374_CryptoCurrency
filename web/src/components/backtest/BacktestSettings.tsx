import { RotateCcw, SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { useKnobIssues } from '@/api/queries'
import type { Knobs, Meta } from '@/api/types'
import { bySlot } from '@/components/inputs/fields'
import { Button } from '@/components/ui/Button'
import { Field } from '@/components/ui/Field'
import { Segmented } from '@/components/ui/Segmented'
import { cn } from '@/lib/cn'

/** A number input that shows a fraction as a percentage (display only) and reports fractions. */
function PercentInput({ id, value, max, step, onChange, invalid, describedBy, scale = 100, digits = 3 }: {
  id: string; value: number; max: number; step: number; onChange: (v: number) => void
  invalid: boolean; describedBy?: string; scale?: number; digits?: number
}) {
  const shown = +(value * scale).toFixed(digits)
  const [text, setText] = useState(String(shown))
  const [prev, setPrev] = useState(shown)
  if (prev !== shown) {
    // the value changed from outside (Reset, URL): show it unless the user's text already means it
    setPrev(shown)
    if (Number(text) !== shown) setText(String(shown))
  }
  return (
    <div className="relative">
      <input
        id={id}
        type="number"
        inputMode="decimal"
        min={0}
        max={+(max * scale).toFixed(digits)}
        step={+(step * scale).toFixed(digits)}
        value={text}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        onChange={(e) => {
          setText(e.target.value)
          const n = Number(e.target.value)
          if (e.target.value !== '' && Number.isFinite(n)) onChange(+(n / scale).toFixed(12))
        }}
        className={cn('num h-9 w-full rounded-lg border bg-sunken pr-8 pl-3 text-sm text-ink', invalid ? 'border-neg/60' : 'border-border')}
      />
      {scale === 100 && <span aria-hidden className="pointer-events-none absolute top-1/2 right-3 -translate-y-1/2 text-xs text-muted">%</span>}
    </div>
  )
}

/**
 * Trading-rule settings shared by the Backtest and Compare pages (FR-014): defaults from
 * backtest.yaml, bounds and steps from app.yaml (via /api/meta), errors from /api/backtest/validate.
 */
export function BacktestSettings({ meta, knobs, onChange, onReset, first = false }: {
  meta: Meta
  knobs: Knobs
  onChange: (patch: Partial<Knobs>) => void
  onReset: () => void
  first?: boolean
}) {
  const issues = useKnobIssues(knobs).data?.issues ?? []
  const errs = bySlot(issues)
  const b = meta.backtest.bounds
  const desc = (slot: string) => (errs[slot] ? `${slot}-error` : undefined)
  return (
    <fieldset className={cn('space-y-3', !first && 'border-t border-border pt-4')}>
      <legend className="eyebrow mb-3 flex items-center gap-2">
        <SlidersHorizontal className="size-3.5" aria-hidden /> Backtest settings
      </legend>
      <Field id="signal_mode" as="div" label="Signal" errors={errs.signal_mode}>
        <Segmented id="signal_mode" label="Signal" value={knobs.signal_mode} onChange={(signal_mode) => onChange({ signal_mode })}
          options={meta.backtest.signal_modes.map((o) => ({ value: o.key, label: o.label }))} aria-describedby={desc('signal_mode')} />
      </Field>
      <Field id="fill" as="div" label="Fill" errors={errs.fill}>
        <Segmented id="fill" label="Fill" value={knobs.fill} onChange={(fill) => onChange({ fill })}
          options={meta.backtest.fills.map((o) => ({ value: o.key, label: o.label }))} aria-describedby={desc('fill')} />
      </Field>
      <div className="grid grid-cols-2 gap-2">
        <Field id="cost_per_side" label="Cost per side" errors={errs.cost_per_side}>
          <PercentInput id="cost_per_side" value={knobs.cost_per_side} max={b.max_cost_per_side} step={b.cost_step}
            invalid={!!errs.cost_per_side} describedBy={desc('cost_per_side')} onChange={(cost_per_side) => onChange({ cost_per_side })} />
        </Field>
        <Field id="dead_band" label="Dead band" errors={errs.dead_band}>
          <PercentInput id="dead_band" value={knobs.dead_band} max={b.max_dead_band} step={b.dead_band_step}
            invalid={!!errs.dead_band} describedBy={desc('dead_band')} onChange={(dead_band) => onChange({ dead_band })} />
        </Field>
      </div>
      <Field id="min_confidence" label="Minimum confidence (classifiers)" errors={errs.min_confidence}
        hint="Direction classifiers only: stay flat when the most likely class has a lower probability.">
        <PercentInput id="min_confidence" value={knobs.min_confidence} max={b.max_min_confidence} step={b.min_confidence_step}
          scale={1} digits={2} invalid={!!errs.min_confidence} describedBy={desc('min_confidence')}
          onChange={(min_confidence) => onChange({ min_confidence })} />
      </Field>
      <div className="flex items-center justify-between gap-2">
        <p className="text-[11px] leading-relaxed text-muted">{meta.backtest.fixed_caption}</p>
        <Button size="sm" variant="ghost" onClick={onReset}>
          <RotateCcw aria-hidden /> Reset
        </Button>
      </div>
    </fieldset>
  )
}

export function knobIssuesCount(issues: { field: string }[] | undefined): number {
  return issues?.length ?? 0
}
