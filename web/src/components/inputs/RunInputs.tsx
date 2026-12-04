import { Bitcoin, BrainCircuit, FlaskConical } from 'lucide-react'
import type { ReactNode } from 'react'
import type { Issue, Meta, RunRequest } from '@/api/types'
import { Field } from '@/components/ui/Field'
import { Segmented } from '@/components/ui/Segmented'
import { Select } from '@/components/ui/Select'
import { cn } from '@/lib/cn'
import { bySlot } from './fields'

function Section({ icon, title, children }: { icon: ReactNode; title: string; children: ReactNode }) {
  return (
    <fieldset className="space-y-3 border-t border-border pt-4 first:border-0 first:pt-0">
      <legend className="eyebrow mb-3 flex items-center gap-2">
        {icon}
        {title}
      </legend>
      {children}
    </fieldset>
  )
}

const TODAY = new Date().toISOString().slice(0, 10)

function DateInput({ id, label, value, onChange, invalid, describedBy }: {
  id: string; label: string; value: string; onChange: (v: string) => void; invalid: boolean; describedBy?: string
}) {
  return (
    <label className="block space-y-1" htmlFor={id}>
      <span className="text-[11px] text-muted">{label}</span>
      <input
        id={id}
        type="date"
        min="1990-01-01"
        max={TODAY}
        value={value}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        onChange={(e) => e.target.value && onChange(e.target.value)}
        className={cn('num h-9 w-full rounded-lg border bg-sunken px-2.5 text-sm text-ink [color-scheme:var(--scheme)]', invalid ? 'border-neg/60' : 'border-border')}
      />
    </label>
  )
}

/**
 * The run inputs (FR-001): coin, dates, model (with its note), target, horizon, scheme. Errors appear
 * under the control they name (FR-002). `showModel` is false on the Compare page.
 */
export function RunInputs({ meta, run, issues, onChange, showModel = true, footer }: {
  meta: Meta
  run: RunRequest
  issues: Issue[]
  onChange: (patch: Partial<RunRequest>) => void
  showModel?: boolean
  footer?: ReactNode
}) {
  const errs = bySlot(issues)
  const model = meta.models.find((m) => m.key === run.model)
  const classifier = showModel && model?.kind === 'classifier'
  const desc = (slot: string) => (errs[slot] ? `${slot}-error` : undefined)
  return (
    <div className="space-y-4">
      <Section icon={<Bitcoin className="size-3.5" aria-hidden />} title="Coin">
        <Field id="asset" label="Asset" errors={errs.asset}>
          <Select
            id="asset"
            label="Asset"
            value={run.ticker}
            invalid={!!errs.asset}
            aria-describedby={desc('asset')}
            options={meta.assets.map((a) => ({ value: a.ticker, label: `${a.name} (${a.ticker})` }))}
            onChange={(ticker) => onChange({ ticker })}
          />
        </Field>
        <Field id="dates" as="div" label="Period" errors={errs.dates} hint={`End date is inclusive; data from ${meta.holdout.cutoff} on are the locked final holdout.`}>
          <div className="grid grid-cols-2 gap-2" role="group" aria-labelledby="dates-label">
            <DateInput id="start" label="Start" value={run.start} invalid={!!errs.dates} describedBy={desc('dates')} onChange={(start) => onChange({ start })} />
            <DateInput id="end" label="End" value={run.end} invalid={!!errs.dates} describedBy={desc('dates')} onChange={(end) => onChange({ end })} />
          </div>
        </Field>
      </Section>
      <Section icon={<BrainCircuit className="size-3.5" aria-hidden />} title="Model">
        {showModel && (
          <Field id="model" label="Model" errors={errs.model} hint={model?.note}>
            <Select
              id="model"
              label="Model"
              value={run.model}
              invalid={!!errs.model}
              aria-describedby={desc('model')}
              options={meta.models.map((m) => ({ value: m.key, label: m.label, hint: m.kind === 'classifier' ? 'Direction classifier' : undefined }))}
              onChange={(m) => onChange({ model: m })}
            />
          </Field>
        )}
        <Field id="target" as="div" label="Target" errors={errs.target} hint={classifier ? 'Ignored for direction classifiers (target: direction).' : undefined}>
          <Segmented
            id="target"
            label="Target"
            value={run.target === 'direction' ? meta.defaults.target : run.target}
            options={meta.targets.map((t) => ({ value: t.key, label: t.label }))}
            onChange={(target) => onChange({ target })}
            disabled={classifier}
            aria-describedby={desc('target')}
          />
        </Field>
        <Field id="horizon" as="div" label="Horizon (days ahead)" errors={errs.horizon}>
          <Segmented
            id="horizon"
            label="Horizon (days ahead)"
            value={String(run.horizon)}
            options={meta.horizons.map((h) => ({ value: String(h), label: `${h} day${h > 1 ? 's' : ''}` }))}
            onChange={(h) => onChange({ horizon: Number(h) })}
            aria-describedby={desc('horizon')}
          />
        </Field>
      </Section>
      <Section icon={<FlaskConical className="size-3.5" aria-hidden />} title="Evaluation">
        <Field id="scheme" as="div" label="Evaluation scheme" errors={errs.scheme}>
          <Segmented
            id="scheme"
            label="Evaluation scheme"
            value={run.scheme}
            options={meta.schemes.map((s) => ({ value: s.key, label: s.label }))}
            onChange={(scheme) => onChange({ scheme })}
            aria-describedby={desc('scheme')}
          />
        </Field>
        {footer}
      </Section>
    </div>
  )
}

