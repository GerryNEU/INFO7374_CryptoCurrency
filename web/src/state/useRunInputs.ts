/**
 * Inputs in the URL query (spec 013 contracts/ui.md "Routes and URL state").
 *
 * Every page reads the same query string: run inputs, backtest knobs (fractions), compare models and
 * the net/gross basis. Missing values fall back to /api/meta defaults, so a quick-start link with only
 * ?ticker=… is complete. The navigation keeps the query, which is how Backtest and Compare share knobs.
 */

import { useCallback, useMemo } from 'react'
import { useSearchParams } from 'react-router'
import type { ComparisonBody, Knobs, Meta, RunRequest } from '@/api/types'

const RUN_KEYS = ['ticker', 'start', 'end', 'model', 'target', 'horizon', 'scheme'] as const
const KNOB_KEYS = ['signal_mode', 'dead_band', 'fill', 'cost_per_side', 'min_confidence'] as const

export interface Inputs {
  run: RunRequest
  knobs: Knobs
  models: string[]
  basis: 'net' | 'gross'
}

function num(v: string | null, fallback: number): number {
  if (v === null || v === '') return fallback
  const n = Number(v)
  return Number.isFinite(n) ? n : fallback
}

export function readInputs(params: URLSearchParams, meta: Meta): Inputs {
  const d = meta.defaults
  const k = meta.backtest.defaults
  const run: RunRequest = {
    ticker: params.get('ticker') ?? d.ticker,
    start: params.get('start') ?? d.start,
    end: params.get('end') ?? d.end,
    model: params.get('model') ?? d.model,
    target: params.get('target') ?? d.target,
    horizon: num(params.get('horizon'), d.horizon),
    scheme: params.get('scheme') ?? d.scheme,
  }
  const knobs: Knobs = {
    signal_mode: params.get('signal_mode') ?? k.signal_mode,
    dead_band: num(params.get('dead_band'), k.dead_band),
    fill: params.get('fill') ?? k.fill,
    cost_per_side: num(params.get('cost_per_side'), k.cost_per_side),
    min_confidence: num(params.get('min_confidence'), k.min_confidence),
  }
  const models = params.has('models')
    ? (params.get('models') ?? '').split(',').filter(Boolean)
    : d.compare_models
  const basis = params.get('basis') === 'gross' ? 'gross' : 'net'
  return { run, knobs, models, basis }
}

export function comparisonBody(inputs: Inputs, meta: Meta): ComparisonBody {
  const { model: _model, ...rest } = inputs.run
  void _model
  // A classifier carries target "direction"; the comparison uses the forecaster target from the form.
  const target = rest.target === 'direction' ? meta.defaults.target : rest.target
  return { ...rest, target, models: inputs.models }
}

export function sameRequest(a: object | null | undefined, b: object | null | undefined): boolean {
  if (!a || !b) return false
  return JSON.stringify(normalise(a)) === JSON.stringify(normalise(b))
}

function normalise(o: object): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const k of Object.keys(o).sort()) out[k] = (o as Record<string, unknown>)[k]
  return out
}

export function useRunInputs(meta: Meta | undefined) {
  const [params, setParams] = useSearchParams()
  const inputs = useMemo(() => (meta ? readInputs(params, meta) : null), [params, meta])

  const update = useCallback(
    (patch: Partial<RunRequest & Knobs & { models: string[]; basis: string }>) => {
      setParams(
        (prev) => {
          const next = new URLSearchParams(prev)
          for (const [key, value] of Object.entries(patch)) {
            if (value === undefined || value === null) next.delete(key)
            else next.set(key, Array.isArray(value) ? value.join(',') : String(value))
          }
          return next
        },
        { replace: true },
      )
    },
    [setParams],
  )

  const resetKnobs = useCallback(() => {
    setParams(
      (prev) => {
        const next = new URLSearchParams(prev)
        KNOB_KEYS.forEach((k) => next.delete(k))
        return next
      },
      { replace: true },
    )
  }, [setParams])

  return { inputs, update, resetKnobs, search: params.toString() }
}

export { KNOB_KEYS, RUN_KEYS }
