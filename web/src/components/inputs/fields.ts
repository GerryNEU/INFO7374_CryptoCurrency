import type { Issue } from '@/api/types'

/** Which control shows an issue (same grouping as the Streamlit sidebar; FR-002). */
export const FIELD_SLOT: Record<string, string> = {
  asset: 'asset', dates: 'dates', start: 'dates', end: 'dates', model: 'model', target: 'target',
  horizon: 'horizon', scheme: 'scheme', models: 'models',
  signal_mode: 'signal_mode', dead_band: 'dead_band', fill: 'fill', cost_per_side: 'cost_per_side',
  min_confidence: 'min_confidence',
}

export function bySlot(issues: Issue[] = []): Record<string, string[]> {
  const out: Record<string, string[]> = {}
  for (const i of issues) (out[FIELD_SLOT[i.field] ?? 'dates'] ??= []).push(i.message)
  return out
}
