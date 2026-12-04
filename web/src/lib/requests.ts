import type { Meta, RunRequest } from '@/api/types'

/** Same run as far as the server is concerned (a classifier ignores the target, FR-008 stale check). */
export function sameRun(a: RunRequest | null | undefined, b: RunRequest | null | undefined, meta: Meta): boolean {
  if (!a || !b) return false
  const classifier = meta.models.find((m) => m.key === a.model)?.kind === 'classifier'
  const keys: (keyof RunRequest)[] = ['ticker', 'start', 'end', 'model', 'horizon', 'scheme']
  if (!classifier) keys.push('target')
  return keys.every((k) => String(a[k]) === String(b[k]))
}
