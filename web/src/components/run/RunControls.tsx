import { Ban, Lock, Play, Square, TriangleAlert, Wifi } from 'lucide-react'
import { isBusy, useJob } from '@/api/useJob'
import type { Validation } from '@/api/types'
import { Button } from '@/components/ui/Button'
import { Callout } from '@/components/ui/Callout'

/**
 * Run / Stop, the fold estimate, slow-model warning, progress and the last error (FR-003–FR-006).
 * `kind` decides which job this control drives (a forecast run or a comparison).
 */
export function RunControls({ kind, validation, issuesCount, locked, lockedText, onRun, runLabel, estimate, slowWarning }: {
  kind: 'run' | 'comparison'
  validation?: Validation
  issuesCount: number
  locked: boolean
  lockedText: string
  onRun: () => void
  runLabel: string
  estimate?: string | null
  slowWarning?: string | null
}) {
  const { job, stop, startError, connection, dismissError } = useJob()
  const mine = job?.kind === kind
  const busy = isBusy(job)
  const running = mine && (busy || job?.status === 'stopping')
  const failed = mine && job?.status === 'failed' ? job.error : null
  const { done, total } = job?.progress ?? { done: 0, total: null }
  const pct = total ? Math.round((done / total) * 100) : 0
  const est = estimate ?? validation?.folds_text
  const slow = slowWarning ?? validation?.slow_warning

  return (
    <div className="space-y-3">
      {est && <p className="text-xs text-muted">{est}</p>}
      {slow && !running && (
        <p className="flex gap-1.5 text-xs leading-relaxed text-warn">
          <TriangleAlert className="mt-px size-3.5 shrink-0" aria-hidden />
          {slow}
        </p>
      )}
      {locked && <Callout tone="error" title="Final holdout unlocked">{lockedText}</Callout>}
      {running ? (
        <div className="space-y-2.5" aria-live="polite">
          <div className="flex items-center justify-between text-xs">
            <span className="text-muted">
              {job!.status === 'stopping' ? 'Stopping after the current fold…' : job!.status === 'queued' ? 'Queued…' : total ? (
                <>
                  Fold <span className="num text-ink">{done}</span> of <span className="num text-ink">{total}</span>
                  {job!.progress.label ? ` · ${job!.progress.label}` : ''}
                </>
              ) : (
                'Loading data…'
              )}
            </span>
            <span className="num text-ink">{pct}%</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-sunken" role="progressbar" aria-label="Progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}>
            <div className="h-full rounded-full bg-gradient-to-r from-accent to-[var(--accent-ink)] transition-[width] duration-300" style={{ width: `${pct}%` }} />
          </div>
          <Button variant="danger" className="w-full" onClick={stop} disabled={job!.status === 'stopping'}>
            <Square aria-hidden />
            Stop
          </Button>
          {connection === 'lost' && (
            <p className="flex items-center gap-1.5 text-xs text-warn">
              <Wifi className="size-3.5" aria-hidden />
              Connection lost, reconnecting…
            </p>
          )}
        </div>
      ) : (
        <Button variant="primary" size="lg" className="w-full" onClick={onRun} disabled={issuesCount > 0 || locked || busy}>
          {locked ? <Lock aria-hidden /> : <Play aria-hidden />}
          {busy && !mine ? 'Another job is running' : runLabel}
        </Button>
      )}
      {failed && (
        <Callout tone="error" title={`${failed.step}: ${failed.message}`}>
          {failed.hint ?? 'The previous result is still shown.'}
        </Callout>
      )}
      {startError && !running && (
        <Callout
          tone="error"
          title={startError.message}
          action={
            <button type="button" onClick={dismissError} aria-label="Dismiss error" className="text-muted hover:text-ink">
              <Ban className="size-4" aria-hidden />
            </button>
          }
        >
          {startError.hint}
        </Callout>
      )}
    </div>
  )
}
