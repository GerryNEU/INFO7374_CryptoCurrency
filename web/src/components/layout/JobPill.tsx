import { LoaderCircle } from 'lucide-react'
import { Link } from 'react-router'
import { isBusy, useJob } from '@/api/useJob'

/** Active job progress in the top bar, on every page (contracts/ui.md Layout). */
export function JobPill() {
  const { job, connection } = useJob()
  if (!job || !(isBusy(job) || job.status === 'stopping')) return null
  const { done, total } = job.progress
  const pct = total ? Math.round((done / total) * 100) : 0
  const label = job.status === 'stopping' ? 'Stopping…' : job.status === 'queued' ? 'Queued' : total ? `Fold ${done} / ${total}` : 'Loading data…'
  const to = job.kind === 'run' ? '/forecast' : '/compare'
  return (
    <Link
      to={to}
      className="hidden items-center gap-2.5 rounded-lg border border-border bg-raised py-1.5 pr-3 pl-2.5 text-xs text-ink md:flex"
      aria-label={`${job.kind === 'run' ? 'Run' : 'Comparison'} in progress: ${label}`}
    >
      <LoaderCircle className="size-3.5 animate-spin text-accent-ink" aria-hidden />
      <span className="num">{label}</span>
      <span className="h-1 w-16 overflow-hidden rounded-full bg-sunken" aria-hidden>
        <span className="block h-full rounded-full bg-accent transition-[width] duration-300" style={{ width: `${pct}%` }} />
      </span>
      {connection === 'lost' && <span className="text-warn">reconnecting</span>}
    </Link>
  )
}
