import { Trophy } from 'lucide-react'
import { useEffect } from 'react'
import { ApiError } from '@/api/client'
import { useCompareEstimate, useLeaderboard, useMeta } from '@/api/queries'
import type { LeaderboardView, Meta } from '@/api/types'
import { useJob } from '@/api/useJob'
import { BacktestSettings } from '@/components/backtest/BacktestSettings'
import { TimeSeriesChart } from '@/components/charts/TimeSeriesChart'
import { ModelPicker } from '@/components/compare/ModelPicker'
import { SharpeBars } from '@/components/compare/SharpeBars'
import { PageSkeleton, Skeleton } from '@/components/feedback/Skeleton'
import { EmptyState, ErrorState } from '@/components/feedback/States'
import { ExportLinks, HowToRead, Notes } from '@/components/forecast/parts'
import { bySlot } from '@/components/inputs/fields'
import { RunInputs } from '@/components/inputs/RunInputs'
import { KpiStrip } from '@/components/kpi/KpiCard'
import { PageHeader } from '@/components/layout/PageHeader'
import { Workspace } from '@/components/layout/Workspace'
import { RunControls } from '@/components/run/RunControls'
import { DataTable } from '@/components/tables/DataTable'
import { Callout } from '@/components/ui/Callout'
import { Segmented } from '@/components/ui/Segmented'
import { useResults } from '@/state/results'
import { useUi } from '@/state/ui'
import { comparisonBody, sameRequest, useRunInputs } from '@/state/useRunInputs'
import { entityColor } from '@/theme/palette'

export default function ComparePage() {
  const meta = useMeta()
  if (meta.isPending) return <PageSkeleton />
  if (meta.isError) return <ErrorState message={meta.error.message} hint={(meta.error as ApiError).hint} />
  return <CompareWorkspace meta={meta.data} />
}

function CompareWorkspace({ meta }: { meta: Meta }) {
  const { inputs, update, resetKnobs, search } = useRunInputs(meta)
  const { knobs, basis } = inputs!
  const body = comparisonBody(inputs!, meta)
  const shownRun = useResults((s) => s.run)
  const shown = useResults((s) => s.comparison)
  const clear = useResults((s) => s.clearComparison)
  const estimate = useCompareEstimate(body, shownRun?.id ?? null)
  const { startComparison } = useJob()
  const lb = useLeaderboard(shown?.id ?? null, knobs, basis)

  useEffect(() => {
    if (!search && shown) update({ ...shown.request, model: undefined })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const gone = lb.error instanceof ApiError && lb.error.status === 404
  useEffect(() => {
    if (gone) clear()
  }, [gone, clear])

  const issues = estimate.data?.issues ?? []
  const errs = bySlot(issues)
  const runIssues = issues.filter((i) => i.field !== 'models')
  const stale = !!shown && !sameRequest(shown.request, body)

  const rail = (
    <div className="space-y-4">
      <BacktestSettings meta={meta} knobs={knobs} onChange={update} onReset={resetKnobs} first />
      <div className="space-y-4 border-t border-border pt-4">
        <ModelPicker meta={meta} value={inputs!.models} onChange={(models) => update({ models })} errors={errs.models} />
        <RunInputs
          meta={meta}
          run={{ ...inputs!.run, model: meta.defaults.model }}
          issues={runIssues}
          onChange={update}
          showModel={false}
          footer={
            <RunControls kind="comparison" issuesCount={issues.length} locked={meta.holdout.locked}
              lockedText={meta.texts.holdout_locked} onRun={() => startComparison(body)} runLabel="Compare models"
              estimate={estimate.data?.text} slowWarning={estimate.data?.slow_warning} />
          }
        />
      </div>
    </div>
  )

  let content
  if (!shown || gone) {
    content = <EmptyState icon={Trophy} title="Choose the models and press Compare models"
      body="Every model is refit on the same folds and traded with the same rule and costs, so the rows are directly comparable." />
  } else if (lb.data) {
    content = <Leaderboard view={lb.data.view} meta={meta} stale={stale} basis={basis} onBasis={(b) => update({ basis: b })} />
  } else if (lb.error) {
    const err = lb.error as ApiError
    content = <ErrorState step={err.step} message={err.message} hint={err.hint} />
  } else {
    content = (
      <div role="status" aria-label="Loading leaderboard" className="space-y-5">
        <Skeleton className="h-8 w-96" />
        <div className="grid grid-cols-3 gap-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-24" />)}</div>
        <Skeleton className="h-72" />
        <Skeleton className="h-64" />
      </div>
    )
  }
  return <Workspace rail={rail}>{content}</Workspace>
}

function Leaderboard({ view, meta, stale, basis, onBasis }: {
  view: LeaderboardView; meta: Meta; stale: boolean; basis: 'net' | 'gross'; onBasis: (b: 'net' | 'gross') => void
}) {
  const theme = useUi((s) => s.theme)
  const qs = new URLSearchParams(Object.entries(view.exports.query).map(([k, v]) => [k, String(v)])).toString()
  const entity = new Map(view.table.rows.map((r) => [r.key, r.entity ?? '']))
  return (
    <div className="space-y-5">
      <PageHeader header={view.header} eyebrow="Model leaderboard · same folds, same rule, same costs" stale={stale}
        staleText={meta.texts.stale.replace('press Run', 'press Compare models')} />
      <KpiStrip kpis={view.kpis} className="lg:grid-cols-3" />
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Segmented label="Figures" className="w-72" value={basis} onChange={(b) => onBasis(b as 'net' | 'gross')}
          options={[{ value: 'net', label: 'Net of costs' }, { value: 'gross', label: 'Gross (before costs)' }]} />
        <p className="text-xs text-muted">{view.caption}</p>
      </div>
      {view.failed.map((f) => (
        <Callout key={f.key} tone="warn" title={`${f.label} failed and is not in the leaderboard`}>{f.message}</Callout>
      ))}
      <div className="grid gap-5 2xl:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <section className="card p-4" aria-labelledby="sharpe-title">
          <h2 id="sharpe-title" className="mb-4 text-sm font-medium text-ink">Sharpe ranking ({basis === 'net' ? 'net of costs' : 'before costs'})</h2>
          <SharpeBars bars={view.sharpe} basis={basis} />
        </section>
        <section className="card p-4" aria-labelledby="overlay-title">
          <h2 id="overlay-title" className="mb-2 text-sm font-medium text-ink">Net equity over the common period</h2>
          <TimeSeriesChart series={view.overlay} format="equity" height={320} baseline={1}
            ariaLabel={`Net equity of ${view.overlay.length} rows over the common period`} />
        </section>
      </div>
      <section className="card p-4" aria-labelledby="board-title">
        <h2 id="board-title" className="mb-3 flex items-center gap-2 text-sm font-medium text-ink">
          <Trophy className="size-4 text-accent-ink" aria-hidden /> Leaderboard
        </h2>
        <DataTable table={view.table} caption="Model leaderboard" sortable
          renderRowExtra={(key) => (
            <span aria-hidden className="mt-1 block h-0.5 w-6 rounded-full" style={{ background: entityColor(entity.get(key) ?? '', theme) }} />
          )} />
      </section>
      {view.reused.length > 0 && <p className="text-xs text-muted">Reused from finished runs (not refit): {view.reused.join(', ')}</p>}
      {view.notes.length > 0 && <Notes notes={view.notes} />}
      <HowToRead lines={view.how_to_read} />
      <ExportLinks links={[
        { label: 'Leaderboard (CSV)', href: `${view.exports.csv}?${qs}` },
        { label: 'Comparison (JSON)', href: `${view.exports.json}?${qs}` },
      ]} />
    </div>
  )
}
