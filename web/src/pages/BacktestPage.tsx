import { CandlestickChart, Clock, Wallet } from 'lucide-react'
import { Link } from 'react-router'
import { ApiError } from '@/api/client'
import { useBacktest, useMeta, useRun, useValidate } from '@/api/queries'
import type { BacktestView, Meta } from '@/api/types'
import { useJob } from '@/api/useJob'
import { BacktestSettings } from '@/components/backtest/BacktestSettings'
import { SyncedPanels } from '@/components/charts/SyncedPanels'
import { PageSkeleton, Skeleton } from '@/components/feedback/Skeleton'
import { EmptyState, ErrorState } from '@/components/feedback/States'
import { ExportLinks, HowToRead, Notes } from '@/components/forecast/parts'
import { RunInputs } from '@/components/inputs/RunInputs'
import { KpiStrip } from '@/components/kpi/KpiCard'
import { PageHeader } from '@/components/layout/PageHeader'
import { Workspace } from '@/components/layout/Workspace'
import { RunControls } from '@/components/run/RunControls'
import { DataTable } from '@/components/tables/DataTable'
import { sameRun } from '@/lib/requests'
import { useResults } from '@/state/results'
import { useRunInputs } from '@/state/useRunInputs'
import { useEffect } from 'react'

export default function BacktestPage() {
  const meta = useMeta()
  if (meta.isPending) return <PageSkeleton />
  if (meta.isError) return <ErrorState message={meta.error.message} hint={(meta.error as ApiError).hint} />
  return <BacktestWorkspace meta={meta.data} />
}

function BacktestWorkspace({ meta }: { meta: Meta }) {
  const { inputs, update, resetKnobs, search } = useRunInputs(meta)
  const { run, knobs } = inputs!
  const validation = useValidate(run)
  const { startRun } = useJob()
  const shown = useResults((s) => s.run)
  const clearRun = useResults((s) => s.clearRun)
  const runQuery = useRun(shown?.id ?? null)
  const backtest = useBacktest(runQuery.data ? shown!.id : null, knobs)

  useEffect(() => {
    if (!search && shown) update(shown.request)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  const gone = runQuery.error instanceof ApiError && runQuery.error.status === 404
  useEffect(() => {
    if (gone) clearRun()
  }, [gone, clearRun])

  const issues = validation.data?.issues ?? []
  const stale = !!shown && !sameRun(shown.request, run, meta)

  const rail = (
    <div className="space-y-4">
      <BacktestSettings meta={meta} knobs={knobs} onChange={update} onReset={resetKnobs} first />
      <div className="border-t border-border pt-4">
        <RunInputs meta={meta} run={run} issues={issues} onChange={update}
          footer={<RunControls kind="run" validation={validation.data} issuesCount={issues.length} locked={meta.holdout.locked}
            lockedText={meta.texts.holdout_locked} onRun={() => startRun(run)} runLabel="Run forecast" />} />
      </div>
    </div>
  )

  let body
  if (!shown || gone) {
    body = (
      <EmptyState icon={Wallet} title="Run a forecast first"
        body="The backtest trades the out-of-sample forecasts of the last run: no model is refit here."
        action={<Link to={{ pathname: '/forecast', search }} className="inline-flex h-9 items-center rounded-lg bg-accent px-4 text-sm font-medium text-accent-contrast">Go to Forecast</Link>} />
    )
  } else if (backtest.data) {
    body = <BacktestResult view={backtest.data.view} meta={meta} stale={stale} refreshing={backtest.isFetching} />
  } else if (backtest.error || runQuery.error) {
    const err = (backtest.error ?? runQuery.error) as ApiError
    body = <ErrorState step={err.step} message={err.message} hint={err.hint ?? 'Choose a longer date range or the walk-forward scheme; the forecast results stay on the Forecast page.'} />
  } else {
    body = <BacktestSkeleton />
  }
  return <Workspace rail={rail}>{body}</Workspace>
}

function BacktestSkeleton() {
  return (
    <div role="status" aria-label="Loading backtest" className="space-y-5">
      <Skeleton className="h-8 w-80" />
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        {Array.from({ length: 5 }, (_, i) => <Skeleton key={i} className="h-24" />)}
      </div>
      <Skeleton className="h-[380px]" />
      <Skeleton className="h-56" />
    </div>
  )
}

function BacktestResult({ view, meta, stale, refreshing }: { view: BacktestView; meta: Meta; stale: boolean; refreshing: boolean }) {
  const query = view.exports.query
  const qs = new URLSearchParams(Object.entries(query).map(([k, v]) => [k, String(v)])).toString()
  return (
    <div className="space-y-5" aria-busy={refreshing}>
      <PageHeader header={view.header} eyebrow="Backtest · traded at the next bar · after costs" stale={stale} staleText={meta.texts.stale} />
      <section className="card space-y-2 p-4" aria-label="Result against buy-and-hold">
        <p className="text-[15px] leading-relaxed font-medium text-ink">{view.verdict}</p>
        <p className="flex gap-2 text-xs leading-relaxed text-muted">
          <Clock className="mt-0.5 size-3.5 shrink-0 text-accent-ink" aria-hidden />
          <span>{view.execution}</span>
        </p>
      </section>
      <KpiStrip kpis={view.kpis} />
      <SyncedPanels
        panels={[
          {
            key: 'equity', format: 'equity', height: 360, baseline: 1,
            title: <span className="flex items-center gap-2"><CandlestickChart className="size-4 text-accent-ink" aria-hidden />Equity (start = 1)</span>,
            series: view.equity,
            ariaLabel: `Equity curves: strategy net, strategy gross and buy-and-hold, ${view.header.chips[4] ?? ''}`,
          },
          { key: 'drawdown', format: 'pct', height: 200, baseline: 0, title: 'Drawdown', series: view.drawdown, ariaLabel: 'Drawdown of the net strategy and buy-and-hold' },
          { key: 'exposure', format: 'exposure', height: 150, baseline: 0, title: 'Exposure (−1 short · 0 flat · +1 long)', series: [view.exposure], ariaLabel: 'Daily exposure of the strategy' },
        ]}
      />
      <section className="card p-4" aria-labelledby="summary-title">
        <h2 id="summary-title" className="mb-3 text-sm font-medium text-ink">Performance (before and after transaction costs)</h2>
        <DataTable table={view.summary} caption="Performance before and after transaction costs" />
        <p className="num mt-3 text-[11px] leading-relaxed text-muted">{view.settings_line}</p>
      </section>
      <HowToRead lines={view.how_to_read} />
      <Notes notes={view.notes} />
      <ExportLinks links={[
        { label: 'Ledger (CSV)', href: `${view.exports.csv}?${qs}` },
        { label: 'Backtest summary (JSON)', href: `${view.exports.json}?${qs}` },
      ]} />
    </div>
  )
}
