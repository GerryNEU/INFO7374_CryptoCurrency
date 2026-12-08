import { LineChart, Sparkles } from 'lucide-react'
import { useEffect } from 'react'
import { ApiError } from '@/api/client'
import { useMeta, useRun, useValidate } from '@/api/queries'
import type { ClassificationView, ForecastView, Meta, RunResponse } from '@/api/types'
import { isBusy, useJob } from '@/api/useJob'
import { TimeSeriesChart } from '@/components/charts/TimeSeriesChart'
import { PageSkeleton } from '@/components/feedback/Skeleton'
import { EmptyState, ErrorState } from '@/components/feedback/States'
import { ConfusionMatrix, DataQuality, ExportLinks, ForwardPanel, HowToRead, Notes, renderBold, ReportDrawer } from '@/components/forecast/parts'
import { RunInputs } from '@/components/inputs/RunInputs'
import { KpiStrip } from '@/components/kpi/KpiCard'
import { PageHeader } from '@/components/layout/PageHeader'
import { Workspace } from '@/components/layout/Workspace'
import { RunControls } from '@/components/run/RunControls'
import { DataTable } from '@/components/tables/DataTable'
import { Callout } from '@/components/ui/Callout'
import { sameRun } from '@/lib/requests'
import { useResults } from '@/state/results'
import { useRunInputs } from '@/state/useRunInputs'

export default function ForecastPage() {
  const meta = useMeta()
  if (meta.isPending) return <PageSkeleton />
  if (meta.isError) return <ErrorState message={meta.error.message} hint={(meta.error as ApiError).hint} />
  return <ForecastWorkspace meta={meta.data} />
}

function ForecastWorkspace({ meta }: { meta: Meta }) {
  const { inputs, update, search } = useRunInputs(meta)
  const run = inputs!.run
  const validation = useValidate(run)
  const { job, startRun } = useJob()
  const shown = useResults((s) => s.run)
  const clearRun = useResults((s) => s.clearRun)
  const result = useRun(shown?.id ?? null)

  // A reload with no inputs in the URL reopens the shown run's inputs (FR-008a).
  useEffect(() => {
    if (!search && shown) update(shown.request)
    // only on first render
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const gone = result.error instanceof ApiError && result.error.status === 404
  useEffect(() => {
    if (gone) clearRun()
  }, [gone, clearRun])

  const issues = validation.data?.issues ?? []
  const running = job?.kind === 'run' && (isBusy(job) || job.status === 'stopping')
  const stale = !!shown && !sameRun(shown.request, run, meta)

  const rail = (
    <RunInputs
      meta={meta}
      run={run}
      issues={issues}
      onChange={update}
      footer={
        <RunControls
          kind="run"
          validation={validation.data}
          issuesCount={issues.length}
          locked={meta.holdout.locked}
          lockedText={meta.texts.holdout_locked}
          onRun={() => startRun(run)}
          runLabel="Run forecast"
        />
      }
    />
  )

  let body
  if (result.data) {
    body = <RunResult data={result.data} meta={meta} stale={stale} />
  } else if (result.isFetching || (running && !shown)) {
    body = <PageSkeleton />
  } else if (result.error && !gone) {
    body = <ErrorState message={result.error.message} hint={(result.error as ApiError).hint} />
  } else {
    body = (
      <EmptyState
        icon={Sparkles}
        title="Choose the inputs and press Run forecast"
        body={
          <div className="mt-4 grid gap-3 text-left sm:grid-cols-3">
            {meta.texts.landing_steps.map((s, i) => (
              <div key={s.title} className="rounded-xl border border-border bg-raised p-3">
                <p className="num text-xs text-accent-ink">0{i + 1}</p>
                <p className="mt-1 text-sm font-medium text-ink">{s.title}</p>
                <p className="mt-1 text-xs leading-relaxed text-muted">{s.body}</p>
              </div>
            ))}
          </div>
        }
      />
    )
  }
  return <Workspace rail={rail}>{body}</Workspace>
}

function RunResult({ data, meta, stale }: { data: RunResponse; meta: Meta; stale: boolean }) {
  return (
    <div className={stale ? 'space-y-5 opacity-80 transition-opacity' : 'space-y-5 transition-opacity'}>
      {data.view.kind === 'classifier' ? (
        <ClassifierResult view={data.view} meta={meta} stale={stale} />
      ) : (
        <ForecasterResult view={data.view} meta={meta} stale={stale} horizon={data.request.horizon} />
      )}
    </div>
  )
}

function exportsOf(view: ForecastView | ClassificationView, label: string) {
  return [
    { label: `${label} (CSV)`, href: view.exports.csv },
    { label: 'Report (JSON)', href: view.exports.json },
  ]
}

function ForecasterResult({ view, meta, stale, horizon }: { view: ForecastView; meta: Meta; stale: boolean; horizon: number }) {
  return (
    <>
      <PageHeader header={view.header} eyebrow="Forecast · out of sample" stale={stale} staleText={meta.texts.stale}
        actions={<ReportDrawer report={view.report} />} />
      {view.holdout_notice && <Callout tone="info">{view.holdout_notice}</Callout>}
      {view.forward && <ForwardPanel forward={view.forward} format={view.chart.y_format} horizon={horizon} />}
      <KpiStrip kpis={view.kpis} />
      <section className="card p-4" aria-labelledby="chart-title">
        <div className="mb-3 flex flex-wrap items-center gap-2">
          <LineChart className="size-4 text-accent-ink" aria-hidden />
          <h2 id="chart-title" className="text-sm font-medium text-ink">
            Actual vs forecast · {view.chart.y_label}{view.chart.y_format === 'price' ? ' (USD)' : ''} · by target date
          </h2>
        </div>
        <TimeSeriesChart
          series={view.chart.series}
          format={view.chart.y_format}
          height={420}
          ranges
          initialRange="3M"
          ariaLabel={`${view.header.title}: actual and forecast ${view.chart.y_label.toLowerCase()} over ${view.chart.series.find((s) => s.key === 'actual')?.points?.length ?? 0} test days`}
        />
        <p className="mt-2 text-[11px] text-muted">The range buttons only change the chart window; the KPIs and the table cover the whole evaluation period.</p>
      </section>
      <section className="card p-4" aria-labelledby="metrics-title">
        <h2 id="metrics-title" className="mb-3 text-sm font-medium text-ink">{view.metrics_caption}</h2>
        <DataTable table={view.metrics} caption={view.metrics_caption} />
      </section>
      <HowToRead lines={view.how_to_read} />
      <DataQuality dq={view.data_quality} />
      <Notes notes={view.notes} />
      <ExportLinks links={exportsOf(view, 'Forecasts')} />
    </>
  )
}

function ClassifierResult({ view, meta, stale }: { view: ClassificationView; meta: Meta; stale: boolean }) {
  return (
    <>
      <PageHeader header={view.header} eyebrow="Direction classifier · out of sample" stale={stale} staleText={meta.texts.stale}
        actions={<ReportDrawer report={view.report} />} />
      <p className="text-xs text-muted">{view.band_text}</p>
      {view.holdout_notice && <Callout tone="info">{view.holdout_notice}</Callout>}
      <Callout tone="info">{view.info_text}</Callout>
      {view.collapse_warning && <Callout tone="warn" title="Collapsed classifier">{view.collapse_warning}</Callout>}
      <KpiStrip kpis={view.kpis} />
      <div className="grid gap-5 2xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <section className="card p-4" aria-labelledby="scores-title">
          <h2 id="scores-title" className="mb-3 text-sm font-medium text-ink">{renderBold(view.scores_caption)}</h2>
          <DataTable table={view.scores} caption={view.scores_caption} />
        </section>
        <section className="card p-4" aria-labelledby="cm-title">
          <h2 id="cm-title" className="mb-3 text-sm font-medium text-ink">Confusion matrix</h2>
          <ConfusionMatrix cm={view.confusion} />
        </section>
      </div>
      <Notes notes={view.notes} />
      <ExportLinks links={exportsOf(view, 'Predictions')} />
    </>
  )
}
