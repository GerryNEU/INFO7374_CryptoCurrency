/**
 * Findings: what the frozen holdout showed (spec 014 FR-002–FR-004). Everything comes from
 * GET /api/findings, which reads only the files the recorded holdout run wrote under reports/.
 */

import { CircleCheck, CircleX, FileCheck2, Lock } from 'lucide-react'
import { Tabs } from 'radix-ui'
import { useState } from 'react'
import { ApiError } from '@/api/client'
import { useFindings } from '@/api/queries'
import type { FindingsView, Verdict } from '@/api/types'
import { TimeSeriesChart } from '@/components/charts/TimeSeriesChart'
import { PageSkeleton } from '@/components/feedback/Skeleton'
import { EmptyState, ErrorState } from '@/components/feedback/States'
import { KpiStrip } from '@/components/kpi/KpiCard'
import { DataTable } from '@/components/tables/DataTable'
import { Callout } from '@/components/ui/Callout'
import { Segmented } from '@/components/ui/Segmented'
import { cn } from '@/lib/cn'

function VerdictCard({ v }: { v: Verdict }) {
  const yes = v.answer === 'Yes'
  const Icon = yes ? CircleCheck : CircleX
  // tone comes from the server: a "Yes" against a weak benchmark is neutral, not a win
  const toneClass = v.tone === 'pos' ? 'text-pos' : v.tone === 'neg' ? 'text-neg' : 'text-muted'
  return (
    <article className="card flex flex-col p-5" aria-labelledby={`verdict-${v.key}`}>
      <h3 id={`verdict-${v.key}`} className="serif text-lg leading-snug font-bold text-ink">{v.title}</h3>
      {v.answer && (
        <p className={cn('mt-3 flex items-center gap-2 text-3xl font-bold tracking-tight', toneClass)}>
          <Icon className="size-7" aria-hidden />
          {v.answer}
        </p>
      )}
      <p className="serif mt-3 text-[15px] leading-relaxed text-ink">{v.text}</p>
      {v.detail && <p className="mt-2 text-xs leading-relaxed text-muted">{v.detail}</p>}
    </article>
  )
}

function Provenance({ data }: { data: FindingsView }) {
  const p = data.provenance
  if (!p) return null
  const rows: [string, string | null | undefined][] = [
    ['Frozen manifest', p.fingerprint_full ?? p.fingerprint],
    ['Created', p.created_at],
    ['Code version', p.code_version],
    ['Holdout run', p.run_id],
    ['Holdout period', p.holdout_start && p.holdout_end ? `${p.holdout_start} → ${p.holdout_end}` : null],
    ['Forced rerun', p.forced === null ? null : p.forced ? 'yes' : 'no'],
    ['Completed holdout runs (all manifests)', String(p.completed_runs)],
  ]
  return (
    <section className="card p-5" aria-labelledby="prov-title">
      <h2 id="prov-title" className="eyebrow mb-3 flex items-center gap-2"><FileCheck2 className="size-3.5" aria-hidden /> Where these numbers come from</h2>
      <dl className="grid gap-x-6 gap-y-2 text-sm md:grid-cols-2">
        {rows.filter(([, v]) => v).map(([k, v]) => (
          <div key={k} className="flex flex-wrap justify-between gap-2 border-b border-border py-1.5">
            <dt className="text-muted">{k}</dt>
            <dd className="num break-all text-right text-ink">{v}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-3 text-xs leading-relaxed text-muted">
        Every setting was frozen into the manifest before the holdout was read, and the holdout was evaluated once.
        This page reads the saved results under <code>reports/</code>; it never downloads or loads holdout data.
      </p>
    </section>
  )
}

export default function FindingsPage() {
  const q = useFindings()
  const [target, setTarget] = useState<'log_return' | 'price'>('log_return')
  if (q.isPending) return <PageSkeleton />
  if (q.isError) return <ErrorState message={q.error.message} hint={(q.error as ApiError).hint} />
  const data = q.data
  const holdoutTables = data.tables.filter((t) => t.key.startsWith('holdout'))
  const devTables = data.tables.filter((t) => t.key.startsWith('dev'))
  const equity = data.equity[target] ?? []
  const p = data.provenance
  return (
    <div className="space-y-8">
      <header className="border-b border-border pb-5">
        <p className="eyebrow text-accent-ink">Findings · {data.asset} · frozen final holdout</p>
        <h1 className="serif mt-2 max-w-4xl text-[34px] leading-tight font-bold tracking-tight text-ink md:text-[42px]">
          What six untouched months said about the models
        </h1>
        <p className="serif mt-3 max-w-3xl text-lg leading-relaxed text-muted">
          The models and every setting were frozen first; then the final holdout
          {p?.holdout_start && p.holdout_end ? ` (${p.holdout_start} to ${p.holdout_end})` : ''} was evaluated once.
          Each answer below is computed from the saved results, next to the walk-forward record on development data.
        </p>
      </header>

      {data.missing.length > 0 && (
        <Callout tone="warn" title="Some saved tables are missing">{data.missing.join(', ')}</Callout>
      )}

      {data.available ? (
        <>
          <KpiStrip kpis={data.kpis} className="lg:grid-cols-3" />
          <section aria-labelledby="verdicts-title" className="space-y-3">
            <h2 id="verdicts-title" className="serif border-b-2 border-rule pb-2 text-2xl font-bold tracking-tight">The answers</h2>
            <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-3">
              {data.verdicts.map((v) => <VerdictCard key={v.key} v={v} />)}
            </div>
          </section>
          {equity.length > 0 && (
            <section className="card p-4" aria-labelledby="equity-title">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
                <h2 id="equity-title" className="text-sm font-semibold text-ink">Holdout net equity, horizon 1, against buy-and-hold</h2>
                <Segmented label="Target" className="w-60" value={target} onChange={(t) => setTarget(t as 'log_return' | 'price')}
                  options={[{ value: 'log_return', label: 'Log return' }, { value: 'price', label: 'Price' }]} />
              </div>
              <TimeSeriesChart series={equity} format="equity" height={340} baseline={1}
                ariaLabel={`Holdout net equity of each model and buy-and-hold, ${target === 'price' ? 'price' : 'log-return'} target, horizon 1`} />
            </section>
          )}
        </>
      ) : (
        <EmptyState icon={Lock} title="No completed holdout run yet"
          body="The final holdout is evaluated once, after the configuration is frozen (python -m src.analysis.holdout in final_eval mode). Development results are below." />
      )}

      {[{ title: 'Final holdout tables', tables: holdoutTables }, { title: 'Development record (walk-forward)', tables: devTables }]
        .filter((g) => g.tables.length > 0)
        .map((g) => (
          <section key={g.title} aria-label={g.title} className="space-y-3">
            <h2 className="serif border-b-2 border-rule pb-2 text-2xl font-bold tracking-tight">{g.title}</h2>
            <Tabs.Root defaultValue={g.tables[0].key}>
              <Tabs.List aria-label={g.title} className="flex flex-wrap gap-1 border-b border-border">
                {g.tables.map((t) => (
                  <Tabs.Trigger key={t.key} value={t.key}
                    className="-mb-px border-b-[3px] border-transparent px-3 py-2 text-xs font-bold tracking-[0.08em] text-muted uppercase hover:text-ink data-[state=active]:border-ink data-[state=active]:text-ink">
                    {t.title}
                  </Tabs.Trigger>
                ))}
              </Tabs.List>
              {g.tables.map((t) => (
                <Tabs.Content key={t.key} value={t.key} className="card mt-3 p-4">
                  <DataTable table={t.table} caption={t.title} sortable dense />
                </Tabs.Content>
              ))}
            </Tabs.Root>
          </section>
        ))}

      <Provenance data={data} />
    </div>
  )
}
