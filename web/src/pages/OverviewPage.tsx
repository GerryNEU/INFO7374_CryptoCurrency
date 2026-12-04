import { ArrowRight, BarChart3, Layers, ShieldCheck } from 'lucide-react'
import { Link } from 'react-router'
import { useMeta, useOverview } from '@/api/queries'
import type { ApiError } from '@/api/client'
import type { Meta } from '@/api/types'
import { ErrorState } from '@/components/feedback/States'
import { CoinCard, CoinCardSkeleton } from '@/components/overview/CoinCard'

const FEATURES = [
  { icon: BarChart3, title: 'Four model families', body: 'GARCH(1,1), a Kalman filter, an RNN and an LSTM, plus softmax direction classifiers.' },
  { icon: ShieldCheck, title: 'Leak-free evaluation', body: 'Purged walk-forward folds, a naive baseline on every fold, and a locked final holdout.' },
  { icon: Layers, title: 'Trade after costs', body: 'Forecasts become next-day positions charged 0.1% per side, ranked against buy-and-hold.' },
]

function LabFacts({ meta }: { meta: Meta }) {
  const forecasters = meta.models.filter((m) => m.kind === 'forecaster').length
  const facts = [
    { label: 'Coins', value: String(meta.assets.length), sub: meta.assets.map((a) => a.ticker.replace('-USD', '')).join(' · ') },
    { label: 'Models', value: String(meta.models.length), sub: `${forecasters} forecasters · ${meta.models.length - forecasters} classifiers` },
    { label: 'Horizons', value: meta.horizons.join(' / '), sub: 'days ahead' },
    { label: 'Cost per side', value: `${(meta.backtest.defaults.cost_per_side * 100).toFixed(2)}%`, sub: 'every backtest pays it' },
  ]
  return (
    <div className="relative self-center overflow-hidden rounded-xl border border-border bg-border">
      <dl className="grid grid-cols-2 gap-px">
        {facts.map((f) => (
          <div key={f.label} className="bg-raised px-4 py-3.5">
            <dt className="eyebrow">{f.label}</dt>
            <dd className="num mt-1 text-xl font-semibold text-ink">{f.value}</dd>
            <dd className="mt-0.5 truncate text-[11px] text-muted">{f.sub}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-px flex items-center gap-2 bg-raised px-4 py-3 text-xs text-muted">
        <span aria-hidden className="relative flex size-2"><span className="absolute inline-flex size-full animate-ping rounded-full bg-pos opacity-60" /><span className="relative inline-flex size-2 rounded-full bg-pos" /></span>
        Development mode · final holdout from <span className="num whitespace-nowrap text-ink">{meta.holdout.cutoff}</span> locked
      </p>
    </div>
  )
}

export default function OverviewPage() {
  const meta = useMeta()
  const overview = useOverview()
  return (
    <div className="space-y-8">
      <section className="relative grid gap-8 overflow-hidden rounded-2xl border border-border bg-surface px-6 py-8 shadow-[var(--shadow-card)] md:px-10 md:py-10 xl:grid-cols-[minmax(0,1fr)_380px]">
        <div aria-hidden className="pointer-events-none absolute -top-24 -right-24 size-80 rounded-full bg-accent/20 blur-3xl" />
        <div>
        <p className="eyebrow">INFO7374 · Trading System Engineering · Cryptocurrency team</p>
        <h1 className="mt-3 max-w-3xl text-3xl font-semibold tracking-tight text-ink md:text-4xl">
          Forecast crypto prices and returns, then trade the forecasts.
        </h1>
        <p className="mt-3 max-w-2xl text-sm leading-relaxed text-muted md:text-base">
          Daily Bitcoin and major-coin closes from Yahoo Finance, scored out of sample against a naive
          baseline and backtested after transaction costs.
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <Link to="/forecast" className="inline-flex h-11 items-center gap-2 rounded-lg bg-accent px-5 text-sm font-medium text-white shadow-[0_6px_20px_-6px_var(--accent)] hover:brightness-110">
            Open the forecast workspace <ArrowRight className="size-4" aria-hidden />
          </Link>
          <Link to="/compare" className="inline-flex h-11 items-center gap-2 rounded-lg border border-border-strong bg-raised px-5 text-sm font-medium text-ink hover:bg-sunken">
            Compare models
          </Link>
        </div>
        </div>
        {meta.data && <LabFacts meta={meta.data} />}
      </section>

      <section aria-labelledby="markets-title" className="space-y-3">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <h2 id="markets-title" className="text-lg font-semibold tracking-tight">Markets</h2>
          {overview.data && (
            <p className="num text-xs text-muted">
              {overview.data.period.start} → {overview.data.period.end}
              {meta.data && <> · holdout from {meta.data.holdout.cutoff} locked</>}
            </p>
          )}
        </div>
        {overview.isError ? (
          <ErrorState message={overview.error.message} hint={(overview.error as ApiError).hint} />
        ) : (
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4" aria-busy={overview.isPending}>
            {overview.data
              ? overview.data.coins.map((c, i) => <CoinCard key={c.ticker} coin={c} featured={i === 0} />)
              : Array.from({ length: 5 }, (_, i) => <CoinCardSkeleton key={i} featured={i === 0} />)}
          </div>
        )}
      </section>

      <section aria-label="What the lab does" className="grid gap-4 md:grid-cols-3">
        {FEATURES.map((f) => (
          <div key={f.title} className="card p-5">
            <f.icon className="size-5 text-accent-ink" aria-hidden />
            <h3 className="mt-3 text-sm font-semibold text-ink">{f.title}</h3>
            <p className="mt-1 text-sm leading-relaxed text-muted">{f.body}</p>
          </div>
        ))}
      </section>
    </div>
  )
}
