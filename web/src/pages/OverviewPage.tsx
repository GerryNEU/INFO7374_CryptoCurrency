import { ArrowRight } from 'lucide-react'
import { Link } from 'react-router'
import { useMeta, useOverview } from '@/api/queries'
import type { ApiError } from '@/api/client'
import type { Meta, Overview } from '@/api/types'
import { ErrorState } from '@/components/feedback/States'
import { CoinCard, CoinCardSkeleton } from '@/components/overview/CoinCard'
import { cn } from '@/lib/cn'

const FEATURES = [
  { kicker: 'Models', title: 'Four model families, one contract', body: 'GARCH(1,1), a Kalman filter, an RNN and an LSTM, plus softmax direction classifiers, all behind the same fit/predict interface.' },
  { kicker: 'Evaluation', title: 'Walk-forward, leak-tested', body: 'Purged walk-forward folds refit each model on past data only, every model passes a perturbation leakage test, the Kalman filter uses filtered states only, and the final holdout stays locked.' },
  { kicker: 'Trading', title: 'Forecasts traded after costs', body: 'Signals decided today trade at the next bar and pay 0.1% per side, then rank against buy-and-hold over the same days.' },
]

/** Development snapshot: one row per coin, its last close in the development data and the change over the period (server texts). */
function MarketsAtAGlance({ data }: { data: Overview | undefined }) {
  return (
    <aside aria-labelledby="glance-title" className="border-t-2 border-rule">
      <h2 id="glance-title" className="eyebrow py-2">Development snapshot{data ? ` · as of ${data.period.end}` : ''}</h2>
      <table className="w-full text-sm">
        <caption className="sr-only">Latest close and change over the default period for each coin</caption>
        <thead>
          <tr className="border-y border-border text-[11px] text-muted">
            <th scope="col" className="py-1.5 text-left font-semibold">Coin</th>
            <th scope="col" className="py-1.5 text-right font-semibold">Close (USD)</th>
            <th scope="col" className="py-1.5 text-right font-semibold">Since {data?.period.start ?? 'start'}</th>
          </tr>
        </thead>
        <tbody>
          {(data?.coins ?? []).map((c) => (
            <tr key={c.ticker} className="border-b border-border last:border-rule">
              <th scope="row" className="py-2 text-left font-semibold text-ink">
                <Link to={`/forecast?ticker=${encodeURIComponent(c.ticker)}`} className="hover:underline">{c.name}</Link>
              </th>
              <td className="num py-2 text-right text-ink">{c.latest_close?.text ?? '—'}</td>
              <td className={cn('num py-2 text-right font-semibold', c.change?.tone === 'neg' ? 'text-neg' : 'text-pos')}>{c.change?.text ?? '—'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {data && <p className="mt-2 text-[11px] text-muted">Historical daily closes, not live quotes: the change is over {data.period.start} → {data.period.end}, not one day. Data from the locked holdout is not shown.</p>}
    </aside>
  )
}

function Edition({ meta }: { meta: Meta }) {
  const forecasters = meta.models.filter((m) => m.kind === 'forecaster').length
  const facts = [
    { label: 'Coins', value: String(meta.assets.length) },
    { label: 'Forecasters + classifiers', value: `${forecasters} + ${meta.models.length - forecasters}` },
    { label: 'Horizons', value: `${meta.horizons.join(' / ')} d` },
    { label: 'Cost per side', value: `${(meta.backtest.defaults.cost_per_side * 100).toFixed(2)}%` },
  ]
  return (
    <dl className="mt-6 grid grid-cols-2 border-y border-border sm:grid-cols-4">
      {facts.map((f, i) => (
        <div key={f.label} className={cn('py-3 sm:px-4', i > 0 && 'sm:border-l sm:border-border', i % 2 === 1 && 'max-sm:pl-4 max-sm:border-l max-sm:border-border')}>
          <dt className="text-[11px] font-semibold tracking-[0.12em] text-muted uppercase">{f.label}</dt>
          <dd className="num mt-0.5 text-lg font-semibold text-ink">{f.value}</dd>
        </div>
      ))}
    </dl>
  )
}

export default function OverviewPage() {
  const meta = useMeta()
  const overview = useOverview()
  return (
    <div className="space-y-10">
      <section className="grid gap-8 lg:grid-cols-[minmax(0,1fr)_340px]" aria-labelledby="lead-title">
        <article>
          <p className="eyebrow text-accent-ink">Forecasting · Bitcoin and major coins</p>
          <h1 id="lead-title" className="serif mt-3 max-w-4xl text-[38px] leading-[1.08] font-bold tracking-tight text-ink md:text-[52px]">
            Can a model beat “tomorrow equals today”? Forecast crypto, then trade the forecasts.
          </h1>
          <p className="serif mt-4 max-w-3xl text-lg leading-relaxed text-muted md:text-xl">
            Daily closes from Yahoo Finance are scored out of sample against a naive baseline, and every
            forecast is backtested after transaction costs.
          </p>
          <p className="mt-4 text-xs font-semibold tracking-[0.1em] text-ink uppercase">By the INFO7374 Cryptocurrency Team</p>
          <div className="mt-6 flex flex-wrap gap-3">
            <Link to="/forecast" className="inline-flex h-11 items-center gap-2 rounded-lg bg-accent px-5 text-sm font-semibold text-accent-contrast hover:bg-accent-hover">
              Open the forecast workspace <ArrowRight className="size-4" aria-hidden />
            </Link>
            <Link to="/compare" className="inline-flex h-11 items-center gap-2 border border-rule px-5 text-sm font-semibold text-ink hover:bg-raised">
              Compare models
            </Link>
            <Link to="/findings" className="inline-flex h-11 items-center gap-2 px-2 text-sm font-semibold text-accent-ink underline-offset-4 hover:underline">
              Read the findings <ArrowRight className="size-4" aria-hidden />
            </Link>
          </div>
          {meta.data && <Edition meta={meta.data} />}
        </article>
        <MarketsAtAGlance data={overview.data} />
      </section>

      <section aria-labelledby="markets-title" className="space-y-4">
        <div className="flex flex-wrap items-end justify-between gap-2 border-b-2 border-rule pb-2">
          <h2 id="markets-title" className="serif text-2xl font-bold tracking-tight">Markets</h2>
          {overview.data && (
            <p className="num text-xs text-muted">
              {overview.data.period.start} → {overview.data.period.end}
              {meta.data && <> · final holdout from {meta.data.holdout.cutoff} locked</>}
            </p>
          )}
        </div>
        {overview.isError ? (
          <ErrorState message={overview.error.message} hint={(overview.error as ApiError).hint} />
        ) : (
          <div className="grid gap-5 md:grid-cols-2 xl:grid-cols-4" aria-busy={overview.isPending}>
            {overview.data
              ? overview.data.coins.map((c, i) => <CoinCard key={c.ticker} coin={c} featured={i === 0} />)
              : Array.from({ length: 5 }, (_, i) => <CoinCardSkeleton key={i} featured={i === 0} />)}
          </div>
        )}
      </section>

      <section aria-label="What the lab does" className="grid border-t-2 border-rule md:grid-cols-3">
        {FEATURES.map((f, i) => (
          <article key={f.title} className={cn('py-5 md:px-6', i === 0 && 'md:pl-0', i > 0 && 'border-t border-border md:border-t-0 md:border-l')}>
            <p className="eyebrow text-accent-ink">{f.kicker}</p>
            <h3 className="serif mt-2 text-xl leading-snug font-bold text-ink">{f.title}</h3>
            <p className="serif mt-2 text-[15px] leading-relaxed text-muted">{f.body}</p>
          </article>
        ))}
      </section>
    </div>
  )
}
