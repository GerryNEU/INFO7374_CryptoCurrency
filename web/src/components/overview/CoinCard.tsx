import { ArrowDownRight, ArrowRight, ArrowUpRight, CircleAlert } from 'lucide-react'
import { Link } from 'react-router'
import type { CoinOverview } from '@/api/types'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'
import { chrome } from '@/theme/palette'
import { Sparkline } from './Sparkline'

const GLYPH: Record<string, string> = { 'BTC-USD': '₿', 'ETH-USD': 'Ξ', 'SOL-USD': '◎', 'BNB-USD': 'B', 'XRP-USD': '✕' }

/** One coin on the Overview (FR-000): latest close, change over the default period, sparkline, quick start. */
export function CoinCard({ coin, featured }: { coin: CoinOverview; featured?: boolean }) {
  const theme = useUi((s) => s.theme)
  const c = chrome(theme)
  const tone = coin.change?.tone
  const color = tone === 'neg' ? c.neg : c.pos
  const Arrow = tone === 'neg' ? ArrowDownRight : ArrowUpRight
  return (
    <article
      className={cn('card group relative flex flex-col overflow-hidden p-4 transition-colors hover:border-border-strong', featured && 'md:col-span-2 xl:row-span-2')}
      aria-labelledby={`coin-${coin.ticker}`}
    >
      <header className="flex items-start gap-3">
        <span aria-hidden className="grid size-10 shrink-0 place-items-center rounded-xl border border-border bg-raised text-lg font-semibold text-ink">
          {GLYPH[coin.ticker] ?? coin.ticker[0]}
        </span>
        <div className="min-w-0">
          <h2 id={`coin-${coin.ticker}`} className="text-sm font-semibold text-ink">{coin.name}</h2>
          <p className="num text-xs text-muted">{coin.ticker}</p>
        </div>
        {featured && <span className="ml-auto rounded-md border border-accent/40 bg-accent-soft px-2 py-0.5 text-[11px] font-medium text-accent-ink">Focus asset</span>}
      </header>
      {coin.error ? (
        <div role="alert" className="mt-4 flex flex-1 gap-2 rounded-lg border border-neg/30 bg-neg-soft p-3 text-xs text-muted">
          <CircleAlert className="size-4 shrink-0 text-neg" aria-label="Error" />
          <span>
            <span className="font-medium text-ink">{coin.error.message}</span>
            {coin.error.hint && <> {coin.error.hint}</>}
          </span>
        </div>
      ) : (
        <>
          <div className="mt-4 flex items-end justify-between gap-3">
            <div>
              <p className="num text-2xl font-semibold tracking-tight text-ink">${coin.latest_close?.text}</p>
              <p className="mt-0.5 text-[11px] text-muted">Close on {coin.latest_date}</p>
            </div>
            {coin.change && (
              <p className={cn('num inline-flex items-center gap-0.5 text-sm font-medium', tone === 'neg' ? 'text-neg' : 'text-pos')}>
                <Arrow className="size-4" aria-hidden />
                {coin.change.text}
              </p>
            )}
          </div>
          <div className={cn('-mx-4 mt-3', featured && 'flex flex-1 items-end')}>
            <Sparkline
              points={coin.sparkline}
              color={color}
              height={featured ? 200 : 56}
              label={`${coin.name} closes from ${coin.period.start} to ${coin.latest_date}: ${coin.change?.text ?? ''}`}
            />
          </div>
          <p className="mt-2 text-[11px] text-muted">Change since {coin.period.start}</p>
        </>
      )}
      <Link
        to={`/forecast?ticker=${encodeURIComponent(coin.ticker)}`}
        className="mt-3 inline-flex items-center gap-1.5 self-start rounded-lg px-2 py-1 -ml-2 text-xs font-medium text-accent-ink hover:bg-accent-soft"
        aria-label={`Quick start: forecast ${coin.name}`}
      >
        Quick start <ArrowRight className="size-3.5 transition-transform group-hover:translate-x-0.5" aria-hidden />
      </Link>
    </article>
  )
}

export function CoinCardSkeleton({ featured }: { featured?: boolean }) {
  return (
    <div className={cn('card space-y-4 p-4', featured && 'md:col-span-2 xl:row-span-2')} aria-hidden>
      <div className="flex gap-3">
        <div className="skeleton size-10 rounded-xl" />
        <div className="space-y-2">
          <div className="skeleton h-3 w-24" />
          <div className="skeleton h-3 w-14" />
        </div>
      </div>
      <div className="skeleton h-7 w-36" />
      <div className="skeleton h-14" />
    </div>
  )
}
