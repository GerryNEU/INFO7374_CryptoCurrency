import { BookOpen, Database, Download, FileJson, NotebookPen } from 'lucide-react'
import { Dialog } from 'radix-ui'
import { X } from 'lucide-react'
import type { ConfusionView, DataQualityView, ForwardView } from '@/api/types'
import { downloadUrl } from '@/api/client'
import { TimeSeriesChart } from '@/components/charts/TimeSeriesChart'
import { Disclosure } from '@/components/feedback/Disclosure'
import { DataTable } from '@/components/tables/DataTable'
import { useUi } from '@/state/ui'
import { SEQUENTIAL } from '@/theme/palette'

export function HowToRead({ lines }: { lines: string[] }) {
  return (
    <Disclosure title="How to read these results" icon={<BookOpen className="size-4 text-accent-ink" aria-hidden />}>
      <ul className="space-y-2 text-sm leading-relaxed text-muted">
        {lines.map((l) => (
          <li key={l} className="flex gap-2">
            <span aria-hidden className="mt-2 size-1 shrink-0 rounded-full bg-accent" />
            {/* the help texts use **bold** markers from the shared copy */}
            <span>{renderBold(l)}</span>
          </li>
        ))}
      </ul>
    </Disclosure>
  )
}

export function renderBold(text: string) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith('**') ? <strong key={i} className="font-semibold text-ink">{part.slice(2, -2)}</strong> : part,
  )
}

/**
 * The run's headline (spec 017): the forecast past the end date, as one big figure with its 95%
 * interval, beside the last actual values and the forecast point. Every figure is the server's text.
 */
export function ForwardPanel({ forward, format, horizon }: { forward: ForwardView; format: 'pct' | 'price'; horizon: number }) {
  const days = horizon === 1 ? '1 day' : `${horizon} days`
  return (
    <section className="card grid gap-5 p-5 lg:grid-cols-[minmax(260px,1fr)_minmax(0,2fr)]" aria-labelledby="forward-title">
      <div className="flex min-w-0 flex-col gap-3">
        <h2 id="forward-title" className="eyebrow">Forecast for {forward.target_date}</h2>
        <p className="num text-[40px] leading-none font-semibold tracking-tight text-ink">
          {forward.y_pred.text}
          {format === 'price' && <span className="ml-2 text-base font-medium text-muted">USD</span>}
        </p>
        <p className="text-xs text-muted">
          {days} after the last close on <span className="num text-ink">{forward.origin_date}</span> · not scored yet
        </p>
        {forward.lower && forward.upper && (
          <div className="rounded-lg border border-border bg-raised px-3 py-2.5">
            <p className="text-[11px] text-muted">95% interval</p>
            <p className="num mt-1 text-sm text-ink">
              {forward.lower.text} <span className="text-muted">to</span> {forward.upper.text}
            </p>
          </div>
        )}
        <p className="text-xs leading-relaxed text-muted">{forward.fit_text}</p>
      </div>
      <TimeSeriesChart
        className="min-w-0"
        series={[forward.tail, forward.marker]}
        format={format}
        height={240}
        legend={false}
        ariaLabel={`Last 60 actual values and the forward forecast ${forward.y_pred.text} for ${forward.target_date}`}
      />
    </section>
  )
}

export function DataQuality({ dq }: { dq: DataQualityView }) {
  return (
    <Disclosure title="Data quality" icon={<Database className="size-4 text-accent-ink" aria-hidden />} meta={dq.summary_text.split(' · ')[0]}>
      <p className="text-sm text-muted">{dq.summary_text}</p>
      {dq.corrected && (
        <div className="mt-3">
          <h3 className="mb-1 text-xs font-medium text-ink">Corrected one-day spikes</h3>
          <DataTable table={dq.corrected} dense label="Corrected one-day spikes" />
        </div>
      )}
      {dq.dropped && (
        <div className="mt-3">
          <h3 className="mb-1 text-xs font-medium text-ink">Dropped rows</h3>
          <DataTable table={dq.dropped} dense label="Dropped rows" />
        </div>
      )}
    </Disclosure>
  )
}

export function Notes({ notes }: { notes: string[] }) {
  if (!notes.length) return null
  return (
    <section className="card px-4 py-3">
      <h2 className="mb-2 flex items-center gap-2 text-sm font-medium text-ink">
        <NotebookPen className="size-4 text-accent-ink" aria-hidden /> Notes
      </h2>
      <ul className="space-y-1 text-sm text-muted">
        {notes.map((n) => (
          <li key={n}>{n}</li>
        ))}
      </ul>
    </section>
  )
}

export function ReportDrawer({ report }: { report: Record<string, unknown> }) {
  return (
    <Dialog.Root>
      <Dialog.Trigger className="inline-flex h-8 items-center gap-2 rounded-lg border border-border-strong bg-raised px-3 text-xs font-medium text-ink hover:bg-sunken">
        <FileJson className="size-3.5" aria-hidden /> Report
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-50 bg-black/50 backdrop-blur-sm" />
        <Dialog.Content className="fixed inset-y-0 right-0 z-50 flex w-[min(560px,96vw)] flex-col border-l border-border bg-surface shadow-2xl outline-none">
          <div className="flex items-center justify-between border-b border-border px-4 py-3">
            <Dialog.Title className="text-sm font-semibold">Run report</Dialog.Title>
            <Dialog.Close aria-label="Close report" className="grid size-8 place-items-center rounded-lg text-muted hover:bg-raised hover:text-ink">
              <X className="size-4" aria-hidden />
            </Dialog.Close>
          </div>
          <Dialog.Description className="sr-only">Every setting and result of the run, as JSON.</Dialog.Description>
          <pre className="num flex-1 overflow-auto p-4 text-xs leading-relaxed text-muted">{JSON.stringify(report, null, 2)}</pre>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  )
}

export function ExportLinks({ links }: { links: { label: string; href: string }[] }) {
  return (
    <div className="flex flex-wrap gap-2">
      {links.map((l) => (
        <a
          key={l.href}
          href={downloadUrl(l.href)}
          download
          className="inline-flex h-8 items-center gap-2 rounded-lg border border-border-strong bg-raised px-3 text-xs font-medium text-ink hover:bg-sunken"
        >
          <Download className="size-3.5" aria-hidden /> {l.label}
        </a>
      ))}
    </div>
  )
}

/** Confusion matrix as a heat-table (one-hue sequential ramp; counts always printed). */
export function ConfusionMatrix({ cm }: { cm: ConfusionView & { row_labels?: string[] } }) {
  const theme = useUi((s) => s.theme)
  const ramp = SEQUENTIAL[theme]
  const rows = cm.row_labels ?? cm.labels
  return (
    <div className="overflow-x-auto">
      <table className="text-sm">
        <caption className="mb-2 text-left text-xs text-muted">Rows: actual class · columns: predicted class · darker = more days</caption>
        <thead>
          <tr>
            <th scope="col" className="px-3 py-2 text-left text-xs font-medium text-muted">actual ↓ / predicted →</th>
            {cm.labels.map((l) => (
              <th key={l} scope="col" className="px-3 py-2 text-center text-xs font-medium text-muted">{l}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {cm.counts.map((row, i) => (
            <tr key={rows[i]}>
              <th scope="row" className="px-3 py-2 text-left text-xs font-medium text-muted">{rows[i]}</th>
              {row.map((v, j) => {
                const step = cm.max > 0 ? Math.min(Math.round((v / cm.max) * (ramp.length - 1)), ramp.length - 1) : 0
                const dark = theme === 'dark' ? step >= 3 : step >= 4
                return (
                  <td key={j} className="p-1">
                    <span
                      className="num grid h-12 min-w-16 place-items-center rounded-md text-sm font-medium"
                      style={{ background: ramp[step], color: dark ? '#ffffff' : 'var(--ink)' }}
                    >
                      {v.toLocaleString('en-US')}
                    </span>
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
