/**
 * Models: the course guideline's equations next to what this project implements and why (spec 014
 * FR-001). Equations and notes are static content; the settings tables come from the server
 * (`registry.model_config`, i.e. configs/models/*.yaml).
 */

import { BookOpen } from 'lucide-react'
import type { ReactNode } from 'react'
import { ApiError } from '@/api/client'
import { useModels } from '@/api/queries'
import type { ModelInfo } from '@/api/types'
import { PageSkeleton } from '@/components/feedback/Skeleton'
import { ErrorState } from '@/components/feedback/States'
import { Math } from '@/components/models/Math'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'
import { entityColor } from '@/theme/palette'

interface Section {
  keys: string[]
  title: string
  kicker: string
  guideline: string[]
  guidelineNote?: ReactNode
  implemented: ReactNode[]
  ours?: { label: string; tex: string }[]
}

const SECTIONS: Section[] = [
  {
    keys: ['garch'],
    kicker: 'Volatility model',
    title: 'GARCH(1,1)',
    guideline: [
      String.raw`r_t = \mu + \sigma_t \varepsilon_t`,
      String.raw`\sigma_t^2 = \omega + \alpha\,(r_{t-1}-\mu)^2 + \beta\,\sigma_{t-1}^2`,
      String.raw`\sigma_1^2 = \frac{\omega}{1-\alpha}`,
    ],
    ours: [{ label: 'Default initial variance (GARCH(1,1) long-run variance)', tex: String.raw`\sigma_1^2 = \frac{\omega}{1-\alpha-\beta}` }],
    implemented: [
      <>Fitted by maximum likelihood with <code>arch</code> on each training window; returns are scaled ×100 for estimation only.</>,
      <>The guideline's <Math display={false} tex={String.raw`\omega/(1-\alpha)`} /> is the long-run variance of an ARCH(1). With BTC's β ≈ 0.8–0.9 the GARCH(1,1) value <Math display={false} tex={String.raw`\omega/(1-\alpha-\beta)`} /> differs by a large factor, so it is the default; <code>init_variance: guideline</code> reproduces the guideline exactly. Both are tested.</>,
      <>The mean equation is the constant μ, so a price forecast is a drift line: GARCH's value is in σ<sub>t</sub> and the prediction intervals, not the direction.</>,
    ],
  },
  {
    keys: ['kalman'],
    kicker: 'State-space model',
    title: 'Kalman filter',
    guideline: [
      String.raw`y_t = Z\,\alpha_t + \varepsilon_t, \qquad \varepsilon_t \sim \text{i.i.d. } N(0, H)`,
      String.raw`\alpha_t = T\,\alpha_{t-1} + \eta_t, \qquad \eta_t \sim \text{i.i.d. } N(0, Q)`,
    ],
    ours: [{ label: 'Local level, Z = T = 1, on log price', tex: String.raw`y_t = \alpha_t + \varepsilon_t, \quad \alpha_t = \alpha_{t-1} + \eta_t` }],
    implemented: [
      <>Q and H are estimated by maximum likelihood on the training window (<code>statsmodels</code>), never hard-coded.</>,
      <>Forecasts use filtered and predicted states only. The smoother would use future rows, so it is never used; a leakage test guards this.</>,
      <>Standardized innovations <Math display={false} tex={String.raw`v_t/\sqrt{F_t}`} /> are exposed for the residual diagnostics in the report.</>,
    ],
  },
  {
    keys: ['rnn', 'rnn_dir'],
    kicker: 'Neural network',
    title: 'Recurrent neural network',
    guideline: [
      String.raw`a(t) = b + W\,h(t-1) + U\,x(t)`,
      String.raw`h(t) = f\big(a(t)\big), \qquad o(t) = c + V\,h(t)`,
      String.raw`\hat y(t) = \operatorname{softmax}\big(o(t)\big)`,
    ],
    ours: [{ label: 'Regression output (price or log return), MSE loss', tex: String.raw`\hat y(t) = o(t)` }],
    implemented: [
      <>Softmax turns the output into class probabilities, which fits classification. For forecasting a number the output is linear with MSE loss; the softmax form is the separate <b>RNN direction classifier</b> (down / flat / up).</>,
      <>Input: the last 20 log returns; 2 layers of 16 units; early stopping on the chronological tail of the training window (never a random split).</>,
      <>A price target is forecast as log returns and rebuilt into a price, and is always compared with the naive "tomorrow = today" baseline.</>,
    ],
  },
  {
    keys: ['lstm', 'lstm_dir'],
    kicker: 'Neural network',
    title: 'Long short-term memory (LSTM)',
    guideline: [
      String.raw`i(t) = \sigma\big(U_i x(t) + W_i h(t-1) + b_i\big)`,
      String.raw`f(t) = \sigma\big(U_f x(t) + W_f h(t-1) + b_f\big)`,
      String.raw`o(t) = \sigma\big(U_o x(t) + W_o h(t-1) + b_o\big)`,
      String.raw`\tilde C(t) = \tanh\big(U_c x(t) + W_c h(t-1)\big)`,
      String.raw`c(t) = f(t) \circ c(t-1) + i(t) \circ \tilde C(t)`,
      String.raw`h(t) = o(t) \circ \tanh\big(c(t)\big)`,
      String.raw`y(t) = h(t)\,W_y + b_y, \qquad \hat y(t) = \operatorname{softmax}\big(y(t)\big)`,
    ],
    ours: [{ label: 'Direction classifier: three classes with a flat band', tex: String.raw`\text{class} = \begin{cases} \text{up} & r_{t,h} > k\,\sigma_{\text{train}}\sqrt h \\ \text{down} & r_{t,h} < -k\,\sigma_{\text{train}}\sqrt h \\ \text{flat} & \text{otherwise} \end{cases}` }],
    implemented: [
      <>Same windowing, size and chronological early stopping as the RNN; the regressor uses the linear output <Math display={false} tex={String.raw`y(t)`} /> with MSE.</>,
      <>The <b>LSTM direction classifier</b> keeps the guideline's softmax over down / flat / up, with class-weighted cross-entropy; the band width k and σ come from the training window only.</>,
      <>Classifiers trade ±1 or 0 and stay flat when the top probability is below the minimum confidence set on the Backtest page.</>,
    ],
  },
]

function Settings({ model, open }: { model: ModelInfo; open: boolean }) {
  return (
    <details open={open} className="group border-t border-border pt-2">
      <summary className="eyebrow flex cursor-pointer list-none items-center gap-2 py-1 [&::-webkit-details-marker]:hidden">
        <span aria-hidden className="inline-block transition-transform group-open:rotate-90">›</span>
        {model.label} settings
        <code className="font-normal tracking-normal normal-case text-muted">{model.config_file}</code>
      </summary>
      <table className="mt-1 w-full text-sm">
        <caption className="sr-only">{model.label} settings from {model.config_file}</caption>
        <tbody className="grid grid-cols-1 gap-x-6 sm:grid-cols-2">
          {model.settings.map((s) => (
            <tr key={s.key} className="flex justify-between border-b border-border py-1.5">
              <th scope="row" className="pr-3 text-left font-normal text-muted"><code>{s.key}</code></th>
              <td className="num text-right text-ink">{String(s.value)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </details>
  )
}

function ModelSection({ section, models }: { section: Section; models: ModelInfo[] }) {
  const theme = useUi((s) => s.theme)
  const mine = section.keys.map((k) => models.find((m) => m.key === k)).filter((m): m is ModelInfo => !!m)
  return (
    <section className="card p-5 md:p-6" aria-labelledby={`model-${section.keys[0]}`}>
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-border pb-3">
        <div>
          <p className="eyebrow text-accent-ink">{section.kicker}</p>
          <h2 id={`model-${section.keys[0]}`} className="serif mt-1 text-2xl font-bold tracking-tight text-ink">{section.title}</h2>
        </div>
        <div className="flex flex-wrap gap-3">
          {mine.map((m) => (
            <span key={m.key} className="inline-flex items-center gap-1.5 text-xs text-muted">
              <span aria-hidden className="inline-block h-0.5 w-5" style={{ background: entityColor(m.key, theme) }} />
              {m.label}
            </span>
          ))}
        </div>
      </div>
      <div className="mt-4 grid gap-6 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <div className="space-y-4">
          <div>
            <p className="eyebrow mb-1">Course guideline</p>
            <div className="border-l-2 border-rule pl-4 text-ink">
              {section.guideline.map((tex) => <Math key={tex} tex={tex} />)}
            </div>
          </div>
          {section.ours?.map((o) => (
            <div key={o.label}>
              <p className="eyebrow mb-1 text-accent-ink">This project · {o.label}</p>
              <div className="border-l-2 border-[var(--accent-ink)] pl-4 text-ink"><Math tex={o.tex} /></div>
            </div>
          ))}
        </div>
        <div className="space-y-5">
          <div>
            <p className="eyebrow mb-2">How it is implemented</p>
            <ul className="serif space-y-2 text-[15px] leading-relaxed text-ink">
              {section.implemented.map((item, i) => (
                <li key={i} className="flex gap-2.5">
                  <span aria-hidden className="mt-2.5 size-1.5 shrink-0 bg-ink" />
                  <span>{item}</span>
                </li>
              ))}
            </ul>
          </div>
          {mine.map((m, i) => <Settings key={m.key} model={m} open={i === 0} />)}
        </div>
      </div>
    </section>
  )
}

export default function ModelsPage() {
  const models = useModels()
  if (models.isPending) return <PageSkeleton />
  if (models.isError) return <ErrorState message={models.error.message} hint={(models.error as ApiError).hint} />
  return (
    <div className="space-y-8">
      <header className="border-b border-border pb-5">
        <p className="eyebrow text-accent-ink">Models · specification and implementation</p>
        <h1 className="serif mt-2 max-w-4xl text-[34px] leading-tight font-bold tracking-tight text-ink md:text-[42px]">
          From the guideline's equations to the code that runs them
        </h1>
        <p className="serif mt-3 max-w-3xl text-lg leading-relaxed text-muted">
          Each model below shows the course guideline's specification, what this project implements, where it
          deliberately differs and why, and the settings it runs with right now.
        </p>
      </header>
      <aside className={cn('grid gap-4 border-y border-border py-4 md:grid-cols-3')} aria-label="Shared rules">
        {[
          ['One contract', 'Every model implements fit(train) and predict(test) and passes the same perturbation leakage test.'],
          ['Leak-free evaluation', 'Purged walk-forward folds refit each model on past data only; the purge gap is at least the horizon.'],
          ['Naive baseline', String.raw`Every score is shown next to "tomorrow = today": ŷ(t+h) = y(t).`],
        ].map(([t, b]) => (
          <div key={t} className="flex gap-3">
            <BookOpen className="mt-0.5 size-4 shrink-0 text-accent-ink" aria-hidden />
            <p className="text-sm leading-relaxed text-muted"><span className="font-semibold text-ink">{t}. </span>{b}</p>
          </div>
        ))}
      </aside>
      {SECTIONS.map((s) => <ModelSection key={s.title} section={s} models={models.data} />)}
    </div>
  )
}
