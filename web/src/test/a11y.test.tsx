/**
 * Accessibility of every page with real fixture data, in both themes (FR-026, SC-008). jsdom cannot
 * compute colour contrast, so that rule runs in the Playwright suite (e2e/demo.spec.ts) instead.
 */

import { screen } from '@testing-library/react'
import type { ReactElement } from 'react'
import { http, HttpResponse } from 'msw'
import { beforeEach, describe, expect, it } from 'vitest'
import { axe } from 'vitest-axe'
import { AppShell } from '@/components/layout/AppShell'
import BacktestPage from '@/pages/BacktestPage'
import ComparePage from '@/pages/ComparePage'
import FindingsPage from '@/pages/FindingsPage'
import ForecastPage from '@/pages/ForecastPage'
import ModelsPage from '@/pages/ModelsPage'
import OverviewPage from '@/pages/OverviewPage'
import { useResults } from '@/state/results'
import { useUi } from '@/state/ui'
import { fx } from './fixtures'
import { renderApp } from './render'
import { server } from './server'

const run = fx.runForecaster.request
const runQuery = new URLSearchParams(Object.entries(run).map(([k, v]) => [k, String(v)])).toString()

const PAGES: { name: string; route: string; page: ReactElement; ready: () => Promise<unknown>; setup?: () => void }[] = [
  { name: 'Overview', route: '/', page: <OverviewPage />, ready: () => screen.findByRole('article', { name: 'Bitcoin' }) },
  {
    name: 'Forecast', route: `/forecast?${runQuery}`, page: <ForecastPage />,
    setup: () => useResults.getState().setRun(fx.runForecaster.run_id, run),
    ready: () => screen.findByRole('heading', { level: 1, name: (fx.runForecaster.view as { header: { title: string } }).header.title }),
  },
  {
    name: 'Forecast (classifier)', route: '/forecast?model=rnn_dir', page: <ForecastPage />,
    setup: () => {
      server.use(http.get('/api/runs/:id', () => HttpResponse.json(fx.runClassifier)))
      useResults.getState().setRun(fx.runClassifier.run_id, fx.runClassifier.request)
    },
    ready: () => screen.findByText('Confusion matrix'),
  },
  {
    name: 'Backtest', route: `/backtest?${runQuery}`, page: <BacktestPage />,
    setup: () => useResults.getState().setRun(fx.runForecaster.run_id, run),
    ready: () => screen.findByRole('heading', { level: 1, name: fx.backtest.view.header.title }),
  },
  {
    name: 'Compare', route: '/compare', page: <ComparePage />,
    setup: () => useResults.getState().setComparison(fx.leaderboard.comparison_id, fx.leaderboard.request),
    ready: () => screen.findByRole('heading', { level: 1, name: fx.leaderboard.view.header.title }),
  },
  { name: 'Forecast (empty)', route: '/forecast', page: <ForecastPage />, ready: () => screen.findByText('Choose the inputs and press Run forecast') },
  { name: 'Models', route: '/models', page: <ModelsPage />, ready: () => screen.findByRole('heading', { level: 2, name: 'GARCH(1,1)' }) },
  { name: 'Findings', route: '/findings', page: <FindingsPage />, ready: () => screen.findByRole('heading', { level: 2, name: 'The answers' }) },
]

describe.each(['dark', 'light'] as const)('accessibility (%s theme)', (theme) => {
  beforeEach(() => {
    useResults.setState({ run: null, comparison: null })
    useUi.getState().setTheme(theme)
  })

  it.each(PAGES)('$name has no axe violations', async ({ route, page, ready, setup }) => {
    setup?.()
    const { container } = renderApp(<AppShell>{page}</AppShell>, { route })
    await ready()
    const results = await axe(container, { rules: { 'color-contrast': { enabled: false } } })
    expect(results).toHaveNoViolations()
  })
})
