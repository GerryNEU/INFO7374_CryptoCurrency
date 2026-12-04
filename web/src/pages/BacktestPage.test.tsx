import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { beforeEach, describe, expect, it } from 'vitest'
import { useResults } from '@/state/results'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'
import BacktestPage from './BacktestPage'

const req = fx.runForecaster.request
const query = new URLSearchParams(Object.entries(req).map(([k, v]) => [k, String(v)])).toString()
const view = fx.backtest.view

describe('Backtest page', () => {
  beforeEach(() => useResults.setState({ run: null, comparison: null }))

  it('asks for a forecast first when there is no run', async () => {
    renderApp(<BacktestPage />, { route: '/backtest' })
    expect(await screen.findByText('Run a forecast first')).toBeInTheDocument()
  })

  it('shows the server texts verbatim', async () => {
    useResults.getState().setRun(fx.runForecaster.run_id, req)
    renderApp(<BacktestPage />, { route: `/backtest?${query}` })
    expect(await screen.findByRole('heading', { level: 1, name: view.header.title })).toBeInTheDocument()
    for (const k of view.kpis) expect(screen.getAllByText(k.value.text).length).toBeGreaterThan(0)
    const table = screen.getByRole('table', { name: 'Performance before and after transaction costs' })
    for (const row of view.summary.rows) for (const c of Object.values(row.cells)) expect(table).toHaveTextContent(c.text)
    expect(screen.getByText(view.settings_line)).toBeInTheDocument()
    expect(screen.getAllByTestId('chart-canvas')).toHaveLength(3)
  })

  it('re-queries only the backtest when a knob changes (FR-015)', async () => {
    const user = userEvent.setup()
    const seen: string[] = []
    server.use(
      http.get('/api/runs/:id/backtest', ({ request }) => {
        seen.push(new URL(request.url).searchParams.get('cost_per_side') ?? '')
        return HttpResponse.json(fx.backtest)
      }),
      http.post('/api/runs', () => {
        throw new Error('must not refit')
      }),
    )
    useResults.getState().setRun(fx.runForecaster.run_id, req)
    renderApp(<BacktestPage />, { route: `/backtest?${query}` })
    await screen.findByRole('heading', { level: 1, name: view.header.title })
    const cost = screen.getAllByLabelText('Cost per side')[0]
    await user.clear(cost)
    await user.type(cost, '0.2')
    await waitFor(() => expect(seen).toContain('0.002'))
  })

  it('shows the cost error under its field (FR-014)', async () => {
    const user = userEvent.setup()
    server.use(http.get('/api/backtest/validate', ({ request }) =>
      HttpResponse.json({ issues: new URL(request.url).searchParams.get('cost_per_side') === '0'
        ? [{ field: 'cost_per_side', message: 'The cost per side must be above 0% and at most 1%: every backtest charges costs.' }] : [] })))
    useResults.getState().setRun(fx.runForecaster.run_id, req)
    renderApp(<BacktestPage />, { route: `/backtest?${query}` })
    await screen.findByRole('heading', { level: 1, name: view.header.title })
    const cost = screen.getAllByLabelText('Cost per side')[0]
    await user.clear(cost)
    await user.type(cost, '0')
    const err = await screen.findByText(/must be above 0%/, {}, { timeout: 2000 })
    expect(err.closest('[role="alert"]')).toHaveAttribute('id', 'cost_per_side-error')
  })
})
