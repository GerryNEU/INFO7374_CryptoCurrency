import { screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { beforeEach, describe, expect, it } from 'vitest'
import type { ForecastView } from '@/api/types'
import { useResults } from '@/state/results'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'
import ForecastPage from './ForecastPage'

const fview = fx.runForecaster.view as ForecastView
const req = fx.runForecaster.request
const query = new URLSearchParams(Object.entries(req).map(([k, v]) => [k, String(v)])).toString()

describe('Forecast page', () => {
  beforeEach(() => useResults.setState({ run: null, comparison: null }))

  it('shows the empty state before any run', async () => {
    renderApp(<ForecastPage />, { route: '/forecast' })
    expect(await screen.findByText('Choose the inputs and press Run forecast')).toBeInTheDocument()
  })

  it('shows the server texts verbatim for a finished run', async () => {
    useResults.getState().setRun(fx.runForecaster.run_id, req)
    renderApp(<ForecastPage />, { route: `/forecast?${query}` })
    expect(await screen.findByRole('heading', { level: 1, name: fview.header.title })).toBeInTheDocument()
    for (const k of fview.kpis) expect(screen.getAllByText(k.value.text).length).toBeGreaterThan(0)
    const deltas = fview.kpis.flatMap((k) => (k.delta ? [k.delta.text] : []))
    for (const d of deltas) expect(screen.getByText(d)).toBeInTheDocument()
    const table = screen.getByRole('table', { name: fview.metrics_caption })
    for (const row of fview.metrics.rows) for (const c of Object.values(row.cells)) expect(table).toHaveTextContent(c.text)
    expect(screen.getByText(fview.forward!.y_pred.text)).toBeInTheDocument()
    expect(screen.queryByText(fx.meta.texts.stale)).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: /Forecasts \(CSV\)/ })).toHaveAttribute('href', `/api${fview.exports.csv}`)
  })

  it('marks the result stale when an input changes (FR-008)', async () => {
    const user = userEvent.setup()
    useResults.getState().setRun(fx.runForecaster.run_id, req)
    renderApp(<ForecastPage />, { route: `/forecast?${query}` })
    await screen.findByRole('heading', { level: 1, name: fview.header.title })
    await user.click(screen.getAllByRole('radio', { name: '10 days' })[0])
    expect(await screen.findByText(fx.meta.texts.stale)).toBeInTheDocument()
  })

  it('shows scores and a confusion matrix but no chart for a classifier (FR-012)', async () => {
    server.use(http.get('/api/runs/:id', () => HttpResponse.json(fx.runClassifier)))
    useResults.getState().setRun(fx.runClassifier.run_id, fx.runClassifier.request)
    renderApp(<ForecastPage />, { route: '/forecast?model=rnn_dir' })
    expect(await screen.findByText('Confusion matrix')).toBeInTheDocument()
    expect(screen.queryByTestId('chart-canvas')).not.toBeInTheDocument()
    expect(screen.queryByText(/Forecast past the end date/)).not.toBeInTheDocument()
  })

  it('shows the empty state, not an error, when the shown run is gone after a restart', async () => {
    server.use(http.get('/api/runs/:id', () => HttpResponse.json(
      { error: { step: 'input', message: 'No finished run (the server may have restarted).', hint: null, issues: [] } }, { status: 404 })))
    useResults.getState().setRun('0123456789abcdef', req)
    renderApp(<ForecastPage />, { route: `/forecast?${query}` })
    expect(await screen.findByText('Choose the inputs and press Run forecast')).toBeInTheDocument()
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    await waitFor(() => expect(useResults.getState().run).toBeNull())
  })
})
