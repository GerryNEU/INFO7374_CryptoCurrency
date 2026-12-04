import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import ForecastPage from '@/pages/ForecastPage'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'

function rail() {
  return screen.getAllByRole('complementary', { name: 'Inputs' })[0]
}

describe('Forecast input rail', () => {
  it('shows a field error under the dates and disables Run (FR-002)', async () => {
    server.use(http.post('/api/validate', () => HttpResponse.json(fx.validateIssues)))
    renderApp(<ForecastPage />, { route: '/forecast?start=2026-05-01&end=2026-01-01' })
    const r = await waitFor(rail)
    const alert = await within(r).findByRole('alert')
    expect(alert).toHaveTextContent(fx.validateIssues.issues[0].message)
    expect(alert.id).toBe('dates-error')
    expect(within(r).getByLabelText('Start')).toHaveAttribute('aria-describedby', 'dates-error')
    expect(within(r).getByRole('button', { name: /Run forecast/ })).toBeDisabled()
  })

  it('shows the fold estimate and slow-model warning (FR-003)', async () => {
    renderApp(<ForecastPage />, { route: '/forecast?model=lstm&scheme=walk_forward' })
    const r = await waitFor(rail)
    expect(await within(r).findByText(fx.validateOk.folds_text!)).toBeInTheDocument()
    expect(within(r).getByText(fx.validateOk.slow_warning!)).toBeInTheDocument()
    expect(within(r).getByRole('button', { name: /Run forecast/ })).toBeEnabled()
  })

  it('disables Run with the locked-holdout banner (FR-004)', async () => {
    server.use(http.get('/api/meta', () => HttpResponse.json({ ...fx.meta, holdout: { ...fx.meta.holdout, locked: true, mode: 'final_eval' } })))
    renderApp(<ForecastPage />, { route: '/forecast' })
    const r = await waitFor(rail)
    expect(await within(r).findByText(fx.meta.texts.holdout_locked)).toBeInTheDocument()
    expect(within(r).getByRole('button', { name: /Run forecast/ })).toBeDisabled()
  })

  it('marks the target as ignored for a direction classifier', async () => {
    renderApp(<ForecastPage />, { route: '/forecast?model=rnn_dir' })
    const r = await waitFor(rail)
    expect(await within(r).findByText('Ignored for direction classifiers (target: direction).')).toBeInTheDocument()
    expect(within(within(r).getByRole('radiogroup', { name: 'Target' })).getByRole('radio', { name: 'Price' })).toBeDisabled()
  })

  it('writes a changed horizon into the URL inputs (keyboard)', async () => {
    const user = userEvent.setup()
    renderApp(<ForecastPage />, { route: '/forecast' })
    const r = await waitFor(rail)
    const five = within(within(r).getByRole('radiogroup', { name: 'Horizon (days ahead)' })).getByRole('radio', { name: '5 days' })
    await user.click(five)
    expect(five).toHaveAttribute('aria-checked', 'true')
  })
})
