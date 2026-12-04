import { screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { beforeEach, describe, expect, it } from 'vitest'
import { useResults } from '@/state/results'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'
import ComparePage from './ComparePage'

const req = fx.leaderboard.request
const query = new URLSearchParams(Object.entries(req).map(([k, v]) => [k, Array.isArray(v) ? v.join(',') : String(v)])).toString()

describe('Compare page', () => {
  beforeEach(() => useResults.setState({ run: null, comparison: null }))

  it('disables Compare without models and says why', async () => {
    server.use(http.post('/api/comparisons/estimate', () =>
      HttpResponse.json({ issues: [{ field: 'models', message: 'Choose at least one model to compare.' }], n_fits: null, reused: [], slow: [], text: null, slow_warning: null })))
    renderApp(<ComparePage />, { route: '/compare?models=' })
    const rail = (await screen.findAllByRole('complementary', { name: 'Inputs' }))[0]
    expect(await within(rail).findByText('Choose at least one model to compare.')).toBeInTheDocument()
    expect(within(rail).getByRole('button', { name: /Compare models/ })).toBeDisabled()
  })

  it('shows the estimate with reused runs (FR-016)', async () => {
    server.use(http.post('/api/comparisons/estimate', () =>
      HttpResponse.json({ ...fx.compareEstimate, reused: ['garch'], text: 'About 3 fits (1 models × 2 folds + naive); 1 reused from finished runs.' })))
    renderApp(<ComparePage />, { route: `/compare?${query}` })
    expect(await screen.findAllByText(/1 reused from finished runs/)).not.toHaveLength(0)
  })

  it('renders the leaderboard and switches basis with one leaderboard request (FR-017)', async () => {
    const user = userEvent.setup()
    const bases: string[] = []
    server.use(http.get('/api/comparisons/:id/leaderboard', ({ request }) => {
      const b = new URL(request.url).searchParams.get('basis') ?? ''
      bases.push(b)
      return HttpResponse.json(b === 'gross' ? fx.leaderboardGross : fx.leaderboard)
    }))
    useResults.getState().setComparison(fx.leaderboard.comparison_id, req)
    renderApp(<ComparePage />, { route: `/compare?${query}` })
    expect(await screen.findByRole('heading', { level: 1, name: fx.leaderboard.view.header.title })).toBeInTheDocument()
    const table = screen.getByRole('table', { name: 'Model leaderboard' })
    const best = fx.leaderboard.view.table.rows.find((r) => r.highlight)!
    expect(within(table).getByText(best.label).closest('tr')).toHaveClass('bg-highlight')
    for (const bar of fx.leaderboard.view.sharpe) expect(screen.getAllByText(bar.value.text).length).toBeGreaterThan(0)
    await user.click(screen.getByRole('radio', { name: 'Gross (before costs)' }))
    await screen.findByText(fx.leaderboardGross.view.caption)
    expect(bases).toEqual(['net', 'gross'])
  })

  it('lists a failed model and keeps the others', async () => {
    const view = { ...fx.leaderboard.view, failed: [{ key: 'kalman', label: 'Kalman Filter', message: 'Unexpected error during fit' }] }
    server.use(http.get('/api/comparisons/:id/leaderboard', () => HttpResponse.json({ ...fx.leaderboard, view })))
    useResults.getState().setComparison(fx.leaderboard.comparison_id, req)
    renderApp(<ComparePage />, { route: `/compare?${query}` })
    expect(await screen.findByText('Kalman Filter failed and is not in the leaderboard')).toBeInTheDocument()
  })

  it('marks the leaderboard stale when the models change (FR-008)', async () => {
    const user = userEvent.setup()
    useResults.getState().setComparison(fx.leaderboard.comparison_id, req)
    renderApp(<ComparePage />, { route: `/compare?${query}` })
    await screen.findByRole('heading', { level: 1, name: fx.leaderboard.view.header.title })
    await user.click(screen.getAllByRole('checkbox', { name: /LSTM$/ })[0])
    await waitFor(() => expect(screen.getByText(/press Compare models to update them/)).toBeInTheDocument())
  })
})
