import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'
import FindingsPage from './FindingsPage'

describe('Findings page (spec 014 FR-002–FR-004)', () => {
  it('shows every verdict with the server text', async () => {
    renderApp(<FindingsPage />)
    await screen.findByRole('heading', { level: 2, name: 'The answers' })
    for (const v of fx.findings.verdicts) {
      const card = screen.getByRole('article', { name: v.title })
      expect(card).toHaveTextContent(v.answer!)
      expect(card).toHaveTextContent(v.text)
    }
    expect(screen.getByText(fx.findings.provenance!.fingerprint_full!)).toBeInTheDocument()
  })

  it('shows the saved tables verbatim and switches tabs', async () => {
    const user = userEvent.setup()
    renderApp(<FindingsPage />)
    await screen.findByRole('heading', { level: 2, name: 'The answers' })
    const first = fx.findings.tables[0]
    const table = screen.getByRole('table', { name: first.title })
    expect(table).toHaveTextContent(Object.values(first.table.rows[0].cells)[2].text)
    const bt = fx.findings.tables.find((t) => t.key === 'holdout_backtest')!
    await user.click(screen.getByRole('tab', { name: bt.title }))
    expect(screen.getByRole('table', { name: bt.title })).toHaveTextContent(bt.table.rows[0].cells['Net return'].text)
    expect(screen.getByTestId('chart-canvas')).toBeInTheDocument()
  })

  it('explains the empty state when no holdout run exists', async () => {
    server.use(http.get('/api/findings', () => HttpResponse.json({ ...fx.findings, available: false, verdicts: [], equity: {}, kpis: [] })))
    renderApp(<FindingsPage />)
    expect(await screen.findByText('No completed holdout run yet')).toBeInTheDocument()
    expect(screen.getByRole('heading', { level: 2, name: 'Development record (walk-forward)' })).toBeInTheDocument()
  })
})
