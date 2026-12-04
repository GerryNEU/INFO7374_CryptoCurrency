import { screen, within } from '@testing-library/react'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import { server } from '@/test/server'
import OverviewPage from './OverviewPage'

describe('Overview page (FR-000)', () => {
  it('shows a card per coin with the server texts and a quick-start link', async () => {
    renderApp(<OverviewPage />)
    for (const coin of fx.overview.coins) {
      const card = await screen.findByRole('article', { name: coin.name })
      expect(card).toHaveTextContent(coin.latest_close!.text)
      expect(card).toHaveTextContent(coin.change!.text)
      expect(within(card).getByRole('img')).toHaveAccessibleName(expect.stringContaining(coin.name))
      expect(within(card).getByRole('link', { name: `Quick start: forecast ${coin.name}` }))
        .toHaveAttribute('href', `/forecast?ticker=${encodeURIComponent(coin.ticker)}`)
    }
  })

  it('shows a failing coin as an error on its own card only', async () => {
    const coins = fx.overview.coins.map((c) => c.ticker === 'SOL-USD'
      ? { ...c, latest_close: null, change: null, sparkline: [], error: { step: 'data', message: 'Data unavailable: SOL', hint: null, issues: [] } }
      : c)
    server.use(http.get('/api/overview', () => HttpResponse.json({ ...fx.overview, coins })))
    renderApp(<OverviewPage />)
    const sol = await screen.findByRole('article', { name: 'Solana' })
    expect(within(sol).getByRole('alert')).toHaveTextContent('Data unavailable: SOL')
    expect(screen.getByRole('article', { name: 'Bitcoin' })).not.toHaveTextContent('Data unavailable')
  })
})
