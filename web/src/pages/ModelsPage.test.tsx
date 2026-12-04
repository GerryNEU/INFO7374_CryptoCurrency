import { screen, within } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import { fx } from '@/test/fixtures'
import { renderApp } from '@/test/render'
import ModelsPage from './ModelsPage'

describe('Models page (spec 014 FR-001)', () => {
  it('renders the guideline equations as math', async () => {
    const { container } = renderApp(<ModelsPage />)
    await screen.findByRole('heading', { level: 2, name: 'GARCH(1,1)' })
    for (const name of ['Kalman filter', 'Recurrent neural network', 'Long short-term memory (LSTM)'])
      expect(screen.getByRole('heading', { level: 2, name })).toBeInTheDocument()
    expect(container.querySelectorAll('.katex').length).toBeGreaterThan(15)
    expect(container.querySelectorAll('math').length).toBeGreaterThan(15)          // MathML for screen readers
    expect(container.querySelector('.katex-error')).toBeNull()
  })

  it('shows every model setting from the server', async () => {
    renderApp(<ModelsPage />)
    await screen.findByRole('heading', { level: 2, name: 'GARCH(1,1)' })
    for (const m of fx.models) {
      const table = screen.getByRole('table', { name: `${m.label} settings from ${m.config_file}` })
      for (const s of m.settings) {
        const row = within(table).getByRole('rowheader', { name: s.key }).closest('tr')!
        expect(row).toHaveTextContent(String(s.value))
      }
    }
  })
})
