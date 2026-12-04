import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router'
import { describe, expect, it } from 'vitest'
import { useUi } from '@/state/ui'
import { AppShell } from './AppShell'

function renderShell(path = '/') {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AppShell>
        <Routes>
          {['/', '/forecast', '/backtest', '/compare'].map((p) => (
            <Route key={p} path={p} element={<p>page {p}</p>} />
          ))}
        </Routes>
      </AppShell>
    </MemoryRouter>,
  )
}

describe('AppShell', () => {
  it('reaches every page by keyboard and keeps the query string', async () => {
    const user = userEvent.setup()
    renderShell('/forecast?ticker=ETH-USD&horizon=5')
    const nav = screen.getByRole('navigation', { name: 'Main' })
    const links = Array.from(nav.querySelectorAll('a'))
    expect(links.map((a) => a.textContent)).toEqual(['Overview', 'Forecast', 'Backtest', 'Compare', 'Models', 'Findings'])
    for (const a of links) expect(a.getAttribute('href')).toContain('?ticker=ETH-USD&horizon=5')
    links[2].focus()
    await user.keyboard('{Enter}')
    expect(screen.getByText('page /backtest')).toBeInTheDocument()
    expect(links[2]).toHaveAttribute('aria-current', 'page')
  })

  it('toggles and persists the theme', async () => {
    const user = userEvent.setup()
    useUi.getState().setTheme('dark')
    const { unmount } = renderShell()
    await user.click(screen.getByRole('button', { name: /Switch to light theme/ }))
    expect(document.documentElement.dataset.theme).toBe('light')
    expect(JSON.parse(localStorage.getItem('cfl-theme') ?? '{}').state.theme).toBe('light')
    unmount()
    renderShell()
    expect(screen.getByRole('button', { name: /Switch to dark theme/ })).toBeInTheDocument()
  })

  it('has a skip link to the main content', () => {
    renderShell()
    expect(screen.getByRole('link', { name: 'Skip to content' })).toHaveAttribute('href', '#main')
  })
})
