/**
 * End-to-end demo checks (spec 013 T076) against the real API on synthetic data
 * (tests/api/e2e_server.py) serving the built app: npm run build && npm run e2e.
 */

import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'

const RUN = '/forecast?model=garch&scheme=quick_split&start=2024-06-01'
const SLOW = '/forecast?model=lstm&scheme=walk_forward&start=2021-06-01'

async function a11y(page: Page, label: string) {
  for (const theme of ['dark', 'light'] as const) {
    await page.evaluate((t) => (document.documentElement.dataset.theme = t), theme)
    await page.waitForTimeout(450) // let colour transitions and the page fade finish before measuring
    const res = await new AxeBuilder({ page }).analyze()
    const bad = res.violations.filter((v) => v.impact === 'serious' || v.impact === 'critical')
    expect(bad.map((v) => `${label}/${theme}: ${v.id} ${v.nodes.map((n) => n.target.join(' ')).join(', ')}`)).toEqual([])
  }
  await page.evaluate(() => (document.documentElement.dataset.theme = 'light'))
}

async function runForecast(page: Page) {
  await page.getByRole('button', { name: 'Run forecast' }).first().click()
  await expect(page.getByText('Actual vs forecast')).toBeVisible({ timeout: 120_000 })
}

test('overview → quick start → forecast → backtest → compare', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('article', { name: 'Bitcoin' })).toBeVisible()
  await a11y(page, 'overview')
  await page.getByRole('link', { name: 'Quick start: forecast Bitcoin' }).click()
  await expect(page).toHaveURL(/\/forecast\?ticker=BTC-USD/)
  await page.goto(RUN)
  await runForecast(page)
  await expect(page.getByRole('table', { name: /Error metrics/ })).toBeVisible()
  await a11y(page, 'forecast')

  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Backtest' }).click()
  await expect(page.getByText('Equity (start = 1)')).toBeVisible({ timeout: 60_000 })
  await a11y(page, 'backtest')

  // SC-005: a knob change updates the page in under a second, without a job.
  const cost = page.getByLabel('Cost per side').first()
  const t0 = Date.now()
  const reply = page.waitForResponse((r) => r.url().includes('/backtest?') && r.url().includes('cost_per_side=0.002'))
  await cost.fill('0.2')
  await reply
  await expect(page.getByText('cost 0.2% per side')).toBeVisible()
  expect(Date.now() - t0).toBeLessThan(1000)

  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Compare' }).click()
  await page.getByRole('button', { name: 'Compare models' }).first().click()
  await expect(page.getByText('Sharpe ranking')).toBeVisible({ timeout: 120_000 })
  await a11y(page, 'compare')
  await page.getByRole('radio', { name: 'Gross (before costs)' }).click()
  await expect(page.getByText(/^Showing gross figures/)).toBeVisible()
})

test('models and findings pages render and pass axe (spec 014)', async ({ page }) => {
  await page.goto('/models')
  await expect(page.getByRole('heading', { level: 2, name: 'GARCH(1,1)' })).toBeVisible()
  expect(await page.locator('.katex').count()).toBeGreaterThan(15)
  await a11y(page, 'models')
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Findings' }).click()
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await a11y(page, 'findings')
})

test('field errors appear quickly without a download (SC-003)', async ({ page }) => {
  await page.goto('/forecast')
  await expect(page.getByRole('button', { name: 'Run forecast' }).first()).toBeEnabled()
  const start = page.getByLabel('Start').first()
  const t0 = Date.now()
  await start.fill('2026-05-30')
  await page.getByLabel('End').first().fill('2026-01-01')
  await expect(page.locator('#dates-error').first()).toBeVisible()
  expect(Date.now() - t0).toBeLessThan(500 + 250)          // 250 ms debounce + < 0.5 s to show
  await expect(page.getByRole('button', { name: 'Run forecast' }).first()).toBeDisabled()
})

test('stop mid-run saves nothing; reload mid-run reattaches', async ({ page }) => {
  await page.goto(SLOW)
  await page.getByRole('button', { name: 'Run forecast' }).first().click()
  await expect(page.getByText(/Fold \d+ of \d+/).first()).toBeVisible({ timeout: 60_000 })
  await page.reload()
  await expect(page.getByRole('button', { name: 'Stop' }).first()).toBeVisible({ timeout: 30_000 })
  await expect(page.getByText(/Fold \d+ of \d+/).first()).toBeVisible()
  const t0 = Date.now()
  await page.getByRole('button', { name: 'Stop' }).first().click()
  await expect(page.getByText('Run stopped — no results were saved.')).toBeVisible()
  expect(Date.now() - t0).toBeLessThan(3000)                // SC-004
  await expect(page.getByRole('button', { name: 'Run forecast' }).first()).toBeEnabled({ timeout: 60_000 })
  // nothing was stored: no LSTM result appears (an earlier finished run may still be shown, FR-008a)
  await expect(page.getByRole('heading', { level: 1, name: /LSTM/ })).toHaveCount(0)
})

test('768 px: drawer for inputs, no horizontal overflow with results (FR-025)', async ({ page }) => {
  await page.setViewportSize({ width: 768, height: 1000 })
  await page.goto(RUN)
  await page.getByRole('button', { name: 'Inputs' }).click()
  await expect(page.getByRole('dialog', { name: 'Inputs' })).toBeVisible()
  await page.getByRole('dialog').getByRole('button', { name: 'Run forecast' }).click()
  await page.keyboard.press('Escape')
  await expect(page.getByRole('dialog')).toHaveCount(0)
  await expect(page.getByText('Actual vs forecast')).toBeVisible({ timeout: 120_000 })
  await page.goto('/compare?scheme=quick_split&start=2024-06-01&models=garch,kalman')
  await page.getByRole('button', { name: 'Inputs' }).click()
  await page.getByRole('dialog').getByRole('button', { name: 'Compare models' }).click()
  await page.keyboard.press('Escape')
  await expect(page.getByText('Sharpe ranking')).toBeVisible({ timeout: 120_000 })
  for (const path of ['/', RUN, `/backtest?${RUN.split('?')[1]}`, '/compare?scheme=quick_split&start=2024-06-01&models=garch,kalman',
    '/forecast?model=rnn_dir&scheme=quick_split&start=2024-06-01']) {
    await page.goto(path)
    await page.waitForLoadState('networkidle')
    await page.waitForTimeout(300)
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)
    expect(overflow, path).toBeLessThanOrEqual(0)
  }
})

test('theme choice persists across reloads (FR-023)', async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')           // the terminal is the default
  await page.getByRole('button', { name: 'Switch to light theme' }).click()
  await page.reload()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await expect(page.getByRole('button', { name: 'Switch to dark theme' })).toBeVisible()
})

test('navigating to another page starts at the top', async ({ page }) => {
  await page.goto('/')
  await page.evaluate(() => window.scrollTo(0, 900))
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name: 'Compare' }).click()
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(0)
})
