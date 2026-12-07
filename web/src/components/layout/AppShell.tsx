import { Activity, Moon, Sun } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import { useEffect, type ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'

export const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/forecast', label: 'Forecast' },
  { to: '/backtest', label: 'Backtest' },
  { to: '/compare', label: 'Compare' },
  { to: '/models', label: 'Models' },
  { to: '/findings', label: 'Findings' },
] as const

function ThemeToggle() {
  const theme = useUi((s) => s.theme)
  const toggle = useUi((s) => s.toggleTheme)
  const next = theme === 'dark' ? 'light' : 'dark'
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={`Switch to ${next} theme`}
      title={`Switch to ${next} theme`}
      className="grid size-9 place-items-center rounded-lg border border-border bg-raised text-muted transition-colors hover:text-ink"
    >
      {theme === 'dark' ? <Sun className="size-4" aria-hidden /> : <Moon className="size-4" aria-hidden />}
    </button>
  )
}

/** Fade each page in on navigation (≤ 200 ms; none under reduced motion, FR-026). */
function PageTransition({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  const reduce = useReducedMotion()
  // a new page starts at the top, like a new section of the paper (not at the old scroll position)
  useEffect(() => {
    window.scrollTo({ top: 0 })
  }, [pathname])
  if (reduce) return <>{children}</>
  return (
    <motion.div key={pathname} initial={{ opacity: 0, y: 4 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2, ease: 'easeOut' }}>
      {children}
    </motion.div>
  )
}

/**
 * Terminal shell: one sticky top bar (brand, sections, job status, theme) over the page. The query
 * string is carried by every nav link, so pages share inputs and backtest knobs.
 */
export function AppShell({ children, jobSlot }: { children: ReactNode; jobSlot?: ReactNode }) {
  const { search } = useLocation()
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only bg-accent px-3 py-2 text-accent-contrast focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50">
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b border-border bg-sunken/95 backdrop-blur">
        <div className="mx-auto flex min-h-14 max-w-[1680px] flex-wrap items-center gap-x-6 px-4 lg:px-6">
          <NavLink to={{ pathname: '/', search }} className="flex h-14 items-center gap-2.5 text-ink">
            <Activity className="size-5 shrink-0 text-accent-ink" strokeWidth={2.25} aria-hidden />
            <span className="text-[15px] font-semibold tracking-tight whitespace-nowrap">Crypto Forecast Lab</span>
            <span className="num hidden rounded-md border border-border px-1.5 py-0.5 text-[10px] text-muted sm:inline">INFO7374</span>
          </NavLink>
          <div className="ml-auto flex h-14 items-center gap-3 md:order-last">
            {jobSlot}
            <ThemeToggle />
          </div>
          <nav aria-label="Main" className="-mx-2 flex w-full items-center overflow-x-auto md:mx-0 md:w-auto">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={{ pathname: n.to, search }}
                end={'end' in n ? n.end : undefined}
                className={({ isActive }) =>
                  cn(
                    'relative px-3 py-3 text-[13px] font-medium whitespace-nowrap transition-colors md:py-[18px]',
                    isActive ? 'text-ink after:absolute after:inset-x-3 after:bottom-0 after:h-0.5 after:rounded-full after:bg-accent-ink' : 'text-muted hover:text-ink',
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="mx-auto max-w-[1680px] px-4 py-5 outline-none lg:px-6">
        <PageTransition>{children}</PageTransition>
      </main>
      <footer className="mx-auto max-w-[1680px] px-4 pb-8 lg:px-6">
        <p className="border-t border-border pt-4 text-[11px] text-muted">
          Daily closes from Yahoo Finance · models scored out of sample against a naive baseline · every backtest pays transaction costs · INFO7374 final project
        </p>
      </footer>
    </div>
  )
}
