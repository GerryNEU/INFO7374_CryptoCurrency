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
      aria-label={`${theme === 'dark' ? 'Paper' : 'Night'}: Switch to ${next} theme`}
      className="inline-flex h-7 items-center gap-1.5 px-1.5 text-[11px] font-semibold tracking-[0.12em] text-muted uppercase hover:text-ink"
    >
      {theme === 'dark' ? <Sun className="size-3.5" aria-hidden /> : <Moon className="size-3.5" aria-hidden />}
      <span aria-hidden>{theme === 'dark' ? 'Paper' : 'Night'}</span>
    </button>
  )
}

const TODAY = new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' })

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
 * Broadsheet masthead + page. The query string is carried by every nav link, so pages share inputs
 * and backtest knobs.
 */
export function AppShell({ children, jobSlot }: { children: ReactNode; jobSlot?: ReactNode }) {
  const { search } = useLocation()
  return (
    <div className="min-h-screen">
      <a href="#main" className="sr-only bg-accent px-3 py-2 text-accent-contrast focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50">
        Skip to content
      </a>
      <header className="bg-surface">
        <div className="mx-auto flex h-9 max-w-[1680px] items-center gap-3 border-b border-border px-4 text-[11px] text-muted lg:px-6">
          <span className="hidden sm:inline">{TODAY}</span>
          <span aria-hidden className="hidden sm:inline">·</span>
          <span className="font-semibold tracking-[0.12em] uppercase">Development edition</span>
          <div className="ml-auto flex items-center gap-3">
            {jobSlot}
            <ThemeToggle />
          </div>
        </div>
        <div className="mx-auto max-w-[1680px] px-4 pt-5 pb-3 text-center lg:px-6">
          <NavLink to={{ pathname: '/', search }} className="inline-flex items-center gap-3 text-ink">
            <Activity className="size-7 shrink-0" strokeWidth={2.25} aria-hidden />
            <span className="serif text-[34px] leading-none font-bold tracking-tight md:text-[46px]">Crypto Forecast Lab</span>
          </NavLink>
          <p className="mt-2 text-[11px] font-semibold tracking-[0.16em] text-muted uppercase">
            INFO7374 · Trading System Engineering · Cryptocurrency Team
          </p>
        </div>
      </header>
      <nav aria-label="Main" className="sticky top-0 z-40 border-y border-rule bg-surface/95 backdrop-blur">
        <div className="mx-auto flex h-11 max-w-[1680px] items-center justify-center gap-0 overflow-x-auto px-2 lg:px-6">
          {NAV.map((n) => (
            <NavLink
              key={n.to}
              to={{ pathname: n.to, search }}
              end={'end' in n ? n.end : undefined}
              className={({ isActive }) =>
                cn(
                  'relative px-2 py-3 text-[11px] font-bold tracking-[0.12em] whitespace-nowrap uppercase transition-colors sm:px-3 sm:text-xs md:px-5',
                  isActive ? 'text-ink after:absolute after:inset-x-2 sm:after:inset-x-3 after:bottom-0 after:h-[3px] after:bg-ink md:after:inset-x-5' : 'text-muted hover:text-ink',
                )
              }
            >
              {n.label}
            </NavLink>
          ))}
        </div>
      </nav>
      <div aria-hidden className="mx-auto h-px max-w-[1680px]" />
      <main id="main" tabIndex={-1} className="mx-auto max-w-[1680px] px-4 py-6 outline-none lg:px-6">
        <PageTransition>{children}</PageTransition>
      </main>
      <footer className="mx-auto max-w-[1680px] px-4 pb-8 lg:px-6">
        <div className="rule-double mb-3" />
        <p className="text-center text-[11px] text-muted">
          Daily closes from Yahoo Finance · models scored out of sample against a naive baseline · every backtest pays transaction costs · INFO7374 final project
        </p>
      </footer>
    </div>
  )
}
