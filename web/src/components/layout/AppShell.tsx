import { Activity, Moon, Sun } from 'lucide-react'
import { motion, useReducedMotion } from 'motion/react'
import type { ReactNode } from 'react'
import { NavLink, useLocation } from 'react-router'
import { cn } from '@/lib/cn'
import { useUi } from '@/state/ui'

export const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/forecast', label: 'Forecast' },
  { to: '/backtest', label: 'Backtest' },
  { to: '/compare', label: 'Compare' },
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
      className="grid size-9 place-items-center rounded-lg border border-border text-muted transition-colors hover:bg-raised hover:text-ink"
    >
      {theme === 'dark' ? <Sun className="size-4" aria-hidden /> : <Moon className="size-4" aria-hidden />}
    </button>
  )
}

/** Fade and lift each page in on navigation (≤ 200 ms; none under reduced motion, FR-026). */
function PageTransition({ children }: { children: ReactNode }) {
  const { pathname } = useLocation()
  const reduce = useReducedMotion()
  if (reduce) return <>{children}</>
  return (
    <motion.div key={pathname} initial={{ opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.2, ease: 'easeOut' }}>
      {children}
    </motion.div>
  )
}

/** Top bar + page. The query string is carried by every nav link, so pages share inputs and knobs. */
export function AppShell({ children, jobSlot }: { children: ReactNode; jobSlot?: ReactNode }) {
  const { search } = useLocation()
  return (
    <div className="relative min-h-screen">
      <div aria-hidden className="pointer-events-none fixed inset-0 -z-10" style={{ background: 'var(--glow)' }} />
      <a href="#main" className="sr-only rounded-md bg-accent px-3 py-2 text-white focus:not-sr-only focus:absolute focus:top-3 focus:left-3 focus:z-50">
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b border-border bg-bg/80 backdrop-blur-xl">
        <div className="mx-auto flex h-14 max-w-[1680px] items-center gap-4 px-4 lg:px-6">
          <NavLink to={{ pathname: '/', search }} className="flex items-center gap-2.5 pr-2">
            <span className="grid size-8 place-items-center rounded-lg bg-accent text-white shadow-[0_6px_18px_-6px_var(--accent)]">
              <Activity className="size-4" aria-hidden />
            </span>
            <span className="hidden leading-tight sm:block">
              <span className="block text-sm font-semibold tracking-tight">Crypto Forecast Lab</span>
              <span className="block text-[11px] text-muted">INFO7374 · Trading System Engineering</span>
            </span>
          </NavLink>
          <nav aria-label="Main" className="flex items-center gap-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={{ pathname: n.to, search }}
                end={'end' in n ? n.end : undefined}
                className={({ isActive }) =>
                  cn(
                    'rounded-lg px-3 py-1.5 text-sm font-medium transition-colors',
                    isActive ? 'bg-raised text-ink shadow-[inset_0_0_0_1px_var(--border)]' : 'text-muted hover:text-ink',
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            {jobSlot}
            <ThemeToggle />
          </div>
        </div>
      </header>
      <main id="main" tabIndex={-1} className="mx-auto max-w-[1680px] px-4 py-5 outline-none lg:px-6">
        <PageTransition>{children}</PageTransition>
      </main>
    </div>
  )
}
