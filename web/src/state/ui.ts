/** UI state (spec 013 research R7): theme (persisted) and the input drawer.
 *
 * Inputs, backtest knobs and the net/gross basis live in the URL query (useRunInputs), which the
 * navigation carries between pages, so Backtest and Compare always share one set of knobs (FR-014).
 */

import { create } from 'zustand'
import { persist } from 'zustand/middleware'
import type { Theme } from '@/theme/palette'

export const THEME_KEY = 'cfl-theme'

interface UiState {
  theme: Theme
  drawerOpen: boolean
  setTheme: (t: Theme) => void
  toggleTheme: () => void
  setDrawer: (open: boolean) => void
}

export function applyTheme(theme: Theme): void {
  document.documentElement.dataset.theme = theme
}

export const useUi = create<UiState>()(
  persist(
    (set, get) => ({
      theme: 'light',
      drawerOpen: false,
      setTheme: (theme) => {
        applyTheme(theme)
        set({ theme })
      },
      toggleTheme: () => get().setTheme(get().theme === 'dark' ? 'light' : 'dark'),
      setDrawer: (drawerOpen) => set({ drawerOpen }),
    }),
    {
      name: THEME_KEY,
      partialize: (s) => ({ theme: s.theme }),
      onRehydrateStorage: () => (state) => {
        if (state) applyTheme(state.theme)
      },
    },
  ),
)
