/**
 * Which finished run and comparison the pages show (kept for the browser session, so a reload
 * reopens them; a 404 after a server restart shows the empty state instead, spec 013 edge cases).
 */

import { create } from 'zustand'
import { createJSONStorage, persist } from 'zustand/middleware'
import type { ComparisonBody, RunRequest } from '@/api/types'

interface Shown<T> {
  id: string
  request: T
}

interface ResultsState {
  run: Shown<RunRequest> | null
  comparison: Shown<ComparisonBody> | null
  setRun: (id: string, request: RunRequest) => void
  setComparison: (id: string, request: ComparisonBody) => void
  clearRun: () => void
  clearComparison: () => void
}

export const useResults = create<ResultsState>()(
  persist(
    (set) => ({
      run: null,
      comparison: null,
      setRun: (id, request) => set({ run: { id, request } }),
      setComparison: (id, request) => set({ comparison: { id, request } }),
      clearRun: () => set({ run: null }),
      clearComparison: () => set({ comparison: null }),
    }),
    { name: 'cfl-results', storage: createJSONStorage(() => sessionStorage) },
  ),
)
