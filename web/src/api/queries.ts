/** TanStack Query hooks over the API (spec 013 contracts/http_api.md). */

import { keepPreviousData, useQuery } from '@tanstack/react-query'
import { useDebounced } from '@/lib/useDebounced'
import { api } from './client'
import type { BacktestResponse, Knobs, Meta, Overview, RunRequest, RunResponse, Validation } from './types'

export const DEBOUNCE_MS = 250

export function useMeta() {
  return useQuery({ queryKey: ['meta'], queryFn: () => api.get<Meta>('/meta'), staleTime: Infinity })
}

export function useValidate(run: RunRequest | null) {
  const debounced = useDebounced(run, DEBOUNCE_MS)
  return useQuery({
    queryKey: ['validate', debounced],
    queryFn: ({ signal }) => api.post<Validation>('/validate', debounced, signal),
    enabled: debounced !== null,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })
}

export function useKnobIssues(knobs: Knobs | null) {
  const debounced = useDebounced(knobs, DEBOUNCE_MS)
  return useQuery({
    queryKey: ['knob-issues', debounced],
    queryFn: ({ signal }) =>
      api.get<{ issues: Validation['issues'] }>('/backtest/validate', { ...debounced }, signal),
    enabled: debounced !== null,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
  })
}

export function useRun(runId: string | null) {
  return useQuery({
    queryKey: ['run', runId],
    queryFn: ({ signal }) => api.get<RunResponse>(`/runs/${runId}`, undefined, signal),
    enabled: !!runId,
    staleTime: Infinity,
    retry: false,
  })
}

export function useOverview() {
  return useQuery({ queryKey: ['overview'], queryFn: ({ signal }) => api.get<Overview>('/overview', undefined, signal), staleTime: 5 * 60_000 })
}

export function useBacktest(runId: string | null, knobs: Knobs | null) {
  const debounced = useDebounced(knobs, DEBOUNCE_MS)
  return useQuery({
    queryKey: ['backtest', runId, debounced],
    queryFn: ({ signal }) => api.get<BacktestResponse>(`/runs/${runId}/backtest`, { ...debounced }, signal),
    enabled: !!runId && debounced !== null,
    placeholderData: keepPreviousData,
    staleTime: Infinity,
    retry: false,
  })
}
