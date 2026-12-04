/**
 * The background job of this browser (spec 013 FR-005–FR-009, FR-008a; research R3).
 *
 * Starts runs and comparisons, follows their progress over server-sent events (polling where
 * EventSource is missing), stops them, and on mount reattaches to the server's current job, so a
 * reload mid-run shows the live progress and Stop again.
 */

import { useQueryClient } from '@tanstack/react-query'
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { useResults } from '@/state/results'
import { useToasts } from '@/state/toasts'
import { api, ApiError } from './client'
import type { Accepted, ComparisonBody, Job, RunRequest } from './types'

export const TERMINAL = ['finished', 'stopped', 'failed'] as const
export const POLL_MS = 500

export function isTerminal(job: Job | null | undefined): boolean {
  return !!job && (TERMINAL as readonly string[]).includes(job.status)
}

export function isBusy(job: Job | null | undefined): boolean {
  return !!job && (job.status === 'queued' || job.status === 'running')
}

interface JobContext {
  job: Job | null
  connection: 'ok' | 'lost'
  /** The last start error (409, 422, 423 …), shown by the run controls. */
  startError: ApiError | null
  startRun: (body: RunRequest) => Promise<void>
  startComparison: (body: ComparisonBody) => Promise<void>
  stop: () => Promise<void>
  dismissError: () => void
}

const Ctx = createContext<JobContext | null>(null)

export function JobProvider({ children }: { children: ReactNode }) {
  const [job, setJob] = useState<Job | null>(null)
  const [connection, setConnection] = useState<'ok' | 'lost'>('ok')
  const [startError, setStartError] = useState<ApiError | null>(null)
  const unsubscribe = useRef<() => void>(() => {})
  const queryClient = useQueryClient()
  const push = useToasts((s) => s.push)
  const setRun = useResults((s) => s.setRun)
  const setComparison = useResults((s) => s.setComparison)
  const stoppedByUser = useRef(new Set<string>())

  const settle = useCallback(
    (j: Job) => {
      if (j.status === 'finished') {
        if (j.kind === 'run') setRun(j.result_id, j.request as unknown as RunRequest)
        else setComparison(j.result_id, j.request as unknown as ComparisonBody)
        queryClient.invalidateQueries({ queryKey: [j.kind === 'run' ? 'run' : 'comparison', j.result_id] })
      } else if (j.status === 'stopped' && !stoppedByUser.current.has(j.job_id)) {
        push({ tone: 'warn', title: j.kind === 'run' ? 'Run stopped — no results were saved.' : 'Comparison stopped — no results were saved.' })
      }
    },
    [push, queryClient, setComparison, setRun],
  )

  const follow = useCallback(
    (initial: Job) => {
      unsubscribe.current()
      setJob(initial)
      if (isTerminal(initial)) return
      let closed = false
      const onSnapshot = (j: Job) => {
        if (closed) return
        setJob(j)
        setConnection('ok')
        if (isTerminal(j)) {
          closed = true
          cleanup()
          settle(j)
        }
      }
      let cleanup = () => {}
      if (typeof EventSource !== 'undefined') {
        const es = new EventSource(`/api/jobs/${initial.job_id}/events`)
        const handler = (e: MessageEvent) => onSnapshot(JSON.parse(e.data) as Job)
        es.addEventListener('status', handler)
        es.addEventListener('progress', handler)
        es.onerror = () => {
          if (closed) return
          setConnection('lost')
          // EventSource reconnects by itself; also re-read the job in case it ended meanwhile.
          api.get<Job>(`/jobs/${initial.job_id}`).then(onSnapshot).catch(() => {})
        }
        es.onopen = () => setConnection('ok')
        cleanup = () => es.close()
      } else {
        const id = setInterval(() => {
          api.get<Job>(`/jobs/${initial.job_id}`).then(onSnapshot).catch(() => setConnection('lost'))
        }, POLL_MS)
        cleanup = () => clearInterval(id)
      }
      unsubscribe.current = () => {
        closed = true
        cleanup()
      }
    },
    [settle],
  )

  // Reattach after a reload (FR-008a): the active job, or the result of one that ended meanwhile.
  useEffect(() => {
    let cancelled = false
    api
      .get<{ job: Job | null }>('/jobs/current')
      .then(({ job: current }) => {
        if (cancelled || !current) return
        if (!isTerminal(current) || current.status === 'stopping') follow(current)
        else {
          setJob(current)
          const shown = useResults.getState()
          if (current.status === 'finished') {
            if (current.kind === 'run' && !shown.run) setRun(current.result_id, current.request as unknown as RunRequest)
            if (current.kind === 'comparison' && !shown.comparison) setComparison(current.result_id, current.request as unknown as ComparisonBody)
          }
        }
      })
      .catch(() => {})
    return () => {
      cancelled = true
      unsubscribe.current()
    }
  }, [follow, setComparison, setRun])

  const start = useCallback(
    async (path: '/runs' | '/comparisons', body: RunRequest | ComparisonBody) => {
      setStartError(null)
      try {
        const res = await api.post<Accepted>(path, body)
        if (res.job) follow(res.job as Job)
        else if (path === '/runs') setRun(res.result_id, body as RunRequest)
        else setComparison(res.result_id, body as ComparisonBody)
      } catch (err) {
        if (err instanceof ApiError) {
          setStartError(err)
          if (err.status === 409 && err.activeJob) follow(err.activeJob)
        } else throw err
      }
    },
    [follow, setComparison, setRun],
  )

  const stop = useCallback(async () => {
    if (!job || isTerminal(job)) return
    stoppedByUser.current.add(job.job_id)
    const label = job.kind === 'run' ? 'Run' : 'Comparison'
    push({ tone: 'warn', title: `${label} stopped — no results were saved.`, body: 'The fold in progress finishes in the background.' })
    try {
      setJob(await api.delete<Job>(`/jobs/${job.job_id}`))
    } catch {
      /* the job ended meanwhile; the stream reports its final state */
    }
  }, [job, push])

  const value = useMemo<JobContext>(
    () => ({
      job, connection, startError,
      startRun: (b) => start('/runs', b),
      startComparison: (b) => start('/comparisons', b),
      stop,
      dismissError: () => setStartError(null),
    }),
    [job, connection, startError, start, stop],
  )
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>
}

export function useJob(): JobContext {
  const ctx = useContext(Ctx)
  if (!ctx) throw new Error('useJob must be used inside <JobProvider>')
  return ctx
}
