/** Typed fetch wrapper (spec 013 contracts/http_api.md): every error becomes an ApiError. */

import type { ErrorOut, Issue, Job } from './types'

export class ApiError extends Error {
  readonly status: number
  readonly step: string
  readonly hint: string | null
  readonly issues: Issue[]
  readonly activeJob: Job | null

  constructor(status: number, error: ErrorOut, activeJob: Job | null = null) {
    super(error.message)
    this.name = 'ApiError'
    this.status = status
    this.step = error.step
    this.hint = error.hint ?? null
    this.issues = (error.issues ?? []) as Issue[]
    this.activeJob = activeJob
  }
}

export const API_BASE = '/api'

type Query = Record<string, string | number | boolean | null | undefined>

export function withQuery(path: string, query?: Query): string {
  if (!query) return path
  const params = new URLSearchParams()
  for (const [k, v] of Object.entries(query)) {
    if (v !== undefined && v !== null && v !== '') params.set(k, String(v))
  }
  const qs = params.toString()
  return qs ? `${path}?${qs}` : path
}

async function request<T>(method: string, path: string, body?: unknown, signal?: AbortSignal): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${API_BASE}${path}`, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal,
    })
  } catch (err) {
    if ((err as Error).name === 'AbortError') throw err
    throw new ApiError(0, {
      step: 'config',
      message: 'The forecast server is not reachable.',
      hint: 'Start it with: uvicorn src.api.main:app --reload',
      issues: [],
    })
  }
  const text = await res.text()
  const data = text ? JSON.parse(text) : null
  if (!res.ok) {
    const error: ErrorOut = data?.error ?? { step: 'config', message: `HTTP ${res.status}`, hint: null, issues: [] }
    throw new ApiError(res.status, error, data?.active_job ?? null)
  }
  return data as T
}

export const api = {
  get: <T>(path: string, query?: Query, signal?: AbortSignal) => request<T>('GET', withQuery(path, query), undefined, signal),
  post: <T>(path: string, body: unknown, signal?: AbortSignal) => request<T>('POST', path, body, signal),
  delete: <T>(path: string) => request<T>('DELETE', path),
}

/** URL for a download link (exports are plain GETs). */
export function downloadUrl(path: string, query?: Query): string {
  return `${API_BASE}${withQuery(path, query)}`
}
