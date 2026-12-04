import { act, render, screen, waitFor } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { http, HttpResponse } from 'msw'
import { useEffect } from 'react'
import { beforeEach, describe, expect, it } from 'vitest'
import { Toaster } from '@/components/feedback/Toaster'
import type { Job } from '@/api/types'
import { useResults } from '@/state/results'
import { fx } from '@/test/fixtures'
import { jobById } from '@/test/handlers'
import { server } from '@/test/server'
import { JobProvider, useJob } from './useJob'

const running = (done: number, total = 4, status: Job['status'] = 'running'): Job => ({
  ...fx.jobFinished, status, finished_at: null, progress: { done, total, label: 'garch', fold: done },
})

let ctx: ReturnType<typeof useJob>
function Probe() {
  const job = useJob()
  useEffect(() => {
    ctx = job
  })
  return <p data-testid="job">{job.job ? `${job.job.status} ${job.job.progress.done}/${job.job.progress.total}` : 'none'}</p>
}

function mount() {
  const client = new QueryClient()
  return render(
    <QueryClientProvider client={client}>
      <JobProvider>
        <Probe />
        <Toaster />
      </JobProvider>
    </QueryClientProvider>,
  )
}

describe('useJob', () => {
  beforeEach(() => useResults.setState({ run: null, comparison: null }))

  it('follows progress by polling and shows the result when finished', async () => {
    let polls = 0
    server.use(
      http.post('/api/runs', () => HttpResponse.json({ result_id: fx.jobFinished.result_id, job: running(0) }, { status: 202 })),
      jobById(() => {
        polls += 1
        return polls < 3 ? running(polls) : fx.jobFinished
      }),
    )
    mount()
    await act(() => ctx.startRun(fx.runForecaster.request))
    await waitFor(() => expect(screen.getByTestId('job')).toHaveTextContent('running 1/4'))
    await waitFor(() => expect(screen.getByTestId('job')).toHaveTextContent('finished'), { timeout: 4000 })
    expect(useResults.getState().run?.id).toBe(fx.jobFinished.result_id)
  })

  it('reattaches to the active job after a reload (FR-008a)', async () => {
    server.use(
      http.get('/api/jobs/current', () => HttpResponse.json({ job: running(2) })),
      jobById(() => running(3)),
    )
    mount()
    await waitFor(() => expect(screen.getByTestId('job')).toHaveTextContent(/running [23]\/4/))
  })

  it('restores the result of a job that finished while the page was closed', async () => {
    server.use(http.get('/api/jobs/current', () => HttpResponse.json({ job: fx.jobFinished })))
    mount()
    await waitFor(() => expect(useResults.getState().run?.id).toBe(fx.jobFinished.result_id))
  })

  it('confirms Stop at once and stores nothing (SC-004)', async () => {
    server.use(
      http.get('/api/jobs/current', () => HttpResponse.json({ job: running(1) })),
      jobById(() => running(1)),
      http.delete('/api/jobs/:id', () => HttpResponse.json(running(1, 4, 'stopping'), { status: 202 })),
    )
    mount()
    await waitFor(() => expect(screen.getByTestId('job')).toHaveTextContent('running'))
    await act(() => ctx.stop())
    expect(screen.getByText('Run stopped — no results were saved.')).toBeInTheDocument()
    expect(screen.getByTestId('job')).toHaveTextContent('stopping')
    expect(useResults.getState().run).toBeNull()
  })

  it('surfaces a failed job and a 409 conflict', async () => {
    server.use(
      http.post('/api/runs', () => HttpResponse.json(
        { error: { step: 'input', message: 'A run or comparison is already in progress', hint: null, issues: [] }, active_job: running(1) },
        { status: 409 })),
      jobById(() => ({ ...running(2), status: 'failed', error: { step: 'data', message: 'Data unavailable', hint: 'Check the network', issues: [] } })),
    )
    mount()
    await act(() => ctx.startRun(fx.runForecaster.request))
    expect(ctx.startError?.status).toBe(409)
    await waitFor(() => expect(screen.getByTestId('job')).toHaveTextContent('failed'))
    expect(ctx.job?.error?.message).toBe('Data unavailable')
  })
})
