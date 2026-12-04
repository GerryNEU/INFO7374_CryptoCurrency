import { http, HttpResponse } from 'msw'
import { fx } from './fixtures'

/** Default API mocks: real fixture payloads; tests override per case with server.use(...). */
export const handlers = [
  http.get('/api/meta', () => HttpResponse.json(fx.meta)),
  http.post('/api/validate', () => HttpResponse.json(fx.validateOk)),
  http.get('/api/overview', () => HttpResponse.json(fx.overview)),
  http.get('/api/models', () => HttpResponse.json(fx.models)),
  http.get('/api/findings', () => HttpResponse.json(fx.findings)),
  http.get('/api/jobs/current', () => HttpResponse.json({ job: null })),
  http.get('/api/runs/:id', () => HttpResponse.json(fx.runForecaster)),
  http.get('/api/runs/:id/backtest', () => HttpResponse.json(fx.backtest)),
  http.get('/api/backtest/validate', () => HttpResponse.json({ issues: [] })),
  http.post('/api/comparisons/estimate', () => HttpResponse.json(fx.compareEstimate)),
  http.get('/api/comparisons/:id/leaderboard', ({ request }) =>
    HttpResponse.json(new URL(request.url).searchParams.get('basis') === 'gross' ? fx.leaderboardGross : fx.leaderboard)),
]

/** GET /api/jobs/:id that leaves /api/jobs/current to its own handler. */
export function jobById(resolve: (id: string) => unknown) {
  return http.get('/api/jobs/:id', ({ params }) => {
    if (params.id === 'current') return undefined
    return HttpResponse.json(resolve(String(params.id)) as never)
  })
}
