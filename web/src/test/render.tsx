import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render } from '@testing-library/react'
import type { ReactElement } from 'react'
import { MemoryRouter } from 'react-router'
import { JobProvider } from '@/api/useJob'
import { Toaster } from '@/components/feedback/Toaster'
import { TooltipProvider } from '@/components/ui/Tooltip'

export function renderApp(ui: ReactElement, { route = '/' }: { route?: string } = {}) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[route]}>
        <TooltipProvider>
          <JobProvider>
            {ui}
            <Toaster />
          </JobProvider>
        </TooltipProvider>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}
