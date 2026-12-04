import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { BrowserRouter } from 'react-router'
import { TooltipProvider } from '@/components/ui/Tooltip'
import { AppShell } from '@/components/layout/AppShell'
import { AppRoutes } from '@/routes'
import { JobProvider } from '@/api/useJob'
import { JobPill } from '@/components/layout/JobPill'
import { Toaster } from '@/components/feedback/Toaster'

export function makeQueryClient() {
  return new QueryClient({
    defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
  })
}

const queryClient = makeQueryClient()

export default function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <BrowserRouter>
        <TooltipProvider>
          <JobProvider>
            <AppShell jobSlot={<JobPill />}>
              <AppRoutes />
              <Toaster />
            </AppShell>
          </JobProvider>
        </TooltipProvider>
      </BrowserRouter>
    </QueryClientProvider>
  )
}
