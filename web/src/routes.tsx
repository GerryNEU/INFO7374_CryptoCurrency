import { lazy, Suspense } from 'react'
import { Route, Routes } from 'react-router'
import { PageSkeleton } from '@/components/feedback/Skeleton'

const OverviewPage = lazy(() => import('@/pages/OverviewPage'))
const ForecastPage = lazy(() => import('@/pages/ForecastPage'))
const BacktestPage = lazy(() => import('@/pages/BacktestPage'))
const ComparePage = lazy(() => import('@/pages/ComparePage'))
const ModelsPage = lazy(() => import('@/pages/ModelsPage'))
const FindingsPage = lazy(() => import('@/pages/FindingsPage'))

export function AppRoutes() {
  return (
    <Suspense fallback={<PageSkeleton />}>
      <Routes>
        <Route path="/" element={<OverviewPage />} />
        <Route path="/forecast" element={<ForecastPage />} />
        <Route path="/backtest" element={<BacktestPage />} />
        <Route path="/compare" element={<ComparePage />} />
        <Route path="/models" element={<ModelsPage />} />
        <Route path="/findings" element={<FindingsPage />} />
        <Route path="*" element={<OverviewPage />} />
      </Routes>
    </Suspense>
  )
}
