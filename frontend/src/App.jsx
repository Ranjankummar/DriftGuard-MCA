import { Suspense, lazy } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Loading, ToastProvider } from './components/ui'
import AppLayout from './layouts/AppLayout'

// Each page is loaded only when first opened (smaller initial download).
const AnalysisResultsPage = lazy(() => import('./pages/AnalysisResultsPage'))
const DashboardPage = lazy(() => import('./pages/DashboardPage'))
const DatasetsPage = lazy(() => import('./pages/DatasetsPage'))
const ExperimentsPage = lazy(() => import('./pages/ExperimentsPage'))
const HistoryPage = lazy(() => import('./pages/HistoryPage'))
const ModelDetailPage = lazy(() => import('./pages/ModelDetailPage'))
const ModelsPage = lazy(() => import('./pages/ModelsPage'))
const NewAnalysisPage = lazy(() => import('./pages/NewAnalysisPage'))
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'))
const RetrainingPage = lazy(() => import('./pages/RetrainingPage'))
const SettingsPage = lazy(() => import('./pages/SettingsPage'))

export default function App() {
  return (
    <ToastProvider>
      <Suspense fallback={<Loading />}>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<DashboardPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="models/:id" element={<ModelDetailPage />} />
          <Route path="datasets" element={<DatasetsPage />} />
          <Route path="analysis/new" element={<NewAnalysisPage />} />
          <Route path="analyses/:id" element={<AnalysisResultsPage />} />
          <Route path="retraining" element={<RetrainingPage />} />
          <Route path="experiments" element={<ExperimentsPage />} />
          <Route path="history" element={<HistoryPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<NotFoundPage />} />
        </Route>
      </Routes>
      </Suspense>
    </ToastProvider>
  )
}
