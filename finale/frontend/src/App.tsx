import React from 'react'
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { create } from 'zustand'
import { Sidebar } from './components/Sidebar'
import { Topbar } from './components/Topbar'
import { DashboardPage } from './pages/DashboardPage'
import { ModelsPage } from './pages/ModelsPage'
import { TrainingPage } from './pages/TrainingPage'
import { BlendLabPage } from './pages/BlendLabPage'
import { InferencePage } from './pages/InferencePage'
// Removed Reports, Copilot, Settings
import { DataAnalysisPage } from './pages/DataAnalysisPage'
import { api } from './services/api'

interface AppState { sidebarOpen: boolean; setSidebarOpen: (open: boolean) => void }
const useAppStore = create<AppState>((set) => ({ sidebarOpen: false, setSidebarOpen: (open) => set({ sidebarOpen: open }) }))

const API_BASE = (import.meta as any).env?.VITE_API_BASE || 'http://localhost:8000'

// keep API base exported for settings default
export { API_BASE }

// App shell
const AppShell: React.FC = () => (
  <div className="flex h-screen bg-gray-50">
    <Sidebar sidebarOpen={useAppStore.getState().sidebarOpen} setSidebarOpen={(v) => useAppStore.getState().setSidebarOpen(v)} />
    <div className="flex-1 flex flex-col overflow-hidden lg:ml-64">
      <Topbar onOpenSidebar={() => useAppStore.getState().setSidebarOpen(true)} healthFetcher={api.health} />
      <main className="flex-1 overflow-auto p-6">
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/data" element={<DataAnalysisPage />} />
          <Route path="/inference" element={<InferencePage startInference={api.startInference} explainFetcher={api.explain} />} />
          <Route path="/blend" element={<BlendLabPage explainFetcher={api.explain} />} />
          <Route path="/models" element={<ModelsPage modelsFetcher={api.models} explainFetcher={api.explain} />} />
          <Route path="/training" element={<TrainingPage startTraining={api.startTraining} />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  </div>
)

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false } },
})

const App: React.FC = () => (
  <QueryClientProvider client={queryClient}>
    <Router>
      <AppShell />
    </Router>
  </QueryClientProvider>
)

export default App

