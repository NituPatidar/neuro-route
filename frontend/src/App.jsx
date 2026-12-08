import { lazy, Suspense, useEffect, useState } from 'react'
import { Menu, PanelLeftOpen } from 'lucide-react'
import Navbar, { MobileNavigation, PAGE_LABELS } from './components/Navbar'
import { useNeuroRoute } from './hooks/useNeuroRoute'
import QueryPage from './pages/QueryPage'

const AnalyticsPage = lazy(() => import('./pages/AnalyticsPage'))
const BenchmarkPage = lazy(() => import('./pages/BenchmarkPage'))

export default function App() {
  const [activePage, setActivePage] = useState('query')
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [draftId, setDraftId] = useState(0)
  const state = useNeuroRoute()

  useEffect(() => {
    document.title = PAGE_LABELS[activePage] + ' | NeuroRoute'
    window.scrollTo(0, 0)
  }, [activePage])

  function newRequest() {
    state.clearSelection()
    setDraftId((id) => id + 1)
    setActivePage('query')
    setDrawerOpen(false)
    window.scrollTo(0, 0)
    requestAnimationFrame(() => document.getElementById('query-input')?.focus({ preventScroll: true }))
  }

  const navigation = {
    activePage,
    health: state.health,
    requests: state.requests,
    activeRequestId: state.activeResult?.request_id,
    historyEdit: state.historyEdit,
    deleteError: state.historyError?.type === 'chat' ? state.historyError.message : '',
    onDeleteHistory: state.removeChat,
    onNewRequest: newRequest,
    onNavigate(page) {
      setActivePage(page)
      setDrawerOpen(false)
    },
    onSelectHistory(id) {
      setActivePage('query')
      setDrawerOpen(false)
      state.selectHistoryItem(id)
      window.scrollTo(0, 0)
    },
  }

  return (
    <div className={`app-shell ${sidebarOpen ? '' : 'sidebar-collapsed'}`}>
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <aside className="desktop-sidebar" aria-label="Workspace sidebar" inert={!sidebarOpen}>
        <Navbar {...navigation} onClose={() => {
          setSidebarOpen(false)
          requestAnimationFrame(() => document.getElementById('open-sidebar')?.focus())
        }} />
      </aside>
      <MobileNavigation {...navigation} open={drawerOpen} onClose={() => setDrawerOpen(false)} />
      <div className="main-shell">
        <header className="topbar">
          <div className="topbar-title">
            <button id="open-sidebar" type="button" className="icon-button desktop-sidebar-open" aria-label="Expand sidebar" onClick={() => {
              setSidebarOpen(true)
              requestAnimationFrame(() => document.getElementById('close-sidebar')?.focus())
            }}><PanelLeftOpen size={19} aria-hidden="true" /></button>
            <button type="button" className="icon-button mobile-menu" aria-label="Open navigation" aria-haspopup="dialog"
              aria-expanded={drawerOpen} onClick={() => setDrawerOpen(true)}><Menu size={20} aria-hidden="true" /></button>
            <span>{PAGE_LABELS[activePage]}</span>
          </div>
          {state.health?.provider?.mode === 'offline_mock' && <span className="mode-note" title="Model and verifier responses are scripted">Offline simulation</span>}
        </header>
        <main id="main-content" tabIndex={-1} className={activePage === 'query' ? 'query-main' : 'data-main'}>
          {activePage === 'query' && <QueryPage key={draftId} activeResult={state.activeResult}
            pendingQuery={state.pendingQuery} isLoading={state.isQueryLoading} queryError={state.queryError}
            historyEdit={state.historyEdit} historyError={state.historyError} onRemoveAttachment={state.removeAttachment}
            onSubmitQuery={state.executeQuery} />}
          <Suspense fallback={<p role="status" className="empty-state">Loading workspace…</p>}>
            {activePage === 'analytics' && <AnalyticsPage analytics={state.analytics} error={state.analyticsError}
              isLoading={state.isAnalyticsLoading} onRefresh={state.refreshAnalytics} />}
            {activePage === 'benchmark' && <BenchmarkPage benchmark={state.benchmark} isLoading={state.isBenchLoading}
              isFetching={state.isBenchFetching} fetchError={state.benchFetchError} benchError={state.benchError}
              apiKeyConfigured={Boolean(state.health?.provider?.api_key_configured)}
              offlineSimulation={state.health?.provider?.mode === 'offline_mock'} onRefresh={state.refreshBenchmark}
              onRunBenchmark={state.triggerBenchmark} />}
          </Suspense>
        </main>
      </div>
    </div>
  )
}
