import { useEffect, useRef, useState } from 'react'
import { Activity, BarChart3, FlaskConical, MessageSquare, PanelLeftClose, Plus, Trash2, X } from 'lucide-react'

const ITEMS = [
  { id: 'query', label: 'Query & Trace', icon: MessageSquare },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'benchmark', label: 'Benchmark', icon: FlaskConical },
]

export const PAGE_LABELS = Object.fromEntries(ITEMS.map(({ id, label }) => [id, label]))

export default function Navbar({ activePage, onNavigate, health, requests, activeRequestId, onSelectHistory, onNewRequest,
  onClose, mobile, historyEdit, deleteError, onDeleteHistory }) {
  const [historyTooltip, setHistoryTooltip] = useState(null)
  const healthy = health?.status === 'ok'
  const provider = health?.provider

  function showHistoryTooltip(event, query) {
    const button = event.currentTarget
    const title = button.querySelector('.history-query')
    if (title.scrollHeight <= title.clientHeight) return
    const { left, width, bottom, top } = button.getBoundingClientRect()
    const vertical = bottom + 124 > window.innerHeight
      ? { bottom: window.innerHeight - top + 4 }
      : { top: bottom + 4 }
    setHistoryTooltip({ query, style: { left, width, ...vertical } })
  }

  async function confirmDelete(event, id) {
    const nextFocus = event.currentTarget.closest('.sidebar-content').querySelector('.new-request')
    if (!window.confirm('Delete this chat and its saved execution history?')) return
    setHistoryTooltip(null)
    if (await onDeleteHistory(id)) nextFocus.focus()
  }

  return (
    <div className="sidebar-content">
      <div className="sidebar-brand">
        <span className="wordmark"><span className="brand-mark"><Activity size={18} aria-hidden="true" /></span>NeuroRoute</span>
        <button id={mobile ? undefined : 'close-sidebar'} type="button" className="icon-button" onClick={onClose}
          aria-label={mobile ? 'Close navigation' : 'Collapse sidebar'}>
          {mobile ? <X size={18} aria-hidden="true" /> : <PanelLeftClose size={18} aria-hidden="true" />}
        </button>
      </div>
      <button type="button" className="button new-request" onClick={onNewRequest}><Plus size={17} aria-hidden="true" />New request</button>
      <nav className="sidebar-nav" aria-label="Primary">
        {ITEMS.map(({ id, label, icon: Icon }) => <button key={id} type="button" className="nav-item"
          aria-current={activePage === id ? 'page' : undefined} onClick={() => onNavigate(id)}>
          <Icon size={17} aria-hidden="true" />{label}
        </button>)}
      </nav>
      <section className="sidebar-history" aria-label="Recent requests">
        <h2>Recent requests</h2>
        {deleteError && <p className="history-error" role="alert">{deleteError}</p>}
        {requests.length > 0 ? <ul onScroll={() => setHistoryTooltip(null)}>{requests.map((item) => <li key={item.id}
          className="history-row" data-current={activeRequestId === item.id && activePage === 'query' ? 'true' : undefined}>
          <button type="button" className="history-item" title={item.query}
            aria-current={activeRequestId === item.id && activePage === 'query' ? 'true' : undefined}
            onFocus={(event) => showHistoryTooltip(event, item.query)}
            onBlur={() => setHistoryTooltip(null)}
            onKeyDown={(event) => {
              if (event.key === 'Escape' && historyTooltip) {
                event.preventDefault()
                setHistoryTooltip(null)
              }
            }}
            onClick={() => { setHistoryTooltip(null); onSelectHistory(item.id) }}>
            <span className="history-query">{item.query}</span>
            <span className="history-meta">{item.query_type?.replaceAll('_', ' ').toLowerCase() || 'Unclassified'} · {item.status}</span>
          </button>
          <button type="button" className="icon-button history-delete" title="Delete chat" aria-label={`Delete chat: ${item.query}`}
            disabled={Boolean(historyEdit)} onClick={(event) => confirmDelete(event, item.id)}>
            {historyEdit?.type === 'chat' && historyEdit.requestId === item.id
              ? <span className="spinner" aria-hidden="true" /> : <Trash2 size={15} aria-hidden="true" />}
          </button>
        </li>)}</ul> : <p className="muted">Your requests will appear here.</p>}
        {historyTooltip && <span className="history-tooltip" aria-hidden="true" style={historyTooltip.style}>{historyTooltip.query}</span>}
      </section>
      <div className="sidebar-status">
        <p><span className={`status-dot ${healthy ? 'positive' : health ? 'negative' : 'neutral'}`} aria-hidden="true" />
          {healthy ? 'Backend connected' : health ? 'Backend unavailable' : 'Connecting to backend'}
        </p>
        <p>{provider?.mode === 'offline_mock' ? 'Scripted provider' : provider?.api_key_configured ? 'Gemini configured' : provider ? 'Tool-only mode' : 'Provider status unavailable'}</p>
      </div>
    </div>
  )
}

export function MobileNavigation({ open, onClose, ...props }) {
  const dialogRef = useRef(null)
  useEffect(() => {
    const dialog = dialogRef.current
    if (open && !dialog.open) dialog.showModal()
    if (!open && dialog.open) dialog.close()
  }, [open])
  useEffect(() => {
    const desktop = window.matchMedia('(min-width: 900px)')
    function closeOnDesktop(event) {
      if (event.matches && dialogRef.current.open) onClose()
    }
    desktop.addEventListener('change', closeOnDesktop)
    return () => desktop.removeEventListener('change', closeOnDesktop)
  }, [onClose])
  return <dialog ref={dialogRef} className="mobile-drawer" aria-label="Workspace navigation"
    onCancel={(event) => { event.preventDefault(); onClose() }}
    onClick={(event) => { if (event.target === event.currentTarget) onClose() }}>
    <Navbar {...props} onClose={onClose} mobile />
  </dialog>
}
