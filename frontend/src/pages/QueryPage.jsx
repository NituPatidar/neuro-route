import { useLayoutEffect, useRef, useState } from 'react'
import { Activity, ArrowRight, ArrowUp, Paperclip, X } from 'lucide-react'
import ExecutionTracePanel from '../components/ExecutionTracePanel'

const SAMPLES = [
  ['Ask a factual question', 'What is the capital of Japan?'],
  ['Calculate compound interest', 'Calculate compound interest on 100000 at 12% annually, compounded monthly for 6 months. Show the formula.'],
  ['Compare two architectures', 'Design a university document architecture and compare privacy, latency, and cost.'],
]

export default function QueryPage({ activeResult, pendingQuery, isLoading, queryError, onSubmitQuery,
  historyEdit, historyError, onRemoveAttachment }) {
  const [query, setQuery] = useState('')
  const [files, setFiles] = useState([])
  const [forceBaseline, setForceBaseline] = useState(false)
  const [validationError, setValidationError] = useState('')
  const textareaRef = useRef(null)
  const fileRef = useRef(null)
  const answerRef = useRef(null)
  const hasConversation = Boolean(activeResult || pendingQuery)

  useLayoutEffect(() => {
    if (CSS.supports('field-sizing', 'content')) return
    const input = textareaRef.current
    function fit() {
      input.style.height = 'auto'
      input.style.height = `${input.scrollHeight}px`
    }
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [query])

  async function handleSubmit(event) {
    event.preventDefault()
    if (isLoading) return
    const prompt = query.trim()
    if (!prompt || prompt.length > 10000) {
      setValidationError(prompt ? 'Queries can contain up to 10,000 characters.' : 'Enter a query to continue.')
      textareaRef.current?.focus()
      return
    }
    setValidationError('')
    requestAnimationFrame(() => answerRef.current?.scrollIntoView({ block: 'start' }))
    const result = await onSubmitQuery({ query: prompt, files, forceBaseline })
    if (result?.status === 'completed') {
      setQuery('')
      clearFiles()
    }
  }

  function clearFiles() {
    setFiles([])
    if (fileRef.current) fileRef.current.value = ''
  }

  return (
    <div className={`query-workspace ${hasConversation ? 'has-conversation' : 'welcome-workspace'}`}>
      {hasConversation ? (
        <div className="conversation" ref={answerRef} aria-busy={Boolean(pendingQuery)}>
          {pendingQuery ? <>
            <div className="submitted-query"><span className="field-label">You</span><p>{pendingQuery}</p></div>
            <p className="query-progress" role="status"><span className="spinner" aria-hidden="true" />Running request…</p>
          </> : <ExecutionTracePanel key={activeResult?.request_id} result={activeResult} historyEdit={historyEdit}
            attachmentError={historyError?.type === 'attachment' && historyError.requestId === activeResult?.request_id ? historyError.message : ''}
            onRemoveAttachment={onRemoveAttachment} />}
        </div>
      ) : <header className="query-welcome">
        <span className="welcome-mark"><Activity size={25} strokeWidth={1.6} aria-hidden="true" /></span>
        <h1>What would you like to explore?</h1>
        <p>Ask a question, work through a calculation, or bring a document. NeuroRoute shows the steps behind the answer.</p>
      </header>}
      <div className="composer-area">
        {queryError && !activeResult?.final_error && <p className="notice error" role="alert">{queryError}</p>}
        <form className="composer" aria-label="Query composer" onSubmit={handleSubmit} noValidate>
          <label htmlFor="query-input" className="sr-only">User query</label>
          <textarea id="query-input" rows={1} ref={textareaRef}
            placeholder={hasConversation ? 'Ask another question…' : 'Ask NeuroRoute anything…'} value={query}
            readOnly={isLoading} required aria-invalid={Boolean(validationError)}
            aria-describedby={validationError ? 'query-shortcut query-error' : 'query-shortcut'}
            onChange={(event) => { setQuery(event.target.value); setValidationError('') }}
            onKeyDown={(event) => {
              if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && !event.nativeEvent.isComposing) handleSubmit(event)
            }} />
          {validationError && <p id="query-error" className="composer-error" role="alert">{validationError}</p>}
          {files.length > 0 && <div className="attachments">
            <ul className="attachment-list" aria-label="Draft attachments">{files.map((file, index) => <li className="attachment-chip" key={index}>
              <span>{file.name}</span>
              <button type="button" className="icon-button" aria-label={`Remove attachment: ${file.name}`} disabled={isLoading}
                onClick={() => setFiles((items) => items.filter((_, position) => position !== index))}>
                <X size={15} aria-hidden="true" />
              </button>
            </li>)}</ul>
            {files.length > 1 && <button type="button" className="button subtle small" aria-label="Clear attachments" disabled={isLoading}
              onClick={clearFiles}>Clear all</button>}
          </div>}
          <div className="composer-bar">
            <div className="composer-tools">
              <input id="doc-upload" className="sr-only" ref={fileRef} type="file" tabIndex={-1} multiple accept=".txt,.md,.csv,.json,.pdf"
                disabled={isLoading} aria-label="Attach documents" onChange={(event) => {
                  const selected = Array.from(event.target.files || [])
                  setFiles((items) => [...items, ...selected])
                  event.target.value = ''
                }} />
              <button className="button subtle small" type="button" title=".txt, .md, .csv, .json, .pdf · up to 5 MB" aria-describedby="attachment-help"
                onClick={() => fileRef.current?.click()} disabled={isLoading}><Paperclip size={16} aria-hidden="true" /> <span>Attach</span></button>
              <span id="attachment-help" className="sr-only">Accepts TXT, Markdown, CSV, JSON, and PDF files up to 5 MB.</span>
              <label className="sr-only" htmlFor="execution-mode">Execution mode</label>
              <select id="execution-mode" className="mode-select" value={forceBaseline ? 'fixed' : 'adaptive'} disabled={isLoading}
                onChange={(event) => setForceBaseline(event.target.value === 'fixed')} title="Fixed baseline bypasses adaptive routing">
                <option value="adaptive">Adaptive</option><option value="fixed">Fixed baseline</option>
              </select>
            </div>
            <button className="button primary send-button" type="submit" aria-label="Send request" disabled={isLoading}>
              {isLoading ? <span className="spinner" aria-hidden="true" /> : <ArrowUp size={19} aria-hidden="true" />}
            </button>
          </div>
        </form>
        <p id="query-shortcut" className="composer-hint">Ctrl or ⌘ + Enter to send</p>
      </div>
      {!hasConversation && <div className="sample-prompts" aria-label="Sample queries">
        {SAMPLES.map(([label, prompt]) => <button key={label} type="button" onClick={() => {
          setQuery(prompt)
          setValidationError('')
          textareaRef.current?.focus()
        }}>{label}<ArrowRight size={14} aria-hidden="true" /></button>)}
      </div>}
    </div>
  )
}
