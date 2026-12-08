import { Activity, ChevronDown, X } from 'lucide-react'
import AnswerMarkdown from './AnswerMarkdown'
import { formatCost, formatMs, formatPercent } from '../display'

const pathway = (steps) => steps?.length ? steps.join(' → ') : 'None'
const readable = (text) => text?.replaceAll('_', ' ') ?? 'Unavailable'

function StepDiagnostics({ step }) {
  const meta = step.metadata || {}
  const availability = meta.model_availability
  const error = meta.provider_error_details
  return (
    <div className="step-diagnostics">
      {step.error_message && <p className="negative">{step.error_message}</p>}
      {step.error_code && <p>Code: <code>{step.error_code}</code></p>}
      {meta.provider_dispatched === false && <p>Provider call skipped</p>}
      {meta.provider_endpoint && <p>Endpoint: {readable(meta.provider_endpoint)}</p>}
      {error && <p>{[
        [error.exception_type, ...(error.cause_types || [])].filter(Boolean).join(' → '),
        error.http_status && `HTTP ${error.http_status}`,
        error.api_status,
        error.elapsed_ms != null && formatMs(error.elapsed_ms),
      ].filter(Boolean).join(' · ')}</p>}
      {availability && <p>Breaker · {availability.decision || 'Decision unavailable'} · {availability.before?.state || 'Unknown'} → {availability.after?.state || 'Unknown'}
        {availability.after?.consecutive_failures != null && ` · ${availability.after.consecutive_failures} consecutive failures`}
        {availability.after?.cooldown_remaining_seconds > 0 && ` · ${availability.after.cooldown_remaining_seconds}s cooldown`}</p>}
      {meta.retry_backoff_seconds > 0 && <p>Retry backoff: {meta.retry_backoff_seconds}s</p>}
      {meta.retry_refused_reason && <p>{meta.retry_refused_reason}</p>}
      {step.component_name === 'calculator' && meta.numeric_result != null && <p>Calculated result: <strong>{meta.numeric_result}</strong>{meta.formula && <> · <code>{meta.formula}</code></>}</p>}
      {step.component_name === 'rag_pipeline' && meta.total_chunks != null && <p>{meta.total_chunks} indexed chunks
        {meta.retriever_backend && ` · ${meta.retriever_backend}`}
        {meta.top_score != null && ` · top match ${Number(meta.top_score).toFixed(3)}`}</p>}
    </div>
  )
}

export default function ExecutionTracePanel({ result, historyEdit, attachmentError, onRemoveAttachment }) {
  if (!result) return null
  const steps = result.executions || []
  const selection = result.candidate_selection
  const verification = result.verification || 'unverified'
  const failed = result.status === 'failed'
  const evidence = result.assessment?.evidence
  const planned = result.planned_route || result.routing?.pipeline || result.attempt_trace?.[0]?.planned_steps
  return (
    <>
      {result.query && <div className="submitted-query"><span className="field-label">You</span><p>{result.query}</p>
        {result.attachments?.length > 0 && <ul className="attachment-list saved-attachments" aria-label="Saved attachments">
          {result.attachments.map((filename, index) => <li className="attachment-chip" key={index}>
            <span>{filename}</span>
            <button type="button" className="icon-button" aria-label={`Remove saved attachment: ${filename}`} disabled={Boolean(historyEdit)}
              onClick={() => {
                if (window.confirm('Remove this attachment from the saved chat? The existing answer and execution details will remain.')) {
                  onRemoveAttachment(result.request_id, index, result.attachments)
                }
              }}><X size={15} aria-hidden="true" /></button>
          </li>)}
        </ul>}
        {attachmentError && <p className="negative" role="alert">{attachmentError}</p>}
      </div>}
      <section className="answer-section" aria-labelledby="answer-heading">
        <h1 id="answer-heading" className="answer-heading"><span className="answer-mark"><Activity size={17} aria-hidden="true" /></span>
          {failed ? 'Request could not be completed' : 'NeuroRoute'}
        </h1>
        <div className="execution-summary" role="group" aria-label="Execution summary">
          <span className="execution-summary-facts">
            <span className={failed ? 'negative' : ''}>{result.status || 'Unknown status'}</span>
            <span>{formatMs(result.latency_ms)}</span>
            <span className={verification === 'passed' ? 'positive' : 'warning-text'}>Verification: {verification}</span>
          </span>
          <span className="execution-path">{pathway(result.route)}</span>
        </div>
        {failed && result.final_error?.message ? <p className="failure-explanation" role="alert">{result.final_error.message}</p>
          : <AnswerMarkdown answer={result.answer || result.error || 'No response generated.'} />}
        {result.fulfillment?.calculation_working === 'missing' && <p className="notice warning">Requested calculation working is unavailable.</p>}
        {result.uncertainty?.reason_codes?.length > 0 && <p className="answer-note">Uncertainty: {result.uncertainty.reason_codes.map(readable).join(', ')}.</p>}
      </section>

      <details className="execution-details">
        <summary>
          <strong id="execution-trace-heading">Execution details</strong>
          <ChevronDown size={18} className="details-chevron" aria-hidden="true" />
        </summary>
        <div className="execution-content">
          <dl className="trace-facts">
            <div><dt>Classification</dt><dd className="capitalize">{readable(result.query_type)}</dd></div>
            <div><dt>Complexity</dt><dd>{result.complexity_score == null ? 'Unavailable' : Number(result.complexity_score).toFixed(2)}</dd></div>
            <div><dt>Heuristic confidence</dt><dd>{formatPercent(result.confidence)}</dd></div>
            <div><dt>Estimated cost</dt><dd>{formatCost(result.estimated_cost)}{result.cost_complete === false && result.estimated_cost != null && ' known subtotal'}</dd></div>
            <div><dt>Unknown-cost calls</dt><dd>{result.unknown_cost_calls ?? 'Unavailable'}</dd></div>
            <div><dt>Escalations / retries</dt><dd>{result.escalation_count ?? 0} / {result.retry_count ?? 0}</dd></div>
          </dl>
          <div className="trace-notes">
            {result.availability_policy && <p><strong>Execution policy</strong> {result.availability_policy === 'fixed_route' ? 'Fixed route' : 'Adaptive'}</p>}
            <p><strong>Planned pathway</strong> {pathway(planned)}</p>
            {result.routing_explanation && <p><strong>Routing rationale</strong> {result.routing_explanation}</p>}
            {result.confidence_explanation && <p><strong>Confidence signals</strong> {result.confidence_explanation}
              {result.confidence_method && <> <code>{result.confidence_method}</code></>}
            </p>}
            {evidence && <p><strong>Selected evidence</strong> {[
              evidence.calculator && 'Calculator result', evidence.retrieval && 'Retrieved document excerpts',
            ].filter(Boolean).join(' · ') || 'No calculator or retrieval evidence'}</p>}
            {selection?.selected_candidate_id && <p><strong>Selected candidate</strong> {selection.selected_candidate_id} · {selection.selected_model_tier || 'Unknown tier'} · attempt {selection.selected_attempt_number}</p>}
            {result.terminal_decision?.reason && <p><strong>Execution decision</strong> {result.terminal_decision.reason}</p>}
            {result.execution_warnings?.map((warning) => <p key={warning.execution_order} className="warning-text">Component notice · {warning.component} · {warning.code}</p>)}
            {result.error && result.status === 'completed' && <p className="warning-text">{result.error}</p>}
            {result.assessment?.limitations?.length > 0 && <p><strong>Limitations</strong> {result.assessment.limitations.map(readable).join(', ')}</p>}
          </div>
          {steps.length > 0 && <ol className="execution-steps" aria-label="Component execution order">
            {steps.map((step) => <li key={step.execution_order}>
              <span className="step-number">{step.execution_order}</span>
              <div className="step-body">
                <div className="step-heading"><strong>{step.component_name}</strong> <span className={step.status === 'failed' ? 'negative' : 'muted'}>{step.status}</span></div>
                {(step.provider || step.model_name) && <p className="step-model">{[step.provider, step.model_name].filter(Boolean).join(' / ')}</p>}
                <StepDiagnostics step={step} />
              </div>
              <div className="step-metrics">
                <span>{formatMs(step.latency_ms)}</span>
                <span>{step.input_tokens ?? '—'} in / {step.output_tokens ?? '—'} out</span>
                <span>{step.cost_status === 'not_applicable' ? 'Cost N/A' : formatCost(step.estimated_cost)}</span>
              </div>
            </li>)}
          </ol>}
          {result.attempt_trace?.length > 0 && <details className="trace-subsection">
            <summary>Attempts and evidence reuse</summary><ul>{result.attempt_trace.map((attempt) => <li key={attempt.attempt_id}>
              Attempt {attempt.attempt_number} · {readable(attempt.kind)} · {pathway(attempt.planned_steps)}
              {!!Object.keys(attempt.reused_evidence || {}).length && ` · Reused ${Object.keys(attempt.reused_evidence).join(', ')}`}
            </li>)}</ul>
          </details>}
          {result.escalation_history?.length > 0 && <details className="trace-subsection">
            <summary>Escalation history</summary><ul>{result.escalation_history.map((item, index) => <li key={index}>Attempt {item.attempt}: {item.reason}</li>)}</ul>
          </details>}
          {selection?.candidates?.length > 0 && <details className="trace-subsection">
            <summary>Candidate selection</summary><ul>{selection.candidates.map((candidate) => <li key={candidate.candidate_id}>
              {candidate.candidate_id} · {candidate.model_tier || 'Unknown tier'} · {candidate.verification_status || 'Unverified'}
              {candidate.candidate_id === selection.selected_candidate_id && ' · Selected'}
            </li>)}</ul>
          </details>}
          {result.request_id && <p className="trace-id">Request ID <code>{result.request_id}</code></p>}
        </div>
      </details>
    </>
  )
}
