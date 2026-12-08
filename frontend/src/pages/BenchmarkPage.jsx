import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { FlaskConical, Play, RefreshCw } from 'lucide-react'
import { CHART, formatCost, formatMs, formatPercent } from '../display'

function ComparisonChart({ title, data, unit, domain }) {
  return <section className="data-section">
    <h2>{title}</h2>
    <div className="chart-frame benchmark-chart">
      <ResponsiveContainer width="100%" height="100%" minWidth={0}>
        <BarChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: 0 }}>
          <CartesianGrid vertical={false} stroke={CHART.grid} />
          <XAxis dataKey="label" axisLine={false} tickLine={false} tick={{ fill: CHART.text, fontSize: 12 }} />
          <YAxis width={46} domain={domain} axisLine={false} tickLine={false} tick={{ fill: CHART.text, fontSize: 12 }} />
          <Tooltip contentStyle={CHART.tooltip} cursor={{ fill: CHART.highlight }} formatter={(value) => `${Number(value.toFixed(3))}${unit}`} />
          <Legend wrapperStyle={{ fontSize: 12, paddingTop: 7 }} iconType="square"
            formatter={(value) => <span className="muted">{value}</span>} />
          <Bar dataKey="Fixed" fill={CHART.comparison} maxBarSize={40} radius={[4, 4, 0, 0]} isAnimationActive={false} />
          <Bar dataKey="Adaptive" fill={CHART.primary} maxBarSize={40} radius={[4, 4, 0, 0]} isAnimationActive={false} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  </section>
}

export default function BenchmarkPage({ benchmark, isLoading, isFetching, fetchError, benchError, apiKeyConfigured, offlineSimulation, onRefresh, onRunBenchmark }) {
  const [limit, setLimit] = useState('10')
  const [token, setToken] = useState('')
  const [allowWithoutLlm, setAllowWithoutLlm] = useState(false)
  const { baseline, adaptive } = benchmark?.summary || {}
  const rows = benchmark?.results || []
  const comparison = Boolean(baseline && adaptive)
  const mode = offlineSimulation ? 'Offline simulation' : apiKeyConfigured ? 'Provider-backed workspace · live evaluation disabled' : 'Tool-only workspace'
  const chartRow = (label, key, multiplier = 1) => ({
    label, Fixed: baseline[key] == null ? null : baseline[key] * multiplier, Adaptive: adaptive[key] == null ? null : adaptive[key] * multiplier,
  })

  function handleRun(event) {
    event.preventDefault()
    if (!isLoading) onRunBenchmark({ limit: Number(limit), token, allowWithoutLlm })
  }

  return (
    <div className="data-page">
      <header className="page-heading"><div><h1>Benchmark</h1><p>Compare fixed and adaptive execution on the same fixture queries.</p></div></header>
      <section className="benchmark-setup" aria-label="Benchmark configuration">
        <p className="field-label">Execution mode</p><p className="benchmark-mode">{mode}</p>
        <form onSubmit={handleRun}>
          <div className="benchmark-fields">
            <label htmlFor="bench-limit">Query subset <span>(1–30)</span>
              <input id="bench-limit" type="number" inputMode="numeric" min="1" max="30" required value={limit} disabled={isLoading} onChange={(event) => setLimit(event.target.value)} />
            </label>
            <label htmlFor="bench-token">Benchmark token <span>(if required)</span>
              <input id="bench-token" type="password" autoComplete="off" placeholder="Enter token" value={token} disabled={isLoading} onChange={(event) => setToken(event.target.value)} />
            </label>
            <button type="submit" className="button primary" disabled={isLoading}>
              {isLoading ? <span className="spinner" aria-hidden="true" /> : <Play size={15} aria-hidden="true" />} Run benchmark
            </button>
          </div>
          {!apiKeyConfigured && !offlineSimulation && <label className="checkbox-label"><input type="checkbox" checked={allowWithoutLlm}
            onChange={(event) => setAllowWithoutLlm(event.target.checked)} /> Allow a tool-only or failure-check run without a Gemini API key</label>}
        </form>
        <p className="muted benchmark-limitations">Criteria scores use fixture rubrics, including heuristic overlap. Offline latency measures local execution. Costs depend on reported usage.</p>
      </section>
      {isLoading && <p role="status" className="notice"><span className="spinner" aria-hidden="true" /> Running the selected queries through both pathways…</p>}
      {benchError && <p className="notice error" role="alert">{benchError}</p>}
      {fetchError && <div className="notice error"><p role="alert">{fetchError}</p><button type="button" className="button small" onClick={onRefresh} disabled={isLoading}><RefreshCw size={14} aria-hidden="true" /> Retry</button></div>}
      {isFetching && <p role="status" className="empty-state">Loading saved benchmark results…</p>}
      {comparison ? <>
        <section className="data-section" aria-label="Benchmark comparison">
          <div className="section-heading"><h2>Run comparison</h2><span className="muted">{rows.length} recorded executions</span></div>
          <div className="table-wrapper" role="region" aria-label="Fixed and adaptive metrics" tabIndex={0}>
            <table className="data-table comparison-table"><thead><tr><th scope="col">Metric</th><th scope="col">Fixed baseline</th><th scope="col">Adaptive</th></tr></thead>
              <tbody>{[
                ['Criteria score', (data) => formatPercent(data.accuracy, 'Unscored')],
                ['Completion rate', (data) => formatPercent(data.completion_rate)],
                ['Average latency', (data) => formatMs(data.avg_latency_ms)],
                ['Median latency', (data) => formatMs(data.median_latency_ms)],
                ['P95 latency', (data) => formatMs(data.p95_latency_ms)],
                ['Average / total estimated cost', (data) => formatCost(data.avg_cost) + ' / ' + formatCost(data.total_cost)],
                ['Escalation rate', (data) => formatPercent(data.escalation_rate)],
                ['Verification failure rate', (data) => formatPercent(data.verification_failure_rate)],
              ].map(([label, value]) => <tr key={label}><th scope="row">{label}</th><td>{value(baseline)}</td><td>{value(adaptive)}</td></tr>)}</tbody>
            </table>
          </div>
        </section>
        <div className="chart-grid">
          <ComparisonChart title="Criteria and completion (%)" unit="%" domain={[0, 100]}
            data={[chartRow('Criteria score', 'accuracy', 100), chartRow('Completion', 'completion_rate', 100)]} />
          <ComparisonChart title="Latency (ms)" unit=" ms"
            data={[chartRow('Average', 'avg_latency_ms'), chartRow('Median', 'median_latency_ms'), chartRow('P95', 'p95_latency_ms')]} />
        </div>
        {[baseline, adaptive].some((data) => data.avg_cost != null || data.total_cost != null) &&
          <ComparisonChart title="Estimated cost (USD × 1,000)" unit="" data={[chartRow('Average', 'avg_cost', 1000), chartRow('Total', 'total_cost', 1000)]} />}
        <section className="data-section">
          <h2 id="bench-table-heading">Per-query results</h2>
          <p className="trace-id">Run ID <code>{benchmark.benchmark_id}</code></p>
          <div tabIndex={0} role="region" aria-labelledby="bench-table-heading" className="table-wrapper">
            <table className="data-table benchmark-table">
              <thead><tr>{['Query ID', 'System', 'Category', 'Route', 'Score', 'Evaluation', 'Latency', 'Cost'].map((label) => <th key={label} scope="col">{label}</th>)}</tr></thead>
              <tbody>{rows.map((row) => <tr key={row.id}>
                <th scope="row"><code>{row.query_id}</code></th><td>{row.system_type}</td><td>{row.category}</td>
                <td>{(row.execution_path || []).join(' → ') || 'None'}</td>
                <td>{row.correctness_result == null ? 'Unscored' : Number(row.correctness_result).toFixed(2)}</td>
                <td>{row.evaluation_method}</td><td>{formatMs(row.latency_ms)}</td><td>{formatCost(row.cost)}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </section>
      </> : !isLoading && !isFetching && !fetchError && <section className="benchmark-empty empty-state">
        <FlaskConical size={24} aria-hidden="true" /><h2>No benchmark runs yet</h2>
        <p>Choose a query subset and select Run benchmark to compare fixed and adaptive execution.</p>
      </section>}
    </div>
  )
}
