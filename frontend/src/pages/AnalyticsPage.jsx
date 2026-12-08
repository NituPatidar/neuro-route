import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { RefreshCw } from 'lucide-react'
import { CHART, formatCost, formatMs, formatPercent } from '../display'

function CountChart({ data, name, value, label }) {
  return <div className="chart-frame" style={{ height: Math.max(176, data.length * 32 + 32) }}>
    <ResponsiveContainer width="100%" height="100%" minWidth={0}>
      <BarChart data={data} layout="vertical" margin={{ top: 5, right: 12, bottom: 0, left: 0 }}>
        <CartesianGrid horizontal={false} stroke={CHART.grid} />
        <XAxis type="number" allowDecimals={false} tick={{ fill: CHART.text, fontSize: 12 }} axisLine={false} tickLine={false} />
        <YAxis type="category" dataKey={name} width={116} interval={0} tick={{ fill: CHART.text, fontSize: 12 }} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={CHART.tooltip} cursor={{ fill: CHART.highlight }} labelFormatter={(name, rows) => rows?.[0]?.payload.model_label ? name + ' · ' + rows[0].payload.model_label : name} />
        <Bar dataKey={value} name={label} fill={CHART.primary} radius={[0, 4, 4, 0]} maxBarSize={15} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  </div>
}

export default function AnalyticsPage({ analytics, isLoading, error, onRefresh }) {
  const usage = (analytics?.model_usage || []).map((row) => ({ ...row, label: row.component_name.replaceAll('_', ' ') }))
  const types = (analytics?.query_type_distribution || []).map((row) => ({ ...row, label: row.query_type.replaceAll('_', ' ').toLowerCase() }))
  const { baseline, adaptive } = analytics?.latest_benchmark?.summary || {}
  const metrics = analytics ? [
    ['Total requests', analytics.request_count, formatPercent(analytics.success_rate) + ' successful'],
    ['Average latency', formatMs(analytics.average_latency_ms), `Median ${formatMs(analytics.median_latency_ms)} · P95 ${formatMs(analytics.p95_latency_ms)}`],
    ['Average estimated cost', formatCost(analytics.known_average_cost), 'Known subtotal: ' + formatCost(analytics.known_cost_subtotal) + (analytics.incomplete_cost_requests > 0 ? ` · ${analytics.incomplete_cost_requests} incomplete` : '')],
    ['Escalation frequency', formatPercent(analytics.escalation_frequency), 'Verification failures: ' + formatPercent(analytics.verification_failure_rate)],
  ] : []

  return (
    <div className="data-page">
      <header className="page-heading">
        <div><h1>Analytics</h1><p>Request outcomes and component usage from this workspace.</p></div>
        <button type="button" className="button" onClick={onRefresh} disabled={isLoading}>
          <RefreshCw size={15} aria-hidden="true" />{isLoading ? 'Refreshing…' : 'Refresh metrics'}
        </button>
      </header>
      {error && <p className="notice error" role="alert">{error}</p>}
      {!analytics && isLoading && <p className="empty-state" role="status">Loading analytics…</p>}
      {analytics && <>
        <dl className="metric-strip">{metrics.map(([label, value, detail]) => <div key={label}>
          <dt>{label}</dt><dd>{value}</dd><p>{detail}</p>
        </div>)}</dl>
        <div className="chart-grid">
          <section className="data-section"><h2>Component &amp; model usage</h2>
            {usage.length ? <CountChart data={usage} name="label" value="call_count" label="Calls" /> : <p className="muted">No component executions recorded yet.</p>}
          </section>
          <section className="data-section"><h2>Query category distribution</h2>
            {types.length ? <CountChart data={types} name="label" value="count" label="Requests" /> : <p className="muted">Run a query to see its category here.</p>}
            {types.length > 0 && <ul className="chart-values">{types.map((row) => <li key={row.query_type}><span>{row.label}</span><strong>{row.count}</strong></li>)}</ul>}
          </section>
        </div>
        {usage.length > 0 && <section className="data-section">
          <h2 id="usage-table-heading">Per-component resource breakdown</h2>
          <div tabIndex={0} role="region" aria-labelledby="usage-table-heading" className="table-wrapper">
            <table className="data-table usage-table">
              <thead><tr>{['Component', 'Model', 'Calls', 'Avg latency', 'Tokens (in / out)', 'Estimated cost'].map((label) => <th key={label} scope="col">{label}</th>)}</tr></thead>
              <tbody>{usage.map((row, index) => <tr key={`${row.component_name}-${row.model_label}-${index}`}>
                <th scope="row"><code>{row.component_name}</code></th><td>{row.model_label}</td><td>{row.call_count}</td><td>{formatMs(row.avg_latency_ms)}</td>
                <td>{row.total_input_tokens} / {row.total_output_tokens}</td><td>{formatCost(row.total_cost)}{row.unknown_cost_count > 0 && ` · ${row.unknown_cost_count} unknown`}</td>
              </tr>)}</tbody>
            </table>
          </div>
        </section>}
        <section className="data-section">
          <h2>Latest fixed vs adaptive comparison</h2>
          {baseline && adaptive ? <dl className="metric-strip comparison-strip">
            {[
              ['Criteria score', formatPercent(baseline.accuracy, 'Unscored'), formatPercent(adaptive.accuracy, 'Unscored')],
              ['Average latency', formatMs(baseline.avg_latency_ms), formatMs(adaptive.avg_latency_ms)],
              ['Average cost', formatCost(baseline.avg_cost), formatCost(adaptive.avg_cost)],
            ].map(([label, fixed, adapted]) => <div key={label}><dt>{label}</dt><dd>{fixed} / {adapted}</dd></div>)}
          </dl> : <p className="muted">Run an evaluation from Benchmark to compare the two pathways.</p>}
        </section>
      </>}
    </div>
  )
}
