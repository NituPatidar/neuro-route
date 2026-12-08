/**
 * REST API client for NeuroRoute backend.
 */

async function handleResponse(res) {
  const data = await res.json().catch(() => ({}))
  if (!res.ok) {
    const err = new Error(data.error || `Request failed with status ${res.status}`)
    err.status = res.status
    err.data = data
    throw err
  }
  return data
}

export async function fetchHealth() {
  const res = await fetch('/api/health')
  return handleResponse(res)
}

export async function submitQuery({ query, files = [], forceBaseline = false }) {
  if (files.length > 0) {
    const formData = new FormData()
    formData.append('query', query)
    formData.append('force_baseline', String(forceBaseline))
    for (const file of files) {
      formData.append('files', file)
    }
    const res = await fetch('/api/query', {
      method: 'POST',
      body: formData,
    })
    return handleResponse(res)
  }

  const res = await fetch('/api/query', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, attachments: [], force_baseline: forceBaseline }),
  })
  return handleResponse(res)
}

export async function fetchRequests(limit = 30) {
  const res = await fetch(`/api/requests?limit=${encodeURIComponent(limit)}`)
  return handleResponse(res)
}

export async function fetchRequestTrace(requestId) {
  const res = await fetch(`/api/requests/${encodeURIComponent(requestId)}`)
  return handleResponse(res)
}

export async function deleteSavedRequest(requestId) {
  const res = await fetch(`/api/requests/${encodeURIComponent(requestId)}`, { method: 'DELETE' })
  if (!res.ok) await handleResponse(res)
}

export async function deleteSavedAttachment(requestId, index, attachments) {
  const res = await fetch(`/api/requests/${encodeURIComponent(requestId)}/attachments/${index}`, {
    method: 'DELETE',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ attachments }),
  })
  return handleResponse(res)
}

export async function fetchAnalytics() {
  const res = await fetch('/api/analytics')
  return handleResponse(res)
}

export async function runBenchmark({ limit = 10, token = '', allowWithoutLlm = false }) {
  const headers = { 'Content-Type': 'application/json' }
  if (token.trim()) {
    headers['X-Benchmark-Token'] = token.trim()
  }
  const res = await fetch('/api/benchmark/run', {
    method: 'POST',
    headers,
    body: JSON.stringify({ limit, allow_without_llm: allowWithoutLlm }),
  })
  return handleResponse(res)
}

export async function fetchBenchmarkResults(benchmarkId = '') {
  const qs = benchmarkId ? `?benchmark_id=${encodeURIComponent(benchmarkId)}` : ''
  const res = await fetch(`/api/benchmark/results${qs}`)
  return handleResponse(res)
}
