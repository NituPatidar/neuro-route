import { useCallback, useEffect, useRef, useState } from 'react'
import {
  deleteSavedAttachment,
  deleteSavedRequest,
  fetchAnalytics,
  fetchBenchmarkResults,
  fetchHealth,
  fetchRequests,
  fetchRequestTrace,
  runBenchmark,
  submitQuery,
} from '../services/api'

export function useNeuroRoute() {
  const [health, setHealth] = useState(null)
  const [requests, setRequests] = useState([])
  const [activeResult, setActiveResult] = useState(null)
  const [pendingQuery, setPendingQuery] = useState('')
  const [analytics, setAnalytics] = useState(null)
  const [analyticsError, setAnalyticsError] = useState('')
  const [isAnalyticsLoading, setIsAnalyticsLoading] = useState(true)
  const [benchmark, setBenchmark] = useState(null)
  const [benchFetchError, setBenchFetchError] = useState('')
  const [isBenchFetching, setIsBenchFetching] = useState(true)
  const [isQueryLoading, setIsQueryLoading] = useState(false)
  const [isBenchLoading, setIsBenchLoading] = useState(false)
  const [queryError, setQueryError] = useState('')
  const [benchError, setBenchError] = useState('')
  const [historyEdit, setHistoryEdit] = useState(null)
  const [historyError, setHistoryError] = useState(null)
  const queryPending = useRef(false)
  const selection = useRef(0)
  const selectedHistoryId = useRef(null)
  const historyVersion = useRef(0)
  const analyticsVersion = useRef(0)
  const historyEditPending = useRef(false)
  const benchmarkVersion = useRef(0)

  const refreshHealth = useCallback(async () => {
    try {
      const data = await fetchHealth()
      setHealth(data)
    } catch {
      setHealth({ status: 'offline', database: { connected: false } })
    }
  }, [])

  const refreshHistory = useCallback(async () => {
    const current = ++historyVersion.current
    try {
      const data = await fetchRequests(25)
      if (current === historyVersion.current) setRequests(data.requests || [])
    } catch {
      // Handled silently during initial load
    }
  }, [])

  const refreshAnalytics = useCallback(async () => {
    const current = ++analyticsVersion.current
    setIsAnalyticsLoading(true)
    setAnalyticsError('')
    try {
      const data = await fetchAnalytics()
      if (current === analyticsVersion.current) setAnalytics(data)
    } catch {
      if (current === analyticsVersion.current) setAnalyticsError('Could not load analytics. Try refreshing.')
    } finally {
      if (current === analyticsVersion.current) setIsAnalyticsLoading(false)
    }
  }, [])

  const refreshBenchmark = useCallback(async () => {
    const current = ++benchmarkVersion.current
    setIsBenchFetching(true)
    setBenchFetchError('')
    try {
      const data = await fetchBenchmarkResults()
      if (current === benchmarkVersion.current) setBenchmark(data)
    } catch {
      if (current === benchmarkVersion.current) setBenchFetchError('Could not load saved benchmark results.')
    } finally {
      if (current === benchmarkVersion.current) setIsBenchFetching(false)
    }
  }, [])

  useEffect(() => {
    refreshHealth()
    refreshHistory()
    refreshAnalytics()
    refreshBenchmark()
  }, [refreshHealth, refreshHistory, refreshAnalytics, refreshBenchmark])

  const executeQuery = useCallback(
    async ({ query, files, forceBaseline }) => {
      if (queryPending.current) return null
      queryPending.current = true
      const current = ++selection.current
      selectedHistoryId.current = null
      setIsQueryLoading(true)
      setQueryError('')
      setActiveResult(null)
      setPendingQuery(query)
      try {
        const result = await submitQuery({ query, files, forceBaseline })
        if (current === selection.current) {
          setActiveResult({ ...result, query })
          setPendingQuery('')
        }
        await Promise.all([refreshHistory(), refreshAnalytics()])
        return result
      } catch (err) {
        if (err.data && err.data.request_id) {
          if (current === selection.current) {
            setActiveResult({ ...err.data, query })
            setPendingQuery('')
          }
          await Promise.all([refreshHistory(), refreshAnalytics()])
        }
        if (current === selection.current) setQueryError(err.message || 'Query execution failed.')
        return null
      } finally {
        queryPending.current = false
        setIsQueryLoading(false)
        if (current === selection.current) setPendingQuery('')
      }
    },
    [refreshAnalytics, refreshHistory],
  )

  const selectHistoryItem = useCallback(async (requestId) => {
    const current = ++selection.current
    selectedHistoryId.current = requestId
    setQueryError('')
    setPendingQuery('')
    try {
      const trace = await fetchRequestTrace(requestId)
      if (current !== selection.current) return
      const req = trace.request || {}
      const resp = trace.response || {}
      setActiveResult({
        ...resp,
        request_id: req.id,
        query: req.query,
        attachments: req.attachments,
        status: req.status,
        error: req.error_message,
        answer: resp.final_answer || '',
        query_type: req.query_type,
        complexity_score: req.complexity_score,
        routing_explanation: req.routing_explanation,
        route: resp.route || [],
        confidence: resp.confidence_score ?? 0,
        confidence_method: resp.confidence_method,
        confidence_explanation: resp.confidence_explanation,
        verification: resp.verification_status || 'unverified',
        escalation_count: resp.escalation_count ?? 0,
        retry_count: resp.retry_count ?? 0,
        escalation_history: resp.escalation_history || [],
        latency_ms: resp.total_latency_ms ?? 0,
        estimated_cost: resp.total_cost,
        executions: trace.executions || [],
      })
    } catch (err) {
      if (current === selection.current) setQueryError(err.message || 'Failed to load request trace.')
    }
  }, [])

  function clearSelection() {
    selection.current++
    selectedHistoryId.current = null
    setActiveResult(null)
    setPendingQuery('')
    setQueryError('')
  }

  async function editHistory(type, requestId, operation) {
    if (historyEditPending.current) return false
    historyEditPending.current = true
    setHistoryEdit({ type, requestId })
    setHistoryError(null)
    try {
      await operation()
      return true
    } catch (error) {
      setHistoryError({ type, requestId, message: error.message || 'Could not update the saved request.' })
      return false
    } finally {
      historyEditPending.current = false
      setHistoryEdit(null)
    }
  }

  function removeChat(requestId) {
    return editHistory('chat', requestId, async () => {
      await deleteSavedRequest(requestId)
      historyVersion.current++
      setRequests((items) => items.filter((item) => item.id !== requestId))
      setActiveResult((result) => result?.request_id === requestId ? null : result)
      if (selectedHistoryId.current === requestId) {
        selection.current++
        selectedHistoryId.current = null
        setQueryError('')
      }
      await Promise.all([refreshHistory(), refreshAnalytics()])
    })
  }

  function removeAttachment(requestId, index, attachments) {
    return editHistory('attachment', requestId, async () => {
      async function updateAttachments(saved) {
        setActiveResult((result) => result?.request_id === requestId ? { ...result, attachments: saved } : result)
        if (selectedHistoryId.current === requestId) await selectHistoryItem(requestId)
      }
      try {
        const result = await deleteSavedAttachment(requestId, index, attachments)
        await updateAttachments(result.attachments)
      } catch (error) {
        if (error.status === 409 && Array.isArray(error.data?.attachments)) await updateAttachments(error.data.attachments)
        throw error
      }
    })
  }

  const triggerBenchmark = useCallback(
    async ({ limit, token, allowWithoutLlm }) => {
      ++benchmarkVersion.current
      setIsBenchFetching(false)
      setBenchFetchError('')
      setIsBenchLoading(true)
      setBenchError('')
      try {
        const data = await runBenchmark({ limit, token, allowWithoutLlm })
        setBenchmark(data)
        await refreshAnalytics()
        return data
      } catch (err) {
        setBenchError(err.message || 'Benchmark failed.')
        return null
      } finally {
        setIsBenchLoading(false)
      }
    },
    [refreshAnalytics],
  )

  return {
    health,
    requests,
    activeResult,
    pendingQuery,
    analytics,
    analyticsError,
    isAnalyticsLoading,
    benchmark,
    benchFetchError,
    isBenchFetching,
    isQueryLoading,
    isBenchLoading,
    queryError,
    benchError,
    historyEdit,
    historyError,
    removeChat,
    removeAttachment,
    executeQuery,
    selectHistoryItem,
    clearSelection,
    triggerBenchmark,
    refreshAnalytics,
    refreshBenchmark,
  }
}
