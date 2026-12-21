import { useEffect, useState } from 'preact/hooks'
import { api, subscribe } from './api'
import type { DashboardEvent, MetricSnapshot } from './api'
import { applyMetricEvents } from './run_metrics'

export type RunStreamState = 'loading' | 'live' | 'syncing' | 'error'

export function useRunStream(
  runId: string,
  onState: (event: DashboardEvent) => void,
  refreshRuns: () => void,
  refreshArtifacts: () => void,
  projectId?: string,
) {
  const [snapshot, setSnapshot] = useState<MetricSnapshot | null>(null)
  const [logs, setLogs] = useState<DashboardEvent[]>([])
  const [logRevision, setLogRevision] = useState(0)
  const [state, setState] = useState<RunStreamState>('loading')
  const [retry, setRetry] = useState(0)

  useEffect(() => {
    if (!runId) return
    const controller = new AbortController()
    let timer: number | undefined
    let source: EventSource | undefined
    let metricFrame = 0
    let syncing = true
    const pending: DashboardEvent[] = []
    setState((prior) => prior === 'error' ? 'syncing' : prior)

    const flushMetrics = () => {
      metricFrame = 0
      const batch = pending.splice(0)
      setSnapshot((current) => current && applyMetricEvents(runId, current, batch))
    }
    const metric = (event: DashboardEvent) => {
      if (syncing || controller.signal.aborted) return
      pending.push(event)
      if (!metricFrame) metricFrame = requestAnimationFrame(flushMetrics)
    }
    const mergeLogs = (incoming: DashboardEvent[]) => {
      if (controller.signal.aborted) return
      setLogs((current) => [...new Map([...current, ...incoming].filter((item) => item.run_id === runId).map((item) => [item.id, item])).values()]
        .sort((a, b) => a.id - b.id).slice(-250))
    }
    const resync = () => {
      syncing = true
      source?.close()
      cancelAnimationFrame(metricFrame)
      metricFrame = 0
      pending.length = 0
      setState('syncing')
      refreshArtifacts()
      refreshRuns()
      void load()
    }
    const load = async () => {
      try {
        const next = await api.metrics(runId, { view: 'recent' }, controller.signal, projectId)
        if (controller.signal.aborted) return
        // Events committed during the fetch replay from this exact watermark.
        setSnapshot(next)
        void api.events(runId, controller.signal, projectId).then(({ events }) => mergeLogs(events)).catch(() => undefined)
        let opened = false
        const scope = projectId ? `&project_id=${encodeURIComponent(projectId)}` : ''
        const connection = subscribe(`/api/runs/${encodeURIComponent(runId)}/stream?after=${next.snapshot_event_id}${scope}`, {
          metrics: metric,
          train_epoch_end: metric,
          validation_epoch_end: metric,
          log: (event) => { if (!syncing) mergeLogs([event]) },
          run_state: (event) => { if (!syncing) { metric(event); onState(event) } },
          artifact_ready: () => { if (!syncing) refreshArtifacts() },
          worker_exit: () => { if (!syncing) { refreshRuns(); refreshArtifacts() } },
          worker_error: () => { if (!syncing) refreshRuns() },
          resync_required: resync,
        })
        source = connection
        connection.onopen = () => {
          if (controller.signal.aborted || source !== connection) return
          if (opened) {
            resync()
            return
          }
          opened = true
          syncing = false
          setLogRevision((current) => current + 1)
          setState('live')
          refreshArtifacts()
        }
        connection.onerror = () => {
          if (controller.signal.aborted || source !== connection) return
          syncing = true
          opened = true
          setState('syncing')
          // Native EventSource retries with Last-Event-ID. A fresh snapshot on
          // open covers state that advanced while the browser was offline.
        }
      } catch {
        if (controller.signal.aborted) return
        setState('error')
        timer = window.setTimeout(load, 2500)
      }
    }
    void load()
    return () => {
      controller.abort()
      source?.close()
      window.clearTimeout(timer)
      cancelAnimationFrame(metricFrame)
    }
  }, [runId, onState, refreshRuns, refreshArtifacts, projectId, retry])

  return { snapshot, logs, logRevision, state, retry: () => setRetry((value) => value + 1) }
}
