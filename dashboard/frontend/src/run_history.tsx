import { useEffect, useRef, useState } from 'preact/hooks'
import { api, type Run, type RunHistoryCursor, type RunHistoryFilter } from './api'
import { useI18n } from './i18n'

export const EMPTY_HISTORY_FILTER: RunHistoryFilter = { query: '', status: 'all', template: 'all' }

export function mergeRuns(...groups: Run[][]): Run[] {
  const records = new Map<string, Run>()
  for (const group of groups) {
    for (const run of group) if (!records.has(run.id)) records.set(run.id, run)
  }
  return [...records.values()]
}

type Page = { runs: Run[]; next: RunHistoryCursor | null }
type HistoryState = { key: string; page?: Page; loading: boolean; failed: boolean }

export function useRunHistory(projectId: string | undefined, filter: RunHistoryFilter, view: string) {
  const enabled = Boolean(projectId && (view === 'archive' || view === 'compare'))
  const { query, status, template } = filter
  const key = JSON.stringify([projectId, view, query, status, template])
  const request = useRef<AbortController>()
  const activeKey = useRef(key)
  activeKey.current = key
  const [state, setState] = useState<HistoryState>()
  const current = state?.key === key ? state : undefined

  const load = async (previous?: Page) => {
    if (!enabled || !projectId) return
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    const isCurrent = () => !controller.signal.aborted && activeKey.current === key
    setState({ key, page: previous, loading: true, failed: false })
    try {
      const page = await api.runHistory(projectId, filter, previous?.next ?? undefined, controller.signal)
      if (isCurrent()) setState({
        key, page: { ...page, runs: mergeRuns(previous?.runs ?? [], page.runs) }, loading: false, failed: false,
      })
    } catch {
      if (isCurrent()) setState({ key, page: previous, loading: false, failed: true })
    }
  }

  useEffect(() => {
    if (!enabled) return
    const timer = window.setTimeout(() => void load(), query.trim() ? 250 : 0)
    return () => {
      window.clearTimeout(timer)
      request.current?.abort()
    }
  }, [key, enabled])

  return {
    runs: current?.page?.runs ?? [],
    loading: enabled && (!current || current.loading),
    failed: current?.failed ?? false,
    hasMore: Boolean(current?.page?.next),
    loadMore: () => { if (!current?.loading && (current?.page?.next || current?.failed)) void load(current.page) },
  }
}

export function RunHistoryControls({ history }: { history: ReturnType<typeof useRunHistory> }) {
  const { l } = useI18n()
  return <div role="status">
    {history.loading ? l('Loading history…', '正在加载历史…') : history.failed ? l('Unable to load run history.', '无法加载运行历史。') : null}
    {!history.loading && (history.failed || history.hasMore) && <button type="button" className="button subtle" onClick={history.loadMore}>
      {history.failed ? l('Retry history', '重试加载历史') : l('Load older runs', '加载更早的运行')}
    </button>}
  </div>
}
