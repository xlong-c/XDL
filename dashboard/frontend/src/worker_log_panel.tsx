import { memo } from 'preact/compat'
import type { RefObject } from 'preact'
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'preact/hooks'
import { Terminal } from 'lucide-preact'
import type { DashboardEvent } from './api'
import { useI18n } from './i18n'
import { catchUpWorkerLogs, fetchWorkerLogPage, filterLogs, indexLogRows, LOG_WINDOW, logHighlights, logPattern, logRow, workerLogURL } from './worker_log'
import type { LogFilter, LogRow } from './worker_log'
import './worker_log.css'

type History = { pages: LogRow[][]; before?: number; revision: number }
const clock = new Intl.DateTimeFormat(undefined, { hour: '2-digit', minute: '2-digit', second: '2-digit' })

const WorkerLogLine = memo(({ row, pattern, active, target }: {
  row: LogRow; pattern: RegExp | undefined; active: boolean; target?: RefObject<HTMLDivElement>
}) => {
  const time = Date.parse(row.time)
  return <div className={`log-line${active ? ' worker-log-current' : ''}`} ref={target}>
    <time dateTime={row.time}>{Number.isFinite(time) ? clock.format(time) : ''}</time>
    <span className={row.level !== 'other' ? `worker-log-${row.level}` : row.stderr ? 'stderr' : undefined}>{pattern ? logHighlights(row.text, pattern).map((part, i) => part.match ? <mark key={i}>{part.text}</mark> : part.text) : row.text}</span>
  </div>
})

export function WorkerLogPanel({ runId, projectId, logs, logRevision }: { runId: string; projectId?: string; logs: DashboardEvent[]; logRevision: number }) {
  const { l } = useI18n()
  const [query, setQuery] = useState('')
  const [filter, setFilter] = useState<LogFilter>('all')
  const [history, setHistory] = useState<History>()
  const [requestPage, setRequestPage] = useState(false)
  const [failed, setFailed] = useState(false)
  const [anchor, setAnchor] = useState<number>()
  const [hit, setHit] = useState<number>()
  const [pinInitialHit, setPinInitialHit] = useState(false)
  const body = useRef<HTMLDivElement>(null)
  const target = useRef<HTMLDivElement>(null)
  const observed = useRef(new Map<number, LogRow>())
  const cache = useRef(new WeakMap<DashboardEvent, LogRow>())
  const pattern = useMemo(() => logPattern(query), [query])
  const searching = Boolean(pattern)
  const filtering = searching || filter !== 'all'
  const hasMore = !history || history.before !== undefined
  const needsCatchUp = history !== undefined && history.revision !== logRevision
  const loading = !failed && (needsCatchUp || (hasMore && (filtering || requestPage)))

  useEffect(() => {
    if (!loading) return
    const controller = new AbortController()
    const load = async () => {
      try {
        if (needsCatchUp && history) {
          const pages = await catchUpWorkerLogs(runId, projectId, history.pages[0]?.[0]?.id ?? 0, controller.signal)
          if (controller.signal.aborted) return
          setHistory({ ...history, revision: logRevision, pages: [...pages, ...history.pages] })
        } else {
          const page = await fetchWorkerLogPage(runId, projectId, history?.before, controller.signal)
          if (controller.signal.aborted) return
          setHistory({ pages: [...(history?.pages ?? []), page.rows], before: page.before, revision: logRevision })
          setRequestPage(false)
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true)
      }
    }
    void load()
    return () => controller.abort()
  }, [runId, projectId, history, logRevision, loading, needsCatchUp])

  // Keep the live rows observed during history navigation. They age out of the
  // stream's 250-row backfill but must not disappear under a pinned viewport.
  const liveRows = useMemo(() => {
    const floor = history?.pages[0]?.[0]?.id ?? 0
    const rows = (filtering || history || anchor !== undefined) ? observed.current : new Map<number, LogRow>()
    for (const id of rows.keys()) if (id <= floor) rows.delete(id)
    for (const event of logs) {
      if (event.run_id !== runId || event.id <= floor || rows.has(event.id)) continue
      let row = cache.current.get(event)
      if (!row) { row = logRow(event); cache.current.set(event, row) }
      rows.set(row.id, row)
    }
    return [...rows.values()].sort((a, b) => b.id - a.id)
  }, [logs, runId, history, filtering, anchor])

  const pageMatches = useMemo(() => new WeakMap<LogRow[], LogRow[]>(), [filter, pattern])
  const historicHits = useMemo(() => (history?.pages ?? []).map((rows) => {
    const cached = pageMatches.get(rows)
    if (cached) return cached
    const matches = filterLogs(rows, filter, pattern)
    pageMatches.set(rows, matches)
    return matches
  }), [history, filter, pattern, pageMatches])
  const liveHits = useMemo(() => filterLogs(liveRows, filter, pattern), [liveRows, filter, pattern])
  const { count, rowAt, offsetFor, windowAt } = useMemo(() => indexLogRows([liveHits, ...historicHits]), [liveHits, historicHits])
  const offset = anchor === undefined ? 0 : offsetFor(anchor)
  const visible = windowAt(offset)
  const currentHit = searching ? hit ?? rowAt(0)?.id : undefined
  const hitIndex = currentHit === undefined ? -1 : offsetFor(currentHit)

  useLayoutEffect(() => {
    if (!pinInitialHit || currentHit === undefined) return
    setHit(currentHit)
    setAnchor(currentHit)
    setPinInitialHit(false)
  }, [pinInitialHit, currentHit])

  useLayoutEffect(() => {
    if (anchor === undefined && body.current) body.current.scrollTop = body.current.scrollHeight
  }, [anchor, rowAt(0)?.id])

  useLayoutEffect(() => {
    const line = target.current
    const viewport = body.current
    if (!hit || !line || !viewport) return
    // Scroll only the log viewport. Do not move focus or scroll the page.
    const lineBox = line.getBoundingClientRect()
    const bodyBox = viewport.getBoundingClientRect()
    if (lineBox.top < bodyBox.top || lineBox.bottom > bodyBox.bottom) viewport.scrollTop += lineBox.top - bodyBox.top
  }, [hit, anchor])

  const resetPosition = () => { setAnchor(undefined); setHit(undefined); setPinInitialHit(false) }
  const jump = (delta: number) => {
    const row = rowAt(hitIndex + delta)
    if (!row) return
    setHit(row.id)
    if (hitIndex + delta < offset || hitIndex + delta >= offset + LOG_WINDOW) {
      setAnchor(row.id)
    } else if (anchor === undefined) {
      setAnchor(rowAt(offset)?.id)
    }
  }
  const showOlder = () => {
    const edge = rowAt(offset + LOG_WINDOW - 1)?.id ?? visible[0]?.id
    setAnchor(rowAt(offset + LOG_WINDOW)?.id ?? (edge === undefined ? anchor : edge - 1))
    if (offset + LOG_WINDOW >= count && hasMore) setRequestPage(true)
  }
  const showNewer = () => {
    setAnchor(offset <= LOG_WINDOW ? undefined : rowAt(offset - LOG_WINDOW)?.id)
  }

  return <section className="log-panel console-log worker-log">
    <div className="panel-head compact"><div><div className="eyebrow">{l('STREAM / STDOUT + STDERR', '输出流 / STDOUT + STDERR')}</div><h3>{l('Worker log', '工作进程日志')}</h3></div><Terminal size={16} /></div>
    <div className="worker-log-controls">
      <label className="worker-log-search"><span>{l('Find', '检索')}</span>
        <input type="search" maxLength={256} value={query} placeholder={l('Search full history', '搜索完整日志')}
          onInput={(event) => {
            const value = event.currentTarget.value
            setQuery(value)
            resetPosition()
            setPinInitialHit(Boolean(value.trim()))
          }}
          onKeyDown={(event) => { if (event.key === 'Enter' && searching && !event.isComposing) { event.preventDefault(); jump(event.shiftKey ? -1 : 1) } }} />
      </label>
      <button type="button" disabled={!searching || hitIndex < 0 || hitIndex + 1 >= count} onClick={() => jump(1)}>{l('↑ Previous', '↑ 上一处')}</button>
      <button type="button" disabled={!searching || hitIndex <= 0} onClick={() => jump(-1)}>{l('↓ Next', '↓ 下一处')}</button>
      <a className="worker-log-download" href={workerLogURL(runId, 'raw', projectId)} download>{l('Download full log', '下载完整日志')}</a>
    </div>
    <div className="worker-log-controls">
      {([['all', l('All', '全部')], ['error', 'ERROR'], ['warn', 'WARN'], ['other', l('Other', '其他')]] as const).map(([value, label]) =>
        <button key={value} type="button" className="worker-log-chip" aria-pressed={filter === value} onClick={() => { setFilter(value); resetPosition() }}>{label}</button>)}
      <span className="worker-log-status" role="status">{failed ? l('History unavailable', '日志历史加载失败') : loading || (filtering && hasMore) ? l('Reading history…', '正在读取历史…') : ''}</span>
      {failed && <button type="button" onClick={() => { setFailed(false); setRequestPage(true) }}>{l('Retry', '重试')}</button>}
      {searching && <span className="worker-log-status">{l(`${hitIndex < 0 ? 0 : count - hitIndex}/${count} matches`, `命中 ${hitIndex < 0 ? 0 : count - hitIndex}/${count}`)}</span>}
    </div>
    <div ref={body} className="log-body" tabIndex={0} aria-label={l('Worker log entries', '工作进程日志行')}
      onScroll={(event) => {
        const element = event.currentTarget
        if (anchor === undefined && element.scrollHeight - element.scrollTop - element.clientHeight > 4) setAnchor(rowAt(0)?.id)
      }}>
      {visible.length ? visible.map((row) => <WorkerLogLine key={row.id} row={row} pattern={pattern} active={row.id === currentHit} target={row.id === hit ? target : undefined} />)
        : <div className="log-empty">{loading ? l('Reading history…', '正在读取历史…') : filtering ? l('No matches in loaded history', '已加载日志中无命中') : l('No worker output', '暂无工作进程输出')}</div>}
    </div>
    <div className="worker-log-controls worker-log-nav">
      <button type="button" disabled={loading || failed || (offset + LOG_WINDOW >= count && !hasMore)} onClick={showOlder}>{l('Older', '较早')}</button>
      <button type="button" disabled={!offset} onClick={showNewer}>{l('Newer', '较新')}</button>
      <button type="button" disabled={anchor === undefined} onClick={resetPosition}>{l('Follow latest', '跟随最新')}</button>
    </div>
  </section>
}
