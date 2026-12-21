import type { DashboardEvent } from './api'

export type LogLevel = 'error' | 'warn' | 'other'
export type LogFilter = LogLevel | 'all'
export type LogRow = { id: number; time: string; text: string; level: LogLevel; stderr: boolean }
export const LOG_WINDOW = 100

// Strip terminal color/control sequences for display and search, not for raw export.
const ansi = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g
const error = /\b(?:error|fatal|critical|traceback|exception)\b/i
const warn = /\bwarn(?:ing)?\b/i
const exceptionType = /\b[A-Za-z_]\w*(?:Error|Exception)\b/
const warningType = /\b[A-Za-z_]\w*Warning\b/

export function logRow(event: DashboardEvent): LogRow {
  const text = String(event.payload.message ?? '').replace(ansi, '')
  return { id: event.id, time: event.created_at, text,
    level: error.test(text) || exceptionType.test(text) ? 'error' : warn.test(text) || warningType.test(text) ? 'warn' : 'other',
    stderr: event.payload.stream === 'stderr' }
}

export function logPattern(query: string): RegExp | undefined {
  const text = query.trim()
  return text ? new RegExp(text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'), 'iu') : undefined
}

export function filterLogs(rows: LogRow[], filter: LogFilter, pattern: RegExp | undefined): LogRow[] {
  if (filter === 'all' && !pattern) return rows
  return rows.filter((row) => (filter === 'all' || row.level === filter) && (!pattern || pattern.test(row.text)))
}

// Find the first row at or below an anchor in a newest-first result. This keeps
// an older viewport and a selected search hit stable as newer events are added.
export function logOffset(rows: LogRow[], anchor: number): number {
  let low = 0
  let high = rows.length
  while (low < high) {
    const mid = (low + high) >>> 1
    if (rows[mid].id > anchor) low = mid + 1
    else high = mid
  }
  return low
}

export function logHighlights(text: string, pattern: RegExp) {
  const parts: { text: string; match: boolean }[] = []
  let end = 0
  let count = 0
  for (const match of text.matchAll(new RegExp(pattern.source, 'giu'))) {
    const index = match.index
    if (index > end) parts.push({ text: text.slice(end, index), match: false })
    parts.push({ text: match[0], match: true })
    end = index + match[0].length
    if (++count === 64) break
  }
  if (end < text.length) parts.push({ text: text.slice(end), match: false })
  return parts
}

// Index chunks without copying or rendering every matching entry on live updates.
export function indexLogRows(pages: LogRow[][]) {
  let count = 0
  const chunks = pages.filter((rows) => rows.length).map((rows) => {
    const start = count
    count += rows.length
    return { start, rows }
  })
  const rowAt = (index: number): LogRow | undefined => {
    if (index < 0 || index >= count) return undefined
    let low = 0
    let high = chunks.length - 1
    while (low < high) {
      const mid = (low + high + 1) >>> 1
      if (chunks[mid].start <= index) low = mid
      else high = mid - 1
    }
    return chunks[low].rows[index - chunks[low].start]
  }
  const offsetFor = (id: number) => {
    let low = 0
    let high = chunks.length
    while (low < high) {
      const mid = (low + high) >>> 1
      if (chunks[mid].rows.at(-1)!.id > id) low = mid + 1
      else high = mid
    }
    return low < chunks.length ? chunks[low].start + logOffset(chunks[low].rows, id) : count
  }
  const windowAt = (offset: number) => {
    const rows: LogRow[] = []
    for (let i = Math.min(count, offset + LOG_WINDOW) - 1; i >= offset; i--) rows.push(rowAt(i)!)
    return rows
  }
  return { count, rowAt, offsetFor, windowAt }
}

export function workerLogURL(runId: string, resource: 'history' | 'raw', projectId?: string, before?: number) {
  const params = new URLSearchParams()
  if (projectId) params.set('project_id', projectId)
  if (before !== undefined) params.set('before', String(before))
  const query = params.toString()
  return `/api/runs/${encodeURIComponent(runId)}/logs/${resource}${query ? `?${query}` : ''}`
}

export async function fetchWorkerLogPage(runId: string, projectId: string | undefined, before: number | undefined, signal: AbortSignal) {
  const response = await fetch(workerLogURL(runId, 'history', projectId, before), { signal })
  if (!response.ok) throw new Error(`Worker log history: ${response.status}`)
  const page: { events: DashboardEvent[]; next_before?: number } = await response.json()
  return { rows: page.events.map(logRow), before: page.next_before }
}

export async function catchUpWorkerLogs(runId: string, projectId: string | undefined, after: number, signal: AbortSignal) {
  const pages: LogRow[][] = []
  let before: number | undefined
  do {
    const page = await fetchWorkerLogPage(runId, projectId, before, signal)
    const unseen = page.rows.slice(0, logOffset(page.rows, after))
    if (unseen.length) pages.push(unseen)
    if (unseen.length < page.rows.length) break
    before = page.before
  } while (before !== undefined)
  return pages
}
