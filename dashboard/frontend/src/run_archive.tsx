import { useMemo, useState } from 'preact/hooks'
import { ChevronRight } from 'lucide-preact'
import { formatDuration, Run } from './api'

export type ArchiveSortKey = 'submitted' | 'updated' | 'step' | 'name' | 'status'
export type ArchiveSort = { key: ArchiveSortKey; dir: 1 | -1 }

export function runLabel(run: Run): string {
  return run.config?.name ?? run.config?.workflow_name ?? run.template_id
}

/** 状态 + 模板 + 名称/id 搜索三重过滤, 'all' 表示不限. */
export function filterRuns(runs: Run[], status: string, template: string, query: string): Run[] {
  const needle = query.trim().toLowerCase()
  return runs.filter((run) =>
    (status === 'all' || run.status === status)
    && (template === 'all' || run.template_id === template)
    && (!needle
      || runLabel(run).toLowerCase().includes(needle)
      || run.id.toLowerCase().includes(needle)))
}

export function sortRuns(runs: Run[], sort: ArchiveSort): Run[] {
  const value = (run: Run): string | number => {
    switch (sort.key) {
      case 'submitted': return Date.parse(run.submitted_at) || 0
      case 'updated': return Date.parse(run.updated_at) || 0
      case 'step': return run.last_step
      case 'status': return run.status
      default: return runLabel(run).toLowerCase()
    }
  }
  return [...runs].sort((a, b) => {
    const left = value(a)
    const right = value(b)
    return (left < right ? -1 : left > right ? 1 : 0) * sort.dir
  })
}

const COLUMNS: { key: ArchiveSortKey; label: string }[] = [
  { key: 'status', label: 'STATUS' },
  { key: 'name', label: 'RUN' },
  { key: 'step', label: 'PROGRESS' },
  { key: 'submitted', label: 'SUBMITTED' },
  { key: 'updated', label: 'DURATION' },
]

export function RunArchive({ runs, onOpen }: { runs: Run[]; onOpen: (id: string) => void }) {
  const [status, setStatus] = useState('all')
  const [template, setTemplate] = useState('all')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<ArchiveSort>({ key: 'submitted', dir: -1 })
  const statuses = useMemo(() => [...new Set(runs.map((run) => run.status))].sort(), [runs])
  const templates = useMemo(() => [...new Set(runs.map((run) => run.template_id))].sort(), [runs])
  const visible = useMemo(() => sortRuns(filterRuns(runs, status, template, query), sort), [runs, status, template, query, sort])
  const toggleSort = (key: ArchiveSortKey) => setSort((current) => current.key === key ? { key, dir: current.dir === 1 ? -1 : 1 } : { key, dir: key === 'name' || key === 'status' ? 1 : -1 })

  return <section className="archive-view" aria-label="Run archive">
    <div className="archive-filters">
      <label className="field"><span>Status</span><select value={status} onChange={(event) => setStatus((event.target as HTMLSelectElement).value)}><option value="all">all</option>{statuses.map((item) => <option key={item} value={item}>{item.replaceAll('_', ' ')}</option>)}</select></label>
      <label className="field"><span>Template</span><select value={template} onChange={(event) => setTemplate((event.target as HTMLSelectElement).value)}><option value="all">all</option>{templates.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
      <label className="field grow"><span>Search</span><input value={query} onInput={(event) => setQuery((event.target as HTMLInputElement).value)} placeholder="run name or id" /></label>
      <span className="archive-count">{visible.length} / {runs.length} runs</span>
    </div>
    <table className="archive-table">
      <thead><tr>
        {COLUMNS.map((column) => <th key={column.key}><button type="button" onClick={() => toggleSort(column.key)} aria-label={`Sort by ${column.label}`}>{column.label}{sort.key === column.key ? (sort.dir === 1 ? ' ↑' : ' ↓') : ''}</button></th>)}
        <th>DEVICES</th><th>OPEN</th>
      </tr></thead>
      <tbody>{visible.map((run) => {
        const total = run.total_train_steps ?? 0
        const progress = total > 0 ? Math.min(100, run.last_step / total * 100) : run.status === 'succeeded' ? 100 : 0
        return <tr key={run.id}>
          <td><span className={`status-marker ${run.status}`} />{run.status.replaceAll('_', ' ')}</td>
          <td className="archive-name"><strong>{runLabel(run)}</strong>{run.parent_run_id ? <small> · resume {run.parent_run_id.slice(0, 6)}</small> : null}<small className="archive-id">{run.id.slice(0, 12)}</small></td>
          <td><span className="archive-progress"><span className="bar"><i style={{ width: `${progress}%` }} /></span><small>{run.last_step.toLocaleString()}{total > 0 ? `/${total.toLocaleString()}` : ''} · ep {run.last_epoch}</small></span></td>
          <td>{new Date(run.submitted_at).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
          <td>{formatDuration(run.started_at, run.finished_at)}</td>
          <td>{(run.devices ?? []).length ? (run.devices ?? []).join(', ') : 'cpu'}</td>
          <td><button type="button" className="button subtle" aria-label={`Open ${runLabel(run)}`} onClick={() => onOpen(run.id)}><ChevronRight size={13} /> Open</button></td>
        </tr>
      })}</tbody>
    </table>
    {!visible.length && <div className="console-empty">no runs match the filters</div>}
  </section>
}