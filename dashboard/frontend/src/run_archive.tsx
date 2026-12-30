import { useMemo, useState } from 'preact/hooks'
import { ChevronRight, CircleAlert, RotateCcw } from 'lucide-preact'
import { formatDuration, Run, type RunHistoryFilter } from './api'
import { statusLabel, useI18n, type Language } from './i18n'
import { RunHistoryControls, type useRunHistory } from './run_history'
import './peer_records.css'

export type ArchiveSortKey = 'submitted' | 'updated' | 'step' | 'name' | 'status'
export type ArchiveSort = { key: ArchiveSortKey; dir: 1 | -1 }

export function runLabel(run: Run): string {
  return run.config?.name ?? run.config?.workflow_name ?? run.template_id
}

export function recordIdLabel(id: string): string {
  return id.startsWith('peer/') ? id.slice(id.lastIndexOf('/') + 1) : id
}

export function RunSourceBadge({ run }: { run: Run }) {
  const { l } = useI18n()
  return run.source ? <span className="peer-source-badge" title={l(`Remote source ${run.source} · read-only`, `远端来源 ${run.source} · 只读`)}>{run.source}</span> : null
}

/** 设备集语义: 无卡是 cpu, 单卡/多卡显式写 GPU 索引, 避免把 GPU 0 读成 0 张卡. */
export function devicesLabel(devices: number[] | undefined, accelerator?: string): string {
  const list = devices ?? []
  if (accelerator === 'auto') return 'auto'
  if (!list.length) return accelerator === 'xpu' ? 'xpu' : 'cpu'
  return `${accelerator === 'xpu' ? 'XPU' : 'GPU'} ${list.join(', ')}`
}

/** Archive 单行结果摘要: 失败给错误信息, 成功给 checkpoint 或 completed. */
export function outcomeLabel(run: Run, language: Language = 'en'): string {
  const error = run.error_message?.trim()
  if (error) return error.replace(/\s+/g, ' ')
  const checkpoint = run.checkpoint_path?.split('/').filter(Boolean).pop()
  if (checkpoint) return language === 'zh' ? `检查点 · ${checkpoint}` : `checkpoint · ${checkpoint}`
  return run.status === 'succeeded' ? (language === 'zh' ? '已完成' : 'completed') : '—'
}

/** 状态 + 模板 + 名称/id 搜索三重过滤, 'all' 表示不限. */
export function filterRuns(runs: Run[], status: string, template: string, query: string): Run[] {
  const needle = query.trim().toLowerCase()
  return runs.filter((run) =>
    (status === 'all' || run.status === status)
    && (template === 'all' || run.template_id === template)
    && (!needle
      || runLabel(run).toLowerCase().includes(needle)
      || run.source?.toLowerCase().includes(needle)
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

export function RunArchive({ runs, onOpen, onRerun, rerunning, history, onFilterHistory }: {
  runs: Run[]
  onOpen: (id: string) => void
  onRerun?: (id: string) => void
  rerunning?: string
  history?: ReturnType<typeof useRunHistory>
  onFilterHistory?: (filter: RunHistoryFilter) => void
}) {
  const { l, language } = useI18n()
  const [status, setStatus] = useState('all')
  const [template, setTemplate] = useState('all')
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState<ArchiveSort>({ key: 'submitted', dir: -1 })
  const statuses = [...new Set([...runs.map((run) => run.status), ...(status === 'all' ? [] : [status])])].sort()
  const templates = [...new Set([...runs.map((run) => run.template_id), ...(template === 'all' ? [] : [template])])].sort()
  const visible = useMemo(() => sortRuns(filterRuns(runs, status, template, query), sort), [runs, status, template, query, sort])
  const toggleSort = (key: ArchiveSortKey) => setSort((current) => current.key === key ? { key, dir: current.dir === 1 ? -1 : 1 } : { key, dir: key === 'name' || key === 'status' ? 1 : -1 })
  const columnLabel = (key: ArchiveSortKey): string => {
    switch (key) {
      case 'status': return l('STATUS', '状态')
      case 'name': return l('RUN', '运行')
      case 'step': return l('PROGRESS', '进度')
      case 'submitted': return l('SUBMITTED', '提交时间')
      case 'updated': return l('DURATION', '耗时')
      default: return ''
    }
  }
  const locale = language === 'zh' ? 'zh-CN' : 'en-US'

  return <section className="archive-view" aria-label="Run archive">
    <div className="archive-filters">
      <label className="field"><span>{l('Status', '状态')}</span><select value={status} onChange={(event) => {
        const next = event.currentTarget.value
        setStatus(next)
        onFilterHistory?.({ query, status: next, template })
      }}><option value="all">{l('all', '全部')}</option>{statuses.map((item) => <option key={item} value={item}>{statusLabel(item, language)}</option>)}</select></label>
      <label className="field"><span>{l('Template', '模板')}</span><select value={template} onChange={(event) => {
        const next = event.currentTarget.value
        setTemplate(next)
        onFilterHistory?.({ query, status, template: next })
      }}><option value="all">{l('all', '全部')}</option>{templates.map((item) => <option key={item} value={item}>{item}</option>)}</select></label>
      <label className="field grow"><span>{l('Search', '搜索')}</span><input value={query} onInput={(event) => {
        const next = event.currentTarget.value
        setQuery(next)
        onFilterHistory?.({ query: next, status, template })
      }} placeholder={l('run name or id', '运行名称或 ID')} /></label>
      <span className="archive-count">{l(`${visible.length} shown · sort applies to loaded rows`, `显示 ${visible.length} 条 · 仅对已加载记录排序`)}</span>
    </div>
    <div className="archive-table-wrap">
    <table className="archive-table">
      <thead><tr>
        {COLUMNS.map((column) => <th key={column.key}><button type="button" onClick={() => toggleSort(column.key)} aria-label={l(`Sort by ${column.label}`, `按 ${columnLabel(column.key)} 排序`)}>{columnLabel(column.key)}{sort.key === column.key ? (sort.dir === 1 ? ' ↑' : ' ↓') : ''}</button></th>)}
        <th>{l('RESULT', '结果')}</th><th>{l('DEVICES', '设备')}</th><th>{l('OPEN', '打开')}</th>
      </tr></thead>
      <tbody>{visible.map((run) => {
        const total = run.total_train_steps ?? 0
        const progress = total > 0 ? Math.min(100, run.last_step / total * 100) : run.status === 'succeeded' ? 100 : 0
        const outcome = outcomeLabel(run, language)
        const failedWithReason = Boolean(run.error_message?.trim())
        return <tr key={run.id}>
          <td><span className={`status-marker ${run.status}`} />{statusLabel(run.status, language)}</td>
           <td className="archive-name"><strong>{runLabel(run)} <RunSourceBadge run={run} /></strong>{run.parent_run_id ? <small>{run.config?.rerun_from_run_id ? l(' · rerun', ' · 重跑') : l(' · resume', ' · 续训')} {recordIdLabel(run.parent_run_id).slice(0, 6)}</small> : null}<small className="archive-id">{recordIdLabel(run.id).slice(0, 12)}</small></td>
          <td><span className="archive-progress"><span className="bar"><i style={{ width: `${progress}%` }} /></span><small>{run.last_step.toLocaleString()}{total > 0 ? `/${total.toLocaleString()}` : ''}{l(` · ep ${run.last_epoch}`, ` · 第 ${run.last_epoch} 轮`)}</small></span></td>
          <td>{new Date(run.submitted_at).toLocaleString(locale, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })}</td>
           <td>{formatDuration(run.started_at, run.finished_at)}</td>
           <td className="archive-result"><span className={`archive-result-text ${failedWithReason ? 'is-error' : ''}`} title={run.error_message ?? run.checkpoint_path ?? outcome}>{failedWithReason && <CircleAlert size={12} aria-hidden="true" />}<span>{outcome}</span></span></td>
          <td>{devicesLabel(run.devices, run.config?.accelerator)}</td>
           <td>{run.source ? <span className="muted">{l('Read only', '只读')}</span> : <><button type="button" className="button subtle" aria-label={l(`Open ${runLabel(run)}`, `打开 ${runLabel(run)}`)} onClick={() => onOpen(run.id)}><ChevronRight size={13} /> {l('Open', '打开')}</button>{run.workflow_id && run.finished_at && onRerun && <button type="button" className="button subtle" disabled={Boolean(rerunning)} aria-label={l(`Rerun ${runLabel(run)}`, `重跑 ${runLabel(run)}`)} onClick={() => onRerun(run.id)}><RotateCcw size={13} /> {rerunning === run.id ? l('Rerunning…', '重跑中…') : l('Rerun', '重跑')}</button>}</>}</td>
        </tr>
      })}</tbody>
    </table>
    </div>
    {!visible.length && !history?.loading && !history?.failed && <div className="console-empty">{l('no runs match the filters', '没有符合筛选条件的运行')}</div>}
    {history && <RunHistoryControls history={history} />}
  </section>
}
