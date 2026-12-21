import { useEffect, useState } from 'preact/hooks'
import { api, type Experiment } from './api'
import { useI18n } from './i18n'
import './experiment_summary.css'

export type ParameterChange = { key: string; previous?: unknown; current?: unknown }
export type SummaryMetric = { latest: number; best: number; direction: 'min' | 'max' }
export type SummaryRun = {
  run_id: string
  submitted_at: string
  revision: number | null
  metrics: Record<string, SummaryMetric>
  previous_run_id?: string
  parameters_available: boolean
  parameter_diff: ParameterChange[] | null
}
export type ExperimentSummary = { experiment_id: string; runs: SummaryRun[] }

function Value({ value }: { value: unknown }) {
  return <code>{value === undefined ? '—' : JSON.stringify(value)}</code>
}

export function ExperimentSummaryPanel({ experiment, projectId, onOpenRun }: { experiment: Experiment; projectId: string; onOpenRun: (id: string) => void }) {
  const { l } = useI18n()
  const [summary, setSummary] = useState<ExperimentSummary | null>(null)
  const [error, setError] = useState('')
  const [refresh, setRefresh] = useState(0)
  const [selected, setSelected] = useState('')
  useEffect(() => {
    let active = true
    const load = async () => {
      try {
        const response = await api.experimentSummary(experiment.id, projectId)
        if (active) { setSummary(response); setError('') }
      } catch (reason) {
        if (active) setError(reason instanceof Error ? reason.message : String(reason))
      }
    }
    void load()
    return () => { active = false }
  }, [experiment.id, experiment.revision, projectId, refresh])
  const runs = summary?.runs ?? []
  const keys = [...new Set(runs.flatMap((run) => Object.keys(run.metrics)))].sort()
  const current = runs.find((run) => run.run_id === selected) ?? runs[runs.length - 1]
  const label = (run: SummaryRun, i: number) => run.revision != null ? `${l('rev', '修订')} ${run.revision}` : `${l('run', '运行')} ${i + 1}`
  return <section className="experiment-detail experiment-summary">
    <header className="experiment-head"><div><div className="eyebrow">{l('EXPERIMENT SUMMARY', '实验摘要')}</div><h1>{experiment.name}</h1></div><button type="button" className="button subtle" onClick={() => setRefresh((n) => n + 1)}>{l('Refresh', '刷新')}</button></header>
    {error && <div className="form-error" role="alert">{error}</div>}
    {!summary && !error && <p>{l('Loading summary…', '正在加载摘要…')}</p>}
    {summary && !runs.length && <p className="workbench-empty">{l('No runs for this experiment yet.', '该实验暂无运行。')}</p>}
    {!!runs.length && <>
      <h3>{l('Best metric trend', '最佳指标趋势')}</h3>
      <p className="muted">{l('Run order · loss: minimum; other metrics: maximum. Missing revisions show run order.', '按运行顺序 · loss 取最小值，其他指标取最大值。缺失修订号时显示运行序号。')}</p>
      {!keys.length && <p>{l('No recorded metrics', '暂无记录指标')}</p>}
      <div className="summary-trends">{keys.map((key) => {
        const points = runs.map((run) => run.metrics[key]?.best)
        const actual = points.filter((v): v is number => v !== undefined)
        const low = Math.min(...actual), high = Math.max(...actual)
        const x = (i: number) => 12 + i * 176 / Math.max(1, points.length - 1)
        const y = (v: number) => high === low ? 24 : 41 - (v-low)*34/(high-low)
        return <div className="summary-trend" key={key}><strong>{key}</strong><svg viewBox="0 0 200 48" role="img" aria-label={`${key} ${l('best trend', '最佳趋势')}`}>
          {points.map((value, i) => value === undefined ? null : <g key={i}>{i > 0 && points[i-1] !== undefined && <line x1={x(i-1)} y1={y(points[i-1]!)} x2={x(i)} y2={y(value)} stroke="currentColor" /> }<circle cx={x(i)} cy={y(value)} r="3" fill="currentColor"><title>{label(runs[i], i)} · {value}</title></circle></g>)}
        </svg><small>{label(runs[0], 0)} → {label(runs[runs.length - 1], runs.length-1)}</small></div>
      })}</div>
      <h3>{l('Latest / best metrics', '最近 / 最佳指标')}</h3>
      <div className="summary-table-scroll"><table><thead><tr><th>{l('Run', '运行')}</th>{keys.map((key) => <th key={key}>{key}</th>)}</tr></thead><tbody>{runs.map((run, i) => <tr key={run.run_id}><th><button type="button" className="button subtle" title={run.run_id} onClick={() => onOpenRun(run.run_id)}>{label(run, i)} · {run.run_id.slice(0, 8)}</button></th>{keys.map((key) => <td key={key}>{run.metrics[key] ? `${run.metrics[key].latest} / ${run.metrics[key].best}` : '—'}</td>)}</tr>)}</tbody></table></div>
      <h3>{l('Compare with previous run', '对比上一版')}</h3>
      {current && <><label className="field"><span>{l('Run to compare', '选择运行')}</span><select value={current.run_id} onChange={(event) => setSelected(event.currentTarget.value)}>{runs.map((run,i) => <option value={run.run_id} key={run.run_id}>{label(run,i)} · {run.run_id.slice(0,8)}</option>)}</select></label>
      {!current.previous_run_id ? <p>{l('First run; no previous run.', '首次运行，无上一版。')}</p> : current.parameter_diff === null ? <p>{l('Resolved parameters are unavailable for one or both runs.', '至少一条运行缺少已解析参数，无法比较。')}</p> : !current.parameter_diff.length ? <p>{l('No parameter changes.', '没有参数变化。')}</p> : <div className="summary-table-scroll"><table><thead><tr><th>{l('Changed key', '变更键')}</th><th>{l('Previous', '之前')}</th><th>{l('Current', '当前')}</th></tr></thead><tbody>{current.parameter_diff.map((change) => <tr key={change.key}><th><mark>{change.key}</mark></th><td><Value value={change.previous} /></td><td><Value value={change.current} /></td></tr>)}</tbody></table></div>}
      </>}
    </>}
  </section>
}
