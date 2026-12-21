import { useEffect, useState } from 'preact/hooks'
import { api, MetricSnapshot, Run } from './api'
import { runColor } from './run_colors'
import type { Theme } from './theme'
import { useI18n } from './i18n'
import { editingText } from './command_palette'

/** 与调度层 ACTIVE 语义一致: 这些状态的 run 占用卡或 CPU 槽, 进入矩阵. */
export const ACTIVE_STATUSES = new Set(['queued', 'validating', 'starting', 'running', 'pause_requested', 'paused', 'stopping', 'checkpoint_pausing'])

export const COMPARE_LIMIT = 5

/** 把一条序列降采样到 max 个桶均值, 供矩阵 mini sparkline. */
export function sparkValues(values: number[], max = 40): number[] {
  if (values.length <= max) return values
  const out: number[] = []
  for (let i = 0; i < max; i++) {
    const from = Math.floor(i * values.length / max)
    const to = Math.max(from + 1, Math.floor((i + 1) * values.length / max))
    let sum = 0
    for (let k = from; k < to; k++) sum += values[k]
    out.push(sum / (to - from))
  }
  return out
}

export function latestLoss(snapshot?: MetricSnapshot): number | null {
  const samples = snapshot?.metrics ?? []
  for (let i = samples.length - 1; i >= 0; i--) {
    const value = samples[i].metrics.train_loss
    if (value != null) return value
  }
  // overview 快照只带 trends, 从序列尾点回退.
  const trend = (snapshot?.trends ?? []).find((item) => item.name === 'train_loss')
  const points = trend?.points ?? []
  for (let i = points.length - 1; i >= 0; i--) {
    if (points[i].value != null) return points[i].value
  }
  return null
}

function bestValidation(snapshot?: MetricSnapshot): string {
  const validation = snapshot?.validation ?? {}
  const acc = validation.val_accuracy?.best
  if (acc && acc.value != null) return `${(acc.value * 100).toFixed(1)}%`
  const loss = validation.val_loss?.best
  if (loss && loss.value != null) return loss.value.toFixed(3)
  return '—'
}

function useRunMatrix(ids: string[], projectId?: string): Record<string, MetricSnapshot> {
  const [snapshots, setSnapshots] = useState<Record<string, MetricSnapshot>>({})
  const key = ids.join(',')
  useEffect(() => {
    if (!ids.length) return
    const controller = new AbortController()
    let timer = 0
    const load = async () => {
      const results = await Promise.all(ids.map(async (id) => {
        try {
          return [id, await api.metrics(id, { view: 'recent' }, controller.signal, projectId)] as const
        } catch {
          return null
        }
      }))
      if (controller.signal.aborted) return
      setSnapshots((current) => {
        const next = { ...current }
        for (const item of results) if (item) next[item[0]] = item[1]
        return next
      })
      timer = window.setTimeout(load, 5000)
    }
    load()
    return () => { controller.abort(); window.clearTimeout(timer) }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  return snapshots
}

export function RunMatrix({ runs, compareIds, onToggleCompare, onSelect, theme, projectId }: {
  runs: Run[]
  compareIds: string[]
  onToggleCompare: (id: string) => void
  onSelect: (id: string) => void
  theme: Theme
  projectId?: string
}) {
  const { l } = useI18n()
  const active = runs.filter((run) => ACTIVE_STATUSES.has(run.status))
  const snapshots = useRunMatrix(active.map((run) => run.id), projectId)
  return <section className={`run-matrix ${active.length ? '' : 'is-empty'}`} aria-label={l('Active runs', '活跃运行')} onKeyDown={(event) => {
    if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey || editingText(event.target)) return
    if (event.key !== 'j' && event.key !== 'k') return
    const names = [...event.currentTarget.querySelectorAll<HTMLButtonElement>('.matrix-name')]
    const row = event.target instanceof Element ? event.target.closest('.matrix-row') : null
    const current = names.findIndex((button) => row?.contains(button))
    if (!names.length) return
    event.preventDefault()
    const next = current < 0 ? (event.key === 'j' ? 0 : names.length - 1) : Math.max(0, Math.min(names.length - 1, current + (event.key === 'j' ? 1 : -1)))
    names[next].focus()
  }}>
    <div className="matrix-head"><span>{l(`ACTIVE RUNS · ${active.length}`, `活跃运行 · ${active.length}`)}</span><span>{l(`tick to compare (max ${COMPARE_LIMIT}) · j/k moves, Enter opens`, `勾选对比 (最多 ${COMPARE_LIMIT} 条) · j/k 移动, Enter 聚焦`)}</span></div>
    {active.length ? active.map((run, index) => {
      const snapshot = snapshots[run.id]
      const name = run.config?.name ?? run.config?.workflow_name ?? run.template_id
      const color = runColor(index, theme)
      const total = run.total_train_steps ?? 0
      const progress = total > 0 ? Math.min(100, run.last_step / total * 100) : run.status === 'succeeded' ? 100 : 0
      const loss = latestLoss(snapshot)
      const values = sparkValues((snapshot?.metrics ?? []).filter((sample) => sample.metrics.train_loss != null).map((sample) => sample.metrics.train_loss))
      const path = values.length > 1 ? values.map((value, k) => `${k ? 'L' : 'M'}${(k / (values.length - 1) * 80).toFixed(1)},${(20 - Math.min(1, Math.max(0, value / 3)) * 18).toFixed(1)}`).join('') : ''
      const checked = compareIds.includes(run.id)
      return <div className="matrix-row" key={run.id}>
        <input type="checkbox" className="matrix-check" checked={checked} disabled={!checked && compareIds.length >= COMPARE_LIMIT} aria-label={l(`Compare ${name}`, `对比 ${name}`)} onChange={() => onToggleCompare(run.id)} />
        <button type="button" className="matrix-name" onClick={() => onSelect(run.id)} title={l(`Focus ${name}`, `聚焦 ${name}`)}>
          <span className={`status-marker ${run.status}`} /><strong>{name}</strong>
        </button>
        <span className="matrix-devices">{(run.devices ?? []).length ? (run.devices ?? []).map((device) => <i key={device} style={{ background: color }} title={`GPU ${device}`}>{device}</i>) : <em>{l('cpu', 'CPU')}</em>}</span>
        <span className="matrix-progress"><span className="bar"><i style={{ width: `${progress}%`, background: color }} /></span><small>{run.last_step.toLocaleString()}{total > 0 ? `/${total.toLocaleString()}` : ''}</small></span>
        <span className="matrix-loss">{loss == null ? '—' : loss.toFixed(3)}</span>
        <span className="matrix-best">{bestValidation(snapshot)}</span>
        <svg className="matrix-spark" viewBox="0 0 80 20" preserveAspectRatio="none" aria-label={l(`${name} loss trend`, `${name} loss 趋势`)}>{path && <path d={path} fill="none" stroke={color} stroke-width="1.3" />}</svg>
      </div>
    }) : <div className="matrix-empty">{l('No active runs · showing the latest recorded run below', '当前没有活跃运行 · 下方显示最近一条历史记录')}</div>}
  </section>
}
