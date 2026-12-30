import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { api, formatDuration, MetricPoint, MetricSnapshot, MetricTrend, Run } from './api'
import { CHART_AXIS, CHART_FONT } from './run_colors'
import { latestLoss } from './run_matrix'
import { devicesLabel } from './run_archive'
import type { Theme } from './theme'
import { useI18n } from './i18n'

export type OverlayEntry = { id: string; name: string; color: string; trends: MetricTrend[] }
export type OverlaySeries = { label: string; color: string; dash?: number[]; points: boolean; values: (number | null)[] }

function pickTrend(trends: MetricTrend[], name: string, kinds: string[]): MetricTrend | undefined {
  for (const kind of kinds) {
    const found = trends.find((trend) => trend.name === name && trend.sample_kind === kind)
    if (found) return found
  }
  return undefined
}

/** 跨 run 叠加: x 取各 run 关键点并集 (step 或 epoch), 缺失补 null. */
export function buildOverlay(entries: OverlayEntry[], align: 'step' | 'epoch'): { xs: number[]; series: OverlaySeries[] } {
  const keyOf = (point: MetricPoint) => (align === 'step' ? point.global_step : point.epoch)
  const picked = entries.map((entry) => ({
    entry,
    train: pickTrend(entry.trends, 'train_loss', ['train_step', 'train_epoch', 'legacy']),
    val: pickTrend(entry.trends, 'val_loss', ['validation_epoch', 'legacy']),
  }))
  const xs = [...new Set(picked.flatMap((item) => [...(item.train?.points ?? []), ...(item.val?.points ?? [])].map(keyOf)))].sort((a, b) => a - b)
  const series: OverlaySeries[] = []
  for (const { entry, train, val } of picked) {
    for (const [trend, label, points] of [[train, 'train', false], [val, 'val', true]] as const) {
      if (!trend) continue
      const byKey = new Map(trend.points.map((point) => [keyOf(point), point.value]))
      series.push({
        label: `${entry.name} · ${label}`,
        color: entry.color,
        dash: points ? [4, 3] : undefined,
        points,
        values: xs.map((key) => byKey.get(key) ?? null),
      })
    }
  }
  return { xs, series }
}

function runName(run: Run): string {
  return run.config?.name ?? run.config?.workflow_name ?? run.template_id
}

export function ComparePanel({ runs, colors, theme, onExit, onOpenWorkspace, projectId }: {
  runs: Run[]
  colors: Record<string, string>
  theme: Theme
  onExit: () => void
  onOpenWorkspace?: () => void
  projectId?: string
}) {
  const { l } = useI18n()
  const [snapshots, setSnapshots] = useState<Record<string, MetricSnapshot>>({})
  const [align, setAlign] = useState<'step' | 'epoch'>('step')
  const [issue, setIssue] = useState('')
  const [loading, setLoading] = useState(true)
  const [refresh, setRefresh] = useState(0)
  const key = runs.map((run) => run.id).join(',')
  const colorKey = runs.map((run) => colors[run.id]).join(',')

  useEffect(() => {
    const controller = new AbortController()
    setLoading(true)
    setIssue('')
    Promise.all(runs.map(async (run) => {
      try {
        return [run.id, await api.metrics(run.id, { view: 'overview' }, controller.signal, projectId)] as const
      } catch (error) {
        if (!controller.signal.aborted) setIssue(error instanceof Error ? error.message : 'Unable to load comparison metrics')
        return null
      }
    })).then((results) => {
      if (controller.signal.aborted) return
      const next: Record<string, MetricSnapshot> = {}
      for (const item of results) if (item) next[item[0]] = item[1]
      setSnapshots(next)
      setLoading(false)
    })
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, refresh])

  const overlay = useMemo(() => buildOverlay(
    runs.map((run) => ({ id: run.id, name: runName(run), color: colors[run.id] ?? '#8a8577', trends: snapshots[run.id]?.trends ?? [] })),
    align,
  ), [snapshots, align, key, colorKey])

  const target = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const signature = JSON.stringify(overlay.series.map((item) => [item.label, item.color, item.points]))
  const latest = useRef(overlay)
  latest.current = overlay

  useEffect(() => {
    const node = target.current
    if (!node) return
    const instance = new uPlot({
      width: Math.max(1, node.clientWidth), height: 300,
      cursor: { drag: { x: true, y: false, setScale: true } },
      scales: { x: { time: false }, Loss: {} },
      axes: [
        { stroke: CHART_AXIS[theme].stroke, grid: { stroke: CHART_AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT },
        { scale: 'Loss', label: 'Loss', size: 49, labelSize: 16, stroke: CHART_AXIS[theme].stroke, grid: { stroke: CHART_AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT },
      ],
      series: [{ label: align === 'step' ? 'step' : 'epoch' }, ...latest.current.series.map((item): uPlot.Series => ({
        label: item.label, scale: 'Loss', stroke: item.color, width: item.points ? 1.2 : 1.6,
        dash: item.dash, points: { show: item.points, size: 5 }, spanGaps: false,
      }))],
    }, [latest.current.xs, ...latest.current.series.map((item) => item.values)], node)
    plot.current = instance
    const observer = new ResizeObserver(() => instance.setSize({ width: Math.max(1, node.clientWidth), height: 300 }))
    observer.observe(node)
    return () => { observer.disconnect(); instance.destroy(); plot.current = null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, theme, align])

  useEffect(() => {
    plot.current?.setData([overlay.xs, ...overlay.series.map((item) => item.values)])
  }, [overlay])

  return <section className="chart-panel compare-panel" aria-label={l('Run comparison', '运行对比')}>
    <div className="compare-head">
      <div><div className="eyebrow">{l('CROSS-RUN OVERLAY', '跨运行叠加对比')}</div><h2>{l(`Comparing ${runs.length} runs`, `正在对比 ${runs.length} 条运行`)}</h2></div>
      <div className="compare-tools">
        <div className="metric-tabs" role="group" aria-label={l('Comparison axis', '对比坐标轴')}>
          <button type="button" aria-pressed={align === 'step'} onClick={() => setAlign('step')}>{l('Step', '步数')}</button>
          <button type="button" aria-pressed={align === 'epoch'} onClick={() => setAlign('epoch')}>{l('Epoch', '轮次')}</button>
        </div>
        <button type="button" className="button subtle" onClick={() => setRefresh((value) => value + 1)}>{l('Refresh', '刷新')}</button>
        {onOpenWorkspace && <button type="button" className="button subtle" aria-label={l('Open comparison workspace', '打开对比工作区')} onClick={onOpenWorkspace}>{l('Workspace', '对比工作区')}</button>}
        <button type="button" className="button subtle" aria-label={l('Exit comparison', '退出对比')} onClick={onExit}>{l('Exit', '退出')}</button>
      </div>
    </div>
    {issue && <div className="metric-note" role="alert">{issue}</div>}
    {loading && <div className="metric-note" role="status">{l('Loading comparison…', '正在加载对比…')}</div>}
    {overlay.series.length ? <div className="chart-wrap" aria-label={l('Comparison chart', '对比图表')} ref={target} />
      : <div className="chart-empty"><span>{loading ? l('Loading comparison…', '正在加载对比…') : l('No loss series in the selected runs', '所选运行中没有 loss 序列')}</span></div>}
    <table className="compare-table">
      <thead><tr><th>{l('RUN', '运行')}</th><th>{l('DEVICES', '设备')}</th><th>{l('STEPS', '步数')}</th><th>{l('DURATION', '耗时')}</th><th>{l('LATEST LOSS', '最新 LOSS')}</th><th>{l('BEST VAL LOSS', '最佳验证 LOSS')}</th><th>{l('BEST VAL ACC', '最佳验证准确率')}</th></tr></thead>
      <tbody>{runs.map((run) => {
        const snapshot = snapshots[run.id]
        const loss = latestLoss(snapshot)
        const valLoss = snapshot?.validation?.val_loss?.best
        const valAcc = snapshot?.validation?.val_accuracy?.best
        return <tr key={run.id}>
          <td><i style={{ background: colors[run.id] }} />{runName(run)}</td>
          <td>{devicesLabel(run.devices, run.config?.accelerator)}</td>
          <td>{run.last_step.toLocaleString()}</td>
          <td>{formatDuration(run.started_at, run.finished_at)}</td>
          <td>{loss == null ? '—' : loss.toFixed(3)}</td>
          <td>{valLoss?.value != null ? valLoss.value.toFixed(3) : '—'}</td>
          <td>{valAcc?.value != null ? `${(valAcc.value * 100).toFixed(1)}%` : '—'}</td>
        </tr>
      })}</tbody>
    </table>
  </section>
}
