import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import { Activity } from 'lucide-preact'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { api } from './api'
import type { MetricPoint, MetricSeries, MetricSnapshot, MetricTrend, SampleKind } from './api'
import { defaultSeries, metricTrends, seriesKey, SERIES_LIMIT, validationStatus } from './run_metrics'
import { CHART_AXIS, CHART_FONT, RUN_PALETTE } from './run_colors'
import type { RunStreamState } from './run_stream'
import type { Theme } from './theme'
import { useI18n, type Language } from './i18n'

const KIND: Record<SampleKind, { en: string; zh: string }> = {
  train_step: { en: 'batch', zh: '批次' },
  train_epoch: { en: 'epoch mean', zh: 'epoch 均值' },
  validation_epoch: { en: 'validation', zh: '验证' },
  legacy: { en: 'historical', zh: '历史' },
}
const kindLabel = (kind: SampleKind, language: Language): string => KIND[kind][language]
const COLORS = RUN_PALETTE
const AXIS = CHART_AXIS
const numberFormat = new Intl.NumberFormat('en', { maximumSignificantDigits: 7 })

function scaleFor(name: string): string {
  return /(^|_)loss($|_)/.test(name) ? 'Loss'
    : /(^|_)(accuracy|acc)($|_)/.test(name) ? 'Accuracy'
    : /(^|_)lr($|_)/.test(name) ? 'LR' : name
}

export function RunMetricsPanel({ runId, snapshot, state, onRetry, theme, projectId }: {
  runId: string; snapshot: MetricSnapshot | null; state: RunStreamState; onRetry: () => void; theme: Theme; projectId?: string
}) {
  const { l, language } = useI18n()
  const [view, setView] = useState<'recent' | 'overview'>('recent')
  const [overview, setOverview] = useState<MetricSnapshot | null>(null)
  const [range, setRange] = useState<{ from: string; to: string }>({ from: '', to: '' })
  const [draft, setDraft] = useState(range)
  const [selected, setSelected] = useState<string[] | null>(null)
  const [issue, setIssue] = useState('')
  const [rangeIssue, setRangeIssue] = useState('')
  const [loading, setLoading] = useState(false)
  const [retry, setRetry] = useState(0)
  const live = useRef(snapshot)
  live.current = snapshot
  const overviewRevision = useRef(0)
  const overviewPending = useRef(false)
  const cursor = snapshot?.snapshot_event_id ?? 0
  const [refresh, setRefresh] = useState(0)

  // A long-run scan is throttled independently of the live chart and request lifetime.
  useEffect(() => {
    if (view !== 'overview' || state !== 'live') return
    const timer = window.setInterval(() => {
      if (!overviewPending.current && live.current && live.current.snapshot_event_id > overviewRevision.current) setRefresh((value) => value + 1)
    }, 1250)
    return () => window.clearInterval(timer)
  }, [view, state])

  useEffect(() => {
    if (view !== 'overview' || state !== 'live') return
    const controller = new AbortController()
    overviewPending.current = true
    setLoading(true)
    setIssue('')
    const watermark = live.current?.snapshot_event_id ?? 0
    api.metrics(runId, {
      view,
      from: range.from ? Number(range.from) : undefined,
      to: range.to ? Number(range.to) : undefined,
      series: selected ?? undefined,
    }, controller.signal, projectId).then((next) => {
      if (!controller.signal.aborted) {
        setOverview(next)
        overviewRevision.current = Math.max(watermark, next.snapshot_event_id)
      }
    }).catch((error: unknown) => {
      if (!controller.signal.aborted) setIssue(error instanceof Error ? error.message : 'Unable to load the full run')
    }).finally(() => {
      if (!controller.signal.aborted) { overviewPending.current = false; setLoading(false) }
    })
    return () => { controller.abort(); overviewPending.current = false }
  }, [runId, view, state, range, selected, refresh, retry])

  const choices = useMemo(() => [...new Map(
    [...(snapshot?.available_series ?? []), ...(overview?.available_series ?? [])].map((item) => [seriesKey(item), item]),
  ).values()].sort((a, b) => a.name.localeCompare(b.name) || a.sample_kind.localeCompare(b.sample_kind)), [snapshot?.available_series, overview?.available_series])
  const keys = selected ?? defaultSeries(choices).map(seriesKey)
  const series = choices.filter((item) => keys.includes(seriesKey(item)))
  const visible = view === 'recent' ? snapshot : overview
  const trends = view === 'recent' ? metricTrends(snapshot?.metrics ?? [], series)
    : series.flatMap((item) => overview?.trends.filter((trend) => seriesKey(item) === seriesKey(trend)) ?? [])
  const updateRange = (next: typeof draft) => {
    const isStep = (value: string) => value === '' || /^\d+$/.test(value) && Number.isSafeInteger(Number(value))
    if (!isStep(next.from) || !isStep(next.to) || (next.from !== '' && next.to !== '' && Number(next.from) > Number(next.to))) {
      setRangeIssue(l('Enter an ascending range of whole, non-negative steps.', '请输入递增的非负整数步数范围。'))
      return
    }
    setRangeIssue('')
    setRange(next)
  }

  return <section className="chart-panel run-metrics" aria-label={l('Training metrics', '训练指标')} data-event-id={cursor}>
    <div className="panel-head">
      <div><h2>{l('Training pulse', '训练趋势')}</h2><div className="metric-range" data-testid="metric-range">{visible?.to_step != null ? l(`Steps ${visible.from_step}–${visible.to_step}`, `步数 ${visible.from_step}–${visible.to_step}`) : l('Global training steps', '全局训练步数')}</div></div>
      <div className="metric-tabs" role="group" aria-label={l('History window', '历史窗口')}>
        <button type="button" aria-pressed={view === 'recent'} onClick={() => setView('recent')}>{l('Recent', '最近')}</button>
        <button type="button" aria-pressed={view === 'overview'} onClick={() => setView('overview')}>{l('Full run', '全程')}</button>
      </div>
    </div>
    {snapshot && <ValidationSummary snapshot={snapshot} />}
    {state === 'syncing' && <div className="metric-note" role="status">{l('Reconnecting to training…', '正在重新连接训练…')}</div>}
    {state === 'error' && <div className="metric-note" role="alert">{l('Unable to sync training metrics.', '无法同步训练指标。')} <button type="button" onClick={onRetry}>{l('Retry', '重试')}</button></div>}
    {view === 'overview' && <form className="metric-bounds" onSubmit={(event) => { event.preventDefault(); updateRange({ ...draft }) }}>
      <label>{l('From step', '起始步')} <input inputMode="numeric" value={draft.from} placeholder={l('First', '最早')} onInput={(event) => setDraft({ ...draft, from: event.currentTarget.value })} /></label>
      <label>{l('To step', '结束步')} <input inputMode="numeric" value={draft.to} placeholder={l('Latest', '最新')} onInput={(event) => setDraft({ ...draft, to: event.currentTarget.value })} /></label>
      <button type="submit">{l('Apply', '应用')}</button>
      <button type="button" onClick={() => { const next = { from: '', to: '' }; setDraft(next); updateRange(next) }}>{l('Reset', '重置')}</button>
    </form>}
    {(rangeIssue || (view === 'overview' && issue)) && <div className="metric-note" role="alert">{rangeIssue || issue} {issue && <button type="button" onClick={() => setRetry((value) => value + 1)}>{l('Retry', '重试')}</button>}</div>}
    {choices.length > 0 && <details className="metric-chooser">
      <summary>{l('Series', '序列')} <span>{keys.length}/{SERIES_LIMIT}</span></summary>
      <div>{choices.map((choice) => {
        const key = seriesKey(choice)
        const checked = keys.includes(key)
        return <label key={key}><input type="checkbox" checked={checked} disabled={!checked && keys.length >= SERIES_LIMIT} onChange={() => setSelected(checked ? keys.filter((item) => item !== key) : [...keys, key])} /> {choice.name} <small>{kindLabel(choice.sample_kind, language)}</small></label>
      })}</div>
    </details>}
    {trends.some((trend) => trend.points.some((point) => point.value !== null))
      ? <MetricChart key={view} trends={trends} theme={theme} language={language} from={visible?.from_step} to={visible?.to_step} onZoom={view === 'overview' ? (from, to) => {
        const next = { from: String(from), to: String(to) }
        setDraft(next)
        updateRange(next)
      } : undefined} />
      : <div className="chart-empty"><Activity size={22} /><span>{state === 'loading' || (view === 'overview' && loading) ? l('Loading metrics…', '正在加载指标…') : !keys.length && choices.length ? l('Choose a series to plot', '请选择要绘制的序列') : l('No data in this window', '此窗口内暂无数据')}</span></div>}
  </section>
}

function ValidationSummary({ snapshot }: { snapshot: MetricSnapshot }) {
  const { l, language } = useI18n()
  const last = snapshot.last_validation
  const other = Object.entries(last?.metrics ?? {}).filter(([name]) => name !== 'val_loss' && name !== 'val_accuracy')
  return <section className="validation-summary" aria-label={l('Validation summary', '验证摘要')}>
    <header><strong>{validationStatus(snapshot, language)}</strong>{last && <span>{l(`Epoch ${last.epoch} · step ${last.global_step}`, `第 ${last.epoch} 轮 · 步 ${last.global_step}`)}</span>}</header>
    {['val_loss', 'val_accuracy'].map((name) => {
      const values = snapshot.validation[name]
      if (!values) return null
      return <div className="validation-row" key={name} data-testid={name}>
        <strong>{name === 'val_loss' ? l('Loss', '损失') : l('Accuracy', '准确率')}</strong>
        <div><small>{l('Latest', '最新')}</small> <PointValue point={values.latest} kind={values.latest_kind} /></div>
        <div><small>{l('Best · full run', '最佳 · 全程')}</small> <PointValue point={values.best} kind={values.best_kind} /></div>
      </div>
    })}
    {other.length > 0 && <div className="validation-extra">{other.map(([name, value]) => <span key={name}>{name} <strong>{numberFormat.format(value)}</strong></span>)}</div>}
  </section>
}

function PointValue({ point, kind }: { point: MetricPoint; kind: SampleKind }) {
  const { l } = useI18n()
  return <span><b>{point.value == null ? '—' : numberFormat.format(point.value)}</b> <small>{l(`epoch ${point.epoch} · step ${point.global_step}`, `第 ${point.epoch} 轮 · 步 ${point.global_step}`)}{kind === 'legacy' ? l(' · historical', ' · 历史') : ''}</small></span>
}

function MetricChart({ trends, theme, language, from, to, onZoom }: { trends: MetricTrend[]; theme: Theme; language: Language; from?: number | null; to?: number | null; onZoom?: (from: number, to: number) => void }) {
  const target = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const userScale = useRef<{ min: number; max: number } | null>(null)
  const updateZoom = useRef(onZoom)
  updateZoom.current = onZoom
  const signature = JSON.stringify(trends.map(({ sample_kind, name }) => [sample_kind, name]))
  const plotted = useMemo(() => {
    const steps = [...new Set(trends.flatMap((trend) => trend.points.map((point) => point.global_step)))].sort((a, b) => a - b)
    const data: uPlot.AlignedData = [steps, ...trends.map((trend) => {
      const byStep = new Map(trend.points.map((point) => [point.global_step, point.value]))
      return steps.map((step) => byStep.get(step))
    })]
    return data
  }, [trends])
  const latestData = useRef(plotted)
  latestData.current = plotted

  useEffect(() => {
    const node = target.current
    if (!node) return
    const series: MetricSeries[] = (JSON.parse(signature) as [SampleKind, string][]).map(([sample_kind, name]) => ({ sample_kind, name }))
    const scales = [...new Set(series.map((item) => scaleFor(item.name)))]
    const instance = new uPlot({
      width: Math.max(1, node.clientWidth), height: 270,
      cursor: { drag: { x: true, y: false, setScale: true } },
      hooks: { setSelect: [(chart) => {
        if (chart.select.width < 16) return
        const left = Math.max(0, Math.ceil(chart.posToVal(chart.select.left, 'x')))
        const right = Math.floor(chart.posToVal(chart.select.left + chart.select.width, 'x'))
        if (left < right) {
          if (updateZoom.current) updateZoom.current(left, right)
          else userScale.current = { min: left, max: right }
        }
      }] },
      scales: { x: { time: false } },
      axes: [{ stroke: AXIS[theme].stroke, grid: { stroke: AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT }, ...scales.map((scale, index): uPlot.Axis => ({
        scale, label: scale, side: index === 0 ? 3 : 1, size: 49, labelSize: 16,
        stroke: AXIS[theme].stroke, grid: { show: index === 0, stroke: AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT,
      }))],
      series: [{ label: 'step' }, ...series.map((item, index): uPlot.Series => ({
        label: `${item.name} · ${kindLabel(item.sample_kind, language)}`, scale: scaleFor(item.name),
        stroke: COLORS[theme][index], width: 1.6,
        dash: item.sample_kind === 'train_epoch' || item.sample_kind === 'legacy' ? [6, 4] : undefined,
        points: { show: item.sample_kind !== 'train_step', size: 6 }, spanGaps: true,
      }))],
    }, latestData.current, node)
    plot.current = instance
    const observer = new ResizeObserver(() => instance.setSize({ width: Math.max(1, node.clientWidth), height: 270 }))
    observer.observe(node)
    return () => { observer.disconnect(); instance.destroy(); plot.current = null }
  }, [signature, theme, language])

  useEffect(() => {
    const instance = plot.current
    if (!instance) return
    instance.setData(plotted)
    const zoom = userScale.current
    if (zoom && from != null && to != null && zoom.max >= from && zoom.min <= to) {
      instance.setScale('x', zoom)
      return
    }
    userScale.current = null
    if (from != null && to != null && from < to) instance.setScale('x', { min: from, max: to })
  }, [plotted, from, to])
  return <div className="chart-wrap" aria-label={language === 'zh' ? '训练指标图表' : 'Training metric chart'} ref={target}
    onDblClick={() => { userScale.current = null }} />
}
