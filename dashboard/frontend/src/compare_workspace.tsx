import { useEffect, useMemo, useRef, useState } from 'preact/hooks'
import uPlot from 'uplot'
import 'uplot/dist/uPlot.min.css'
import { api, formatDuration, MetricPoint, MetricSnapshot, MetricTrend, Run, TbRunInfo, TbRunSnapshot, type RunHistoryFilter } from './api'
import { CHART_AXIS, CHART_FONT, runColor } from './run_colors'
import { seriesKey } from './run_metrics'
import { devicesLabel, filterRuns, recordIdLabel, runLabel, RunSourceBadge } from './run_archive'
import { RunHistoryControls, type useRunHistory } from './run_history'
import type { Theme } from './theme'
import { statusLabel, useI18n } from './i18n'
import { TbArtifactPanel } from './tb_artifact_panel'

export const WORKSPACE_LIMIT = 8
export type AxisKind = 'step' | 'epoch' | 'relative' | 'wall'

/** TB 式 debiased EMA: 首点不被零偏置拉低; null 跳过且不推进偏置计数. */
// 默认 tag: 优先 native 习惯名, 否则取前两个可用 tag (tfevents 的 train/loss 等).
export function defaultTagsFor(availableTags: string[]): string[] {
  const preferred = ['train_loss', 'val_loss'].filter((name) => availableTags.includes(name))
  if (preferred.length) return preferred
  const lossy = availableTags.filter((name) => name.includes('loss')).slice(0, 2)
  return lossy.length ? lossy : availableTags.slice(0, 2)
}

// Select visible 只选有记录或活着的 run, 避免失败空 run 灌满图例.
export const selectable = (run: Run): boolean =>
  (run.last_step ?? 0) > 0 || ['running', 'paused', 'pause_requested', 'queued', 'tfevents'].includes(run.status)

/** 首次进入 Compare 时预选最近 3 条有记录的成功 run, 避免空白首屏; 无可选成功 run 时退回最近活跃记录. */
export function defaultCompareSelection(runs: Run[], limit = WORKSPACE_LIMIT): string[] {
  const byNewest = (a: Run, b: Run) => (Date.parse(b.submitted_at) || 0) - (Date.parse(a.submitted_at) || 0)
  const recorded = runs.filter((run) => run.status === 'succeeded' && (run.last_step ?? 0) > 0).sort(byNewest)
  const fallback = runs.filter(selectable).sort(byNewest)
  return (recorded.length ? recorded : fallback).slice(0, Math.min(3, limit)).map((run) => run.id)
}

/** 只保留当前项目仍存在的 run, 去重并限制在 workspace 上限内. */
export function reconcileCompareSelection(runs: Run[], ids: string[], limit = WORKSPACE_LIMIT): string[] {
  const available = new Set(runs.map((run) => run.id))
  return [...new Set(ids)].filter((id) => available.has(id)).slice(0, limit)
}

// 同名 run 用短 id 消歧.
export function displayLabel(run: Run, counts: Map<string, number>): string {
  const name = runLabel(run)
  return (counts.get(name) ?? 0) > 1 ? `${name} · ${recordIdLabel(run.id).slice(0, 6)}` : name
}

export function emaSmooth(values: (number | null)[], weight: number): (number | null)[] {
  if (weight <= 0) return values
  let acc = 0
  let count = 0
  return values.map((value) => {
    if (value == null) return null
    acc = weight * acc + (1 - weight) * value
    count += 1
    return acc / (1 - Math.pow(weight, count))
  })
}

export function axisValue(point: MetricPoint, axis: AxisKind, startMs?: number): number | null {
  switch (axis) {
    case 'step': return point.global_step
    case 'epoch': return point.epoch
    case 'relative': return point.created_at && startMs != null ? (Date.parse(point.created_at) - startMs) / 1000 : null
    case 'wall': return point.created_at ? Date.parse(point.created_at) / 1000 : null
  }
}

/** TB 式正则过滤, 非法正则回退子串匹配. */
export function matchRuns(runs: Run[], query: string, status: string): Run[] {
  const needle = query.trim()
  let pattern: RegExp | null = null
  if (needle) {
    try { pattern = new RegExp(needle, 'i') } catch { pattern = null }
  }
  const lower = (pattern ? needle : needle.replace(/[\\^$.*+?()[\]{}|]/g, '')).toLowerCase()
  return runs.filter((run) =>
    (status === 'all' || run.status === status)
    && (!needle
      || (pattern ? pattern.test(runLabel(run)) || pattern.test(run.id)
        : runLabel(run).toLowerCase().includes(lower) || run.id.toLowerCase().includes(lower))))
}

export function buildCsv(xs: number[], series: { name: string; values: (number | null)[] }[], axis: AxisKind): string {
  const head = [axis, ...series.map((item) => item.name)].join(',')
  const rows = xs.map((x, index) => [x, ...series.map((item) => item.values[index] ?? '')].join(','))
  return [head, ...rows].join('\n')
}

/** 把 TB logdir 的 run 映射成 pseudo-Run: started_at 取最早 wall_time 供 relative 轴. */
export function tbToRuns(infos: TbRunInfo[], snaps: Record<string, TbRunSnapshot>, dir: string): Run[] {
  return infos.map((info) => {
    const points = (snaps[info.name]?.trends ?? []).flatMap((trend) => trend.points)
    const walls = points.map((point) => point.created_at).filter((value): value is string => !!value).map(Date.parse)
    const steps = points.map((point) => point.global_step)
    const start = walls.length ? new Date(Math.min(...walls)).toISOString() : undefined
    const epoch = new Date(0).toISOString()
    return {
      id: `tb:${dir}:${info.name}`,
      template_id: 'tfevents',
      status: 'tfevents',
      submitted_at: start ?? epoch,
      updated_at: start ?? epoch,
      started_at: start,
      devices: [],
      launcher: 'tfevents',
      last_step: steps.length ? Math.max(...steps) : 0,
      last_epoch: 0,
      output_dir: `${dir}/${info.name}`,
      config: { name: info.name },
    }
  })
}

function pickTrend(trends: MetricTrend[], name: string): MetricTrend | undefined {
  for (const kind of ['train_step', 'validation_epoch', 'train_epoch', 'legacy']) {
    const found = trends.find((trend) => trend.name === name && trend.sample_kind === kind)
    if (found) return found
  }
  return undefined
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: 'text/csv' }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = name
  anchor.click()
  URL.revokeObjectURL(url)
}

function WorkspaceChart({ tag, entries, axis, smoothing, logY, theme, labelOf }: {
  tag: string
  entries: { run: Run; color: string; trend?: MetricTrend; startMs?: number }[]
  labelOf: (run: Run) => string
  axis: AxisKind
  smoothing: number
  logY: boolean
  theme: Theme
}) {
  const { l, language } = useI18n()
  const target = useRef<HTMLDivElement>(null)
  const plot = useRef<uPlot | null>(null)
  const [cursorIndex, setCursorIndex] = useState<number | null>(null)
  const [hiddenRuns, setHiddenRuns] = useState<Set<string>>(() => new Set())
  const data = useMemo(() => {
    const keyed = entries.map((entry) => {
      const points = entry.trend?.points ?? []
      const pairs = points.map((point) => [axisValue(point, axis, entry.startMs), point.value] as const)
        .filter((pair): pair is readonly [number, number | null] => pair[0] != null)
      return { entry, pairs }
    })
    const xs = [...new Set(keyed.flatMap((item) => item.pairs.map((pair) => pair[0])))].sort((a, b) => a - b)
    const series = keyed.flatMap(({ entry, pairs }) => {
      const byX = new Map(pairs)
      const raw = xs.map((x) => {
        const value = byX.get(x) ?? null
        return logY && value != null && value <= 0 ? null : value
      })
      const smooth = emaSmooth(raw, smoothing)
      const dots = raw.filter((value) => value != null).length <= 60
      const main = { runId: entry.run.id, raw: false, name: labelOf(entry.run), color: entry.color, width: 1.8, dots, values: smooth }
      return smoothing > 0
        ? [{ ...main, raw: true, color: entry.color + '66', width: 1, values: raw }, main]
        : [main]
    })
    return { xs, series }
  }, [entries, axis, smoothing, logY])
  const lastValues = useMemo(() => entries.map(({ trend }) => {
    const points = trend?.points ?? []
    for (let index = points.length - 1; index >= 0; index--) {
      if (points[index].value != null) return points[index].value
    }
    return null
  }), [entries])
  const latest = useRef(data)
  latest.current = data
  const signature = JSON.stringify(data.series.map((item) => [item.runId, item.name, item.color, item.width, item.dots]))

  useEffect(() => {
    const node = target.current
    if (!node) return
    const instance = new uPlot({
      width: Math.max(1, node.clientWidth), height: 240,
      legend: { show: false },
      hooks: { setCursor: [(chart) => setCursorIndex(chart.cursor.idx ?? null)] },
      scales: { x: { time: axis === 'wall' }, y: logY ? { distr: 3, log: 10 } : {} },
      axes: [
        { stroke: CHART_AXIS[theme].stroke, grid: { stroke: CHART_AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT },
        { scale: 'y', label: tag, size: 52, labelSize: 16, stroke: CHART_AXIS[theme].stroke, grid: { stroke: CHART_AXIS[theme].grid }, font: CHART_FONT, labelFont: CHART_FONT },
      ],
      series: [{ label: axis }, ...latest.current.series.map((item): uPlot.Series => ({
        label: item.name, scale: 'y', stroke: item.color, width: item.width, spanGaps: true, points: { show: item.dots, size: 5 },
      }))],
    }, [latest.current.xs, ...latest.current.series.map((item) => item.values)], node)
    setCursorIndex(null)
    plot.current = instance
    const observer = new ResizeObserver(() => instance.setSize({ width: Math.max(1, node.clientWidth), height: 240 }))
    observer.observe(node)
    return () => { observer.disconnect(); instance.destroy(); plot.current = null }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, theme, axis, logY, tag])

  useEffect(() => {
    plot.current?.setData([data.xs, ...data.series.map((item) => item.values)])
  }, [data])

  useEffect(() => {
    const instance = plot.current
    if (!instance) return
    instance.batch(() => {
      data.series.forEach((item, index) => {
        const show = !hiddenRuns.has(item.runId)
        if (instance.series[index + 1].show !== show) instance.setSeries(index + 1, { show })
      })
    })
  }, [hiddenRuns, data, theme, signature, axis, logY, tag])

  const toggleRun = (id: string) => setHiddenRuns((previous) => {
    const next = new Set(previous)
    if (next.has(id)) next.delete(id)
    else next.add(id)
    return next
  })
  const hoveredX = cursorIndex == null ? undefined : data.xs[cursorIndex]
  const formatValue = (value: number | null | undefined) => value == null ? '—' : value.toFixed(4)
  const exportCsv = () => {
    const smoothSeries = data.series.filter((item) => !item.raw)
    download(`${tag}-${axis}.csv`, buildCsv(data.xs, smoothSeries, axis))
  }
  const axisName = (value: AxisKind): string => value === 'step' ? l('step', '步数')
    : value === 'epoch' ? l('epoch', '轮次')
      : value === 'relative' ? l('relative (s)', '相对时间 (s)')
        : l('wall time', '挂钟时间')
  return <div className="console-box cw-chart">
    <div className="box-title"><span>{tag}</span><button type="button" className="cw-csv" onClick={exportCsv} aria-label={l(`Download ${tag} CSV`, `下载 ${tag} CSV`)}>CSV</button></div>
    <div className="chart-wrap" aria-label={l(`${tag} comparison chart`, `${tag} 对比图`)} ref={target}>
      {!data.xs.length && <div className="chart-empty"><span>{l(`No ${tag} samples in the selected runs for this axis`, `所选运行在此坐标轴下没有 ${tag} 采样`)}</span></div>}
    </div>
    <div className="cw-legend-caption">{hoveredX == null ? l('Latest raw', '最新原始值') : axis === 'wall'
      ? new Date(hoveredX * 1000).toLocaleString(language === 'zh' ? 'zh-CN' : 'en-US')
      : `${axisName(axis)} ${Number(hoveredX.toFixed(2))}${axis === 'relative' ? ' s' : ''}`}</div>
    <div className="cw-legend">{entries.map((entry, index) => {
      const base = smoothing > 0 ? index * 2 : index
      const raw = hoveredX == null || cursorIndex == null ? lastValues[index] : data.series[base]?.values[cursorIndex]
      const smooth = hoveredX != null && cursorIndex != null && smoothing > 0 ? data.series[base + 1]?.values[cursorIndex] : null
      const label = labelOf(entry.run)
      return <button type="button" key={entry.run.id} aria-pressed={!hiddenRuns.has(entry.run.id)} onClick={() => toggleRun(entry.run.id)}>
        <i style={{ background: entry.color }} aria-hidden="true" /><span className="cw-legend-label" title={label}>{label}</span>
        <span className="cw-legend-values">{formatValue(raw)}{hoveredX != null && cursorIndex != null && smoothing > 0 && <small>EMA {formatValue(smooth)}</small>}</span>
      </button>
    })}</div>
  </div>
}

export function CompareWorkspace({ runs, selectedIds, onSelectedChange, theme, onNotice, projectId, history, onFilterHistory }: {
  runs: Run[]
  selectedIds: string[]
  onSelectedChange: (ids: string[]) => void
  theme: Theme
  onNotice: (message: string) => void
  projectId?: string
  history?: ReturnType<typeof useRunHistory>
  onFilterHistory?: (filter: RunHistoryFilter) => void
}) {
  const { l, language } = useI18n()
  const [tbSelected, setTbSelected] = useState<string[]>([])
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('all')
  const [tags, setTags] = useState<string[] | null>(null)
  const [smoothing, setSmoothing] = useState(0.6)
  const [axis, setAxis] = useState<AxisKind>('step')
  const [logY, setLogY] = useState(false)
  const [, setVersion] = useState(0)
  const [source, setSource] = useState<'native' | 'tfevents'>('native')
  const switchSource = (next: 'native' | 'tfevents') => {
    setSource(next)
    setTags(null)
    setQuery('')
    setStatus('all')
    onFilterHistory?.({ query: '', status: 'all', template: 'all' })
  }
  const [dirInput, setDirInput] = useState('')
  const [loadedDir, setLoadedDir] = useState('')
  const [tbInfos, setTbInfos] = useState<TbRunInfo[]>([])
  const [tbSnaps, setTbSnaps] = useState<Record<string, TbRunSnapshot>>({})
  const meta = useRef(new Map<string, MetricSnapshot>())
  const cache = useRef(new Map<string, MetricSnapshot>())
  const tbPseudoRuns = useMemo(() => tbToRuns(tbInfos, tbSnaps, loadedDir), [tbInfos, tbSnaps, loadedDir])
  const activeRuns = source === 'native' ? runs : tbPseudoRuns
  const nativeSelected = useMemo(() => reconcileCompareSelection(runs, selectedIds, WORKSPACE_LIMIT), [runs, selectedIds])
  const selected = source === 'native' ? nativeSelected : tbSelected
  const updateSelected = (update: string[] | ((current: string[]) => string[])) => {
    const next = typeof update === 'function' ? update(selected) : update
    const bounded = [...new Set(next)].slice(0, WORKSPACE_LIMIT)
    if (source === 'native') onSelectedChange(bounded)
    else setTbSelected(bounded)
  }
  // 同名 run (重试/失败多次) 用短 id 消歧, 避免列表/图例/表格无法区分.
  const nameCounts = new Map<string, number>()
  for (const run of activeRuns) {
    const name = runLabel(run)
    nameCounts.set(name, (nameCounts.get(name) ?? 0) + 1)
  }
  const label = (run: Run): string => run.source
    ? `[${run.source}] ${displayLabel(run, nameCounts).replace(/[,"\r\n]/g, ' ')}`
    : displayLabel(run, nameCounts)
  const overviewFor = (id: string, signal: AbortSignal, series?: string[]) => runs.find((run) => run.id === id)?.source
    ? api.peerMetrics(id, series ? { series } : {}, signal)
    : api.metrics(id, series ? { view: 'overview', series } : { view: 'overview' }, signal, projectId)
  const liveSelected = selected.filter((id) => activeRuns.some((run) => run.id === id))
  const selectedKey = liveSelected.join(',')
  const availableTags = useMemo(() => [...new Set(liveSelected.flatMap((id) => meta.current.get(id)?.available_series.map((item) => item.name) ?? []))].sort(), [liveSelected, selectedKey])
  const effectiveTags = tags ?? defaultTagsFor(availableTags)
  const tagsKey = effectiveTags.join(',')
  const metaKey = liveSelected.filter((id) => meta.current.has(id)).join(',')

  // 阶段 1: 默认 overview 快照, 学习每个 run 的 available_series.
  useEffect(() => {
    if (source !== 'native') return
    const controller = new AbortController()
    const refresh = () => {
      const refreshable = liveSelected.filter((id) => !meta.current.has(id) || activeRuns.find((run) => run.id === id)?.status === 'running')
      for (const id of refreshable) {
        void overviewFor(id, controller.signal).then((snapshot) => {
          if (controller.signal.aborted) return
          meta.current.set(id, snapshot)
          cache.current.forEach((_value, key) => { if (key.startsWith(`${id}|`)) cache.current.delete(key) })
          setVersion((value) => value + 1)
        }).catch(() => { /* A failed source must not delay the remaining records. */ })
      }
    }
    refresh()
    const timer = window.setInterval(refresh, 5_000)
    return () => { window.clearInterval(timer); controller.abort() }
    /* eslint-disable-next-line react-hooks/exhaustive-deps */
  }, [selectedKey, source])

  // 阶段 2: 按 kind:name 契约取所选 tag 的 trends, 缓存只补缺失.
  useEffect(() => {
    if (source !== 'native') return
    const controller = new AbortController()
    const missing = liveSelected.filter((id) => meta.current.has(id) && !cache.current.has(`${id}|${tagsKey}`))
    if (!missing.length || !effectiveTags.length) return
    for (const id of missing) {
      const keys = (meta.current.get(id)?.available_series ?? [])
        .filter((item) => effectiveTags.includes(item.name))
        .map(seriesKey)
      void overviewFor(id, controller.signal, keys).then((snapshot) => {
        if (controller.signal.aborted) return
        cache.current.set(`${id}|${tagsKey}`, snapshot)
        setVersion((value) => value + 1)
      }).catch(() => { /* A failed source must not delay the remaining records. */ })
    }
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedKey, tagsKey, metaKey])

  // tfevents 源: 一次 snapshot 带全 tag trends, 客户端按 tag 选, 换 tag 不重取.
  useEffect(() => {
    if (source !== 'tfevents' || !loadedDir) return
    const controller = new AbortController()
    const prefix = `tb:${loadedDir}:`
    const names = liveSelected.filter((id) => id.startsWith(prefix) && !meta.current.has(id)).map((id) => id.slice(prefix.length))
    if (!names.length) return
    api.tbSnapshot(loadedDir, names, [], controller.signal).then((response) => {
      if (controller.signal.aborted) return
      for (const snap of response.runs) {
        meta.current.set(`${prefix}${snap.name}`, {
          snapshot_event_id: 0, validation_configured: null, last_validation: null, validation: {},
          from_step: null, to_step: null, available_series: snap.available_series, metrics: [], trends: snap.trends,
        })
        setTbSnaps((current) => ({ ...current, [snap.name]: snap }))
      }
      setVersion((value) => value + 1)
    }).catch(() => undefined)
    return () => controller.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedKey, source, loadedDir, metaKey])

  const loadDir = async () => {
    try {
      const response = await api.tbRuns(dirInput.trim())
      meta.current.clear()
      cache.current.clear()
      setTbInfos(response.runs)
      setLoadedDir(response.dir)
      setTbSnaps({})
      setTbSelected([])
      setVersion((value) => value + 1)
    } catch (error) {
      onNotice(error instanceof Error ? error.message : l('Unable to read the logdir', '无法读取 logdir'))
    }
  }

  const toggle = (id: string) => updateSelected((current) => {
    if (current.includes(id)) return current.filter((item) => item !== id)
    if (current.length >= WORKSPACE_LIMIT) {
      onNotice(l(`Comparison workspace supports up to ${WORKSPACE_LIMIT} runs`, `对比工作区最多支持 ${WORKSPACE_LIMIT} 条运行`))
      return current
    }
    return [...current, id]
  })
  const visible = source === 'native' && history ? filterRuns(activeRuns, status, 'all', query) : matchRuns(activeRuns, query, status)
  const charts = useRef<HTMLDivElement>(null)
  const statuses = [...new Set([...activeRuns.map((run) => run.status), ...(status === 'all' ? [] : [status])])].sort()
  const snapshotFor = (id: string) => (source === 'native' ? cache.current.get(`${id}|${tagsKey}`) : meta.current.get(id))
  const entriesFor = (tag: string) => liveSelected.map((id, index) => {
    const run = activeRuns.find((item) => item.id === id)!
    const snapshot = snapshotFor(id)
    return { run, color: runColor(index, theme), trend: pickTrend(snapshot?.trends ?? [], tag), startMs: run.started_at ? Date.parse(run.started_at) : undefined }
  })

  return <section className="compare-workspace" aria-label={l('Experiment comparison', '实验对比')}>
    <aside className="cw-rail">
      <div className="window-seg cw-source" role="group" aria-label={l('Record source', '记录来源')}>
        <button type="button" aria-pressed={source === 'native'} onClick={() => switchSource('native')}>native</button>
        <button type="button" aria-pressed={source === 'tfevents'} onClick={() => switchSource('tfevents')}>tfevents</button>
      </div>
      {source === 'tfevents' && <div className="cw-dir">
        <input value={dirInput} onInput={(event) => setDirInput((event.target as HTMLInputElement).value)} placeholder="/path/to/tb/logdir" aria-label={l('TensorBoard logdir', 'TensorBoard 日志目录')} />
        <button type="button" className="button subtle" onClick={loadDir}>{l('Load', '加载')}</button>
      </div>}
      <div className="eyebrow">{l('RUNS', '运行')} · {selected.length}/{WORKSPACE_LIMIT}</div>
      <input className="cw-search" value={query} onInput={(event) => {
        const next = event.currentTarget.value
        setQuery(next)
        if (source === 'native') onFilterHistory?.({ query: next, status, template: 'all' })
      }} placeholder={source === 'native' && history ? l('run name or id', '运行名称或 ID') : l('regex or name, e.g. resnet.*', '正则或名称，例如 resnet.*')} aria-label={l('Filter runs', '筛选运行')} />
      <select className="cw-status" value={status} onChange={(event) => {
        const next = event.currentTarget.value
        setStatus(next)
        if (source === 'native') onFilterHistory?.({ query, status: next, template: 'all' })
      }} aria-label={l('Filter status', '按状态筛选')}><option value="all">{l('all statuses', '全部状态')}</option>{statuses.map((item) => <option key={item} value={item}>{statusLabel(item, language)}</option>)}</select>
      {source === 'tfevents' && !loadedDir && <div className="console-empty">{l('Load a TensorBoard logdir inside the configured tb_roots.', '加载 tb_roots 允许范围内的 TensorBoard 日志目录。')}</div>}
      <div className="cw-list" onKeyDown={(event) => {
        if (event.key !== 'Enter' || event.isComposing || !selected.length) return
        event.preventDefault()
        charts.current?.focus()
      }}>{visible.map((run) => {
        const index = selected.indexOf(run.id)
        return <label className="cw-item" key={run.id}>
          <input type="checkbox" checked={index >= 0} onChange={() => toggle(run.id)} aria-label={l(`Select ${label(run)}`, `选择 ${label(run)}`)} />
          <i style={{ background: index >= 0 ? runColor(index, theme) : 'var(--line)' }} />
          <span className="cw-name">{displayLabel(run, nameCounts)}</span><RunSourceBadge run={run} />
          <small>{statusLabel(run.status, language)}</small>
        </label>
      })}</div>
      {source === 'native' && history && <RunHistoryControls history={history} />}
      <div className="cw-rail-actions">
        <button type="button" className="button subtle" onClick={() => updateSelected(visible.filter(selectable).slice(0, WORKSPACE_LIMIT).map((run) => run.id))}>{l('Select visible', '选择可见项')}</button>
        <button type="button" className="button subtle" onClick={() => updateSelected([])}>{l('Clear', '清空')}</button>
      </div>
      {source === 'tfevents' && loadedDir && <TbArtifactPanel key={loadedDir} dir={loadedDir}
        runs={tbInfos.filter((info) => liveSelected.includes(`tb:${loadedDir}:${info.name}`)).map((info) => info.name)} />}
    </aside>
    <div className="cw-main">
      <div className="cw-controls">
        <label className="cw-smooth">{l('smoothing', '平滑')} <input type="range" min={0} max={0.99} step={0.01} value={smoothing} onInput={(event) => setSmoothing(Number((event.target as HTMLInputElement).value))} aria-label={l('Smoothing weight', '平滑权重')} /><b>{smoothing.toFixed(2)}</b></label>
        <label className="cw-axis">{l('x-axis', 'x 轴')} <select value={axis} onChange={(event) => setAxis((event.target as HTMLSelectElement).value as AxisKind)} aria-label={l('Comparison axis', '对比坐标轴')}><option value="step">{l('step', '步数')}</option><option value="epoch">{l('epoch', '轮次')}</option><option value="relative">{l('relative (s)', '相对时间 (s)')}</option><option value="wall">{l('wall time', '挂钟时间')}</option></select></label>
        <label className="cw-log"><input type="checkbox" checked={logY} onChange={() => setLogY(!logY)} aria-label={l('Logarithmic y axis', '对数 y 轴')} /> {l('log y', '对数 y')}</label>
        <div className="cw-tags">{availableTags.map((tag) => <button key={tag} type="button" aria-pressed={effectiveTags.includes(tag)} onClick={() => setTags((current) => {
          const base = current ?? effectiveTags
          return base.includes(tag) ? base.filter((item) => item !== tag) : [...base, tag]
        })}>{tag}</button>)}</div>
      </div>
      {!selected.length && <div className="console-empty">{source === 'tfevents' && !loadedDir ? l('Load a logdir, then select runs to overlay.', '加载日志目录后选择运行进行叠加对比。') : l('Select runs on the left to overlay their recorded metrics. Read-only: nothing here writes to runs.', '在左侧选择运行以叠加对比已记录的指标。只读视图，不会写入任何运行状态。')}</div>}
      {selected.length > 0 && !effectiveTags.length && <div className="console-empty">{l('No scalar tags recorded in the selected runs yet.', '所选运行尚未记录任何标量 tag。')}</div>}
      <div className="cw-charts" ref={charts} tabIndex={-1} role="region" aria-label={l('Comparison charts', '对比图表')}>{effectiveTags.map((tag) => <WorkspaceChart key={tag} tag={tag} entries={entriesFor(tag)} axis={axis} smoothing={smoothing} logY={logY} theme={theme} labelOf={label} />)}</div>
      {selected.length > 0 && <table className="compare-table cw-table">
        <thead><tr><th>{l('RUN', '运行')}</th><th>{l('STATUS', '状态')}</th><th>{l('DEVICES', '设备')}</th><th>{l('STEPS', '步数')}</th><th>{l('DURATION', '耗时')}</th>{effectiveTags.map((tag) => <th key={tag}>{tag} · {l('LAST / BEST', '最新 / 最佳')}</th>)}</tr></thead>
        <tbody>{liveSelected.map((id, index) => {
          const run = activeRuns.find((item) => item.id === id)!
          const snapshot = snapshotFor(id)
          return <tr key={id}>
            <td><i style={{ background: runColor(index, theme) }} />{label(run)}</td>
            <td>{statusLabel(run.status, language)}</td>
            <td>{run.status === 'tfevents' ? '—' : devicesLabel(run.devices, run.config?.accelerator)}</td>
            <td>{run.last_step.toLocaleString()}</td>
            <td>{run.status === 'tfevents' ? '—' : formatDuration(run.started_at, run.finished_at)}</td>
            {effectiveTags.map((tag) => {
              const points = pickTrend(snapshot?.trends ?? [], tag)?.points ?? []
              const values = points.map((point) => point.value).filter((value): value is number => value != null)
              const last = values[values.length - 1]
              const best = values.length ? (/loss/.test(tag) ? Math.min(...values) : Math.max(...values)) : undefined
              return <td key={tag}>{last != null ? last.toFixed(4) : '—'} / {best != null ? best.toFixed(4) : '—'}</td>
            })}
          </tr>
        })}</tbody>
      </table>}
    </div>
  </section>
}
