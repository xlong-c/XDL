import type { DashboardEvent, MetricPoint, MetricSample, MetricSeries, MetricSnapshot, MetricTrend, SampleKind } from './api'
import type { Language } from './i18n'

export const RECENT_STEPS = 2000
export const SERIES_LIMIT = 8
export const METRIC_EVENTS = {
  metrics: 'train_step',
  train_epoch_end: 'train_epoch',
  validation_epoch_end: 'validation_epoch',
} as const

export const seriesKey = (series: MetricSeries) => `${series.sample_kind}:${series.name}`

export function defaultSeries(series: MetricSeries[]): MetricSeries[] {
  return series.filter(({ sample_kind: kind, name }) =>
    (kind === 'train_step' && name === 'train_loss') ||
    (kind === 'validation_epoch' && name === 'val_loss') ||
    (kind === 'legacy' && (name === 'train_loss' || name === 'val_loss')),
  )
}

function compareCoordinate(a: Pick<MetricPoint, 'epoch' | 'global_step'>, b: Pick<MetricPoint, 'epoch' | 'global_step'>): number {
  return a.epoch - b.epoch || a.global_step - b.global_step
}

export function applyMetricEvent(runId: string, snapshot: MetricSnapshot, event: DashboardEvent): MetricSnapshot {
  if (runId !== event.run_id || event.id <= snapshot.snapshot_event_id) return snapshot
  const payload = event.payload
  if (event.type === 'run_state' && typeof payload.validation_configured === 'boolean') {
    return { ...snapshot, snapshot_event_id: event.id, validation_configured: payload.validation_configured }
  }
  const kind: SampleKind | undefined = METRIC_EVENTS[event.type as keyof typeof METRIC_EVENTS]
  if (!kind || snapshot.metrics.some((sample) => sample.source_event_id === event.id)) return snapshot
  const metrics: Record<string, number> = Object.fromEntries(
    Object.entries(payload.metrics ?? {}).filter((entry): entry is [string, number] => Number.isFinite(entry[1])),
  )
  const sample: MetricSample = {
    id: event.id,
    source_event_id: event.id,
    sample_kind: kind,
    created_at: event.created_at,
    epoch: Number(payload.epoch ?? 0),
    global_step: Number(payload.global_step ?? 0),
    metrics,
  }
  const to = Math.max(snapshot.to_step ?? 0, sample.global_step)
  const from = Math.max(Math.min(snapshot.from_step ?? sample.global_step, sample.global_step), to - RECENT_STEPS + 1)
  const samples = sample.global_step < from ? snapshot.metrics : [...snapshot.metrics, sample]
  const series = new Map(snapshot.available_series.map((item) => [seriesKey(item), item]))
  for (const name of Object.keys(metrics)) {
    const item = { sample_kind: kind, name }
    series.set(seriesKey(item), item)
  }
  const next: MetricSnapshot = {
    ...snapshot,
    snapshot_event_id: event.id,
    from_step: from,
    to_step: to,
    metrics: samples.filter((item) => item.global_step >= from),
    available_series: [...series.values()],
  }
  if (kind !== 'validation_epoch') return next
  const previous = snapshot.last_validation
  next.last_validation = previous && compareCoordinate(previous, sample) > 0 ? previous : sample
  next.validation = { ...snapshot.validation }
  for (const name of ['val_loss', 'val_accuracy']) {
    const value = metrics[name]
    if (value === undefined) continue
    const point = { epoch: sample.epoch, global_step: sample.global_step, value }
    const prior = snapshot.validation[name]
    const comparison = prior?.best.value == null ? 1 : (prior.best.value - value) * (name === 'val_loss' ? 1 : -1)
    const best = !prior || comparison > 0 || (comparison === 0 && compareCoordinate(point, prior.best) < 0)
    const latest = !prior || compareCoordinate(point, prior.latest) >= 0
    next.validation[name] = {
      best: best ? point : prior.best,
      latest: latest ? point : prior.latest,
      best_kind: best ? kind : prior.best_kind,
      latest_kind: latest ? kind : prior.latest_kind,
    }
  }
  return next
}

export function applyMetricEvents(runId: string, snapshot: MetricSnapshot, events: DashboardEvent[]): MetricSnapshot {
  return [...events].sort((a, b) => a.id - b.id).reduce((current, event) => applyMetricEvent(runId, current, event), snapshot)
}

export function metricTrends(samples: MetricSample[], series: MetricSeries[]): MetricTrend[] {
  return series.map((item) => ({
    ...item,
    points: samples.filter((sample) => sample.sample_kind === item.sample_kind).map((sample) => ({
      global_step: sample.global_step,
      epoch: sample.epoch,
      value: Number.isFinite(sample.metrics[item.name]) ? sample.metrics[item.name] : null,
    })),
  }))
}

export function validationStatus(snapshot: MetricSnapshot, language: Language = 'en'): string {
  if (language === 'zh') {
    if (snapshot.last_validation?.sample_kind === 'legacy') return '历史验证 · 配置未知'
    if (snapshot.last_validation) return Object.keys(snapshot.last_validation.metrics).length
      ? '已记录验证结果' : '验证已完成，但没有标量指标'
    if (snapshot.validation_configured === false) return '未配置验证'
    if (snapshot.validation_configured === true) return '等待首次验证'
    return '验证配置未知'
  }
  if (snapshot.last_validation?.sample_kind === 'legacy') return 'Historical validation · configuration unknown'
  if (snapshot.last_validation) return Object.keys(snapshot.last_validation.metrics).length
    ? 'Validation recorded' : 'Validation completed without scalar metrics'
  if (snapshot.validation_configured === false) return 'Validation not configured'
  if (snapshot.validation_configured === true) return 'Waiting for first validation'
  return 'Validation configuration unknown'
}
