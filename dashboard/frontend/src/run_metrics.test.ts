import { describe, expect, it } from 'vitest'
import type { DashboardEvent, MetricSnapshot } from './api'
import { applyMetricEvent, applyMetricEvents, defaultSeries, metricTrends, validationStatus } from './run_metrics'

const blank = (): MetricSnapshot => ({ snapshot_event_id: 0, validation_configured: null, last_validation: null, validation: {}, from_step: null, to_step: null, available_series: [], metrics: [], trends: [] })
const event = (id: number, type: string, global_step: number, epoch: number, metrics: Record<string, number> = {}, run_id = 'fixture'): DashboardEvent => ({ id, type, run_id, created_at: '', reliable: true, payload: { global_step, epoch, metrics } })

describe('run metric reconciliation', () => {
  it('keeps same-step granularity, orders buffered events and skips duplicates and old runs', () => {
    const batch = event(2, 'metrics', 32, 1, { train_loss: 1.2, train_lr: .01, train_aux: 3, train_acc: .9, train_time: 4 })
    const epoch = event(3, 'train_epoch_end', 32, 1, { train_loss: 1.45 })
    const val = event(4, 'validation_epoch_end', 32, 1, { val_loss: 1.6, val_accuracy: .55 })
    const result = applyMetricEvents('fixture', { ...blank(), snapshot_event_id: 1 }, [val, epoch, batch, val, event(5, 'metrics', 55, 1, {}, 'old')])
    expect(result.metrics.map((item) => item.sample_kind)).toEqual(['train_step', 'train_epoch', 'validation_epoch'])
    expect(metricTrends(result.metrics, result.available_series.filter((item) => ['train_loss', 'val_loss'].includes(item.name)))
      .map(({ points }) => points.map(({ value }) => value))).toEqual([[1.2], [1.45], [1.6]])
    expect(metricTrends(result.metrics, defaultSeries(result.available_series)).map((trend) => trend.points.map((point) => point.value))).toEqual([[1.2], [1.6]])
    expect(result.validation.val_accuracy.best.value).toBe(.55)
    expect(result.to_step).toBe(32)
  })

  it('preserves gaps, an old best, and the latest empty validation', () => {
    const result = applyMetricEvents('fixture', blank(), [
      event(1, 'metrics', 1, 1, { train_loss: 1.1 }),
      event(2, 'validation_epoch_end', 5, 2, { val_loss: .5, val_accuracy: .7 }),
      event(3, 'validation_epoch_end', 6, 1, { val_loss: .5, val_accuracy: .7 }),
      event(4, 'metrics', 2002, 9, { train_loss: Infinity, lr: .01 }),
      event(5, 'metrics', 2003, 9, { train_loss: 1 }),
      event(6, 'validation_epoch_end', 2003, 9),
    ])
    expect(result.from_step).toBe(4)
    expect(result.metrics.some((item) => item.global_step === 1)).toBe(false)
    expect(result.validation.val_loss.best.epoch).toBe(1)
    expect(result.validation.val_accuracy.latest.epoch).toBe(2)
    expect(validationStatus(result)).toBe('Validation completed without scalar metrics')
    expect(metricTrends(result.metrics, [{ sample_kind: 'train_step', name: 'train_loss' }])[0].points.map((point) => point.value)).toEqual([null, 1])
  })

  it('distinguishes unknown, absent and waiting configurations', () => {
    expect(validationStatus(blank())).toBe('Validation configuration unknown')
    for (const [configured, status] of [[true, 'Waiting for first validation'], [false, 'Validation not configured']] as const) {
      const result = applyMetricEvent('fixture', blank(), { ...event(1, 'run_state', 0, 0), payload: { state: 'running', validation_configured: configured } })
      expect(validationStatus(result)).toBe(status)
    }
  })
})
