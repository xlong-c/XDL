import { describe, expect, it } from 'vitest'
import { sparkValues } from './run_matrix'
import { buildOverlay } from './compare_panel'
import { runColor, RUN_PALETTE } from './run_colors'
import type { MetricTrend } from './api'

describe('sparkValues', () => {
  it('passes short series through', () => {
    expect(sparkValues([1, 2, 3])).toEqual([1, 2, 3])
    expect(sparkValues([])).toEqual([])
  })
  it('bucket-averages long series to the cap', () => {
    const values = Array.from({ length: 400 }, (_, i) => i)
    const out = sparkValues(values, 40)
    expect(out).toHaveLength(40)
    expect(out[0]).toBeCloseTo(4.5, 5)
    expect(out[39]).toBeCloseTo(394.5, 5)
  })
})

const trend = (kind: MetricTrend['sample_kind'], name: string, points: [number, number, number][]): MetricTrend => ({
  sample_kind: kind, name, points: points.map(([global_step, epoch, value]) => ({ global_step, epoch, value })),
})

describe('buildOverlay', () => {
  const entries = [
    { id: 'a', name: 'run-a', color: '#f00', trends: [trend('train_step', 'train_loss', [[1, 0, 2], [2, 0, 1.5], [4, 1, 1]]), trend('validation_epoch', 'val_loss', [[2, 0, 1.8], [4, 1, 1.2]])] },
    { id: 'b', name: 'run-b', color: '#0ff', trends: [trend('train_step', 'train_loss', [[2, 0, 1.7], [3, 0, 1.4]])] },
  ]
  it('unions step keys and fills missing with null', () => {
    const { xs, series } = buildOverlay(entries, 'step')
    expect(xs).toEqual([1, 2, 3, 4])
    expect(series).toHaveLength(3)
    expect(series[0].values).toEqual([2, 1.5, null, 1])
    expect(series[1].values).toEqual([null, 1.8, null, 1.2])
    expect(series[2].values).toEqual([null, 1.7, 1.4, null])
    expect(series[1].points).toBe(true)
    expect(series[0].points).toBe(false)
  })
  it('aligns by epoch when asked', () => {
    const { xs, series } = buildOverlay(entries, 'epoch')
    expect(xs).toEqual([0, 1])
    expect(series[0].values).toEqual([1.5, 1])
  })
  it('skips runs without loss trends and keeps colors', () => {
    const { series } = buildOverlay([{ id: 'c', name: 'empty', color: '#0f0', trends: [] }], 'step')
    expect(series).toHaveLength(0)
    expect(buildOverlay(entries, 'step').series.every((item) => item.color === '#f00' || item.color === '#0ff')).toBe(true)
  })
})

describe('runColor', () => {
  it('wraps around the palette and tolerates negative indices', () => {
    expect(runColor(0, 'dark')).toBe(RUN_PALETTE.dark[0])
    expect(runColor(8, 'dark')).toBe(RUN_PALETTE.dark[0])
    expect(runColor(-1, 'light')).toBe(RUN_PALETTE.light[7])
  })
})