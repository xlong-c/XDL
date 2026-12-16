import { describe, expect, it } from 'vitest'
import { axisValue, buildCsv, defaultCompareSelection, defaultTagsFor, displayLabel, emaSmooth, matchRuns, reconcileCompareSelection, selectable, tbToRuns } from './compare_workspace'
import type { MetricPoint, Run } from './api'

const point = (over: Partial<MetricPoint> = {}): MetricPoint => ({ global_step: 10, epoch: 1, value: 0.5, ...over })
const run = (id: string, over: Partial<Run> = {}): Run => ({
  id, template_id: 'fixture', status: 'succeeded', submitted_at: '2026-11-26T00:00:00Z',
  updated_at: '2026-11-26T01:00:00Z', devices: [], launcher: 'none', last_step: 10, last_epoch: 1,
  output_dir: 'runs/' + id, config: { name: id }, ...over,
})

describe('emaSmooth', () => {
  it('passes through at weight 0 and keeps nulls', () => {
    expect(emaSmooth([1, null, 2], 0)).toEqual([1, null, 2])
    expect(emaSmooth([null, null], 0.9)).toEqual([null, null])
  })
  it('debiases so the first sample is not pulled toward zero', () => {
    const out = emaSmooth([2, 2, 2], 0.9)
    expect(out[0]).toBeCloseTo(2, 6)
    expect(out[2]).toBeCloseTo(2, 6)
  })
  it('lags a step change like tensorboard smoothing', () => {
    const out = emaSmooth([0, 0, 1, 1], 0.5)
    expect(out[2]!).toBeGreaterThan(0)
    expect(out[2]!).toBeLessThan(1)
    expect(out[3]!).toBeGreaterThan(out[2]!)
  })
})

describe('axisValue', () => {
  it('maps step and epoch directly', () => {
    expect(axisValue(point(), 'step')).toBe(10)
    expect(axisValue(point(), 'epoch')).toBe(1)
  })
  it('computes relative seconds and wall unix seconds', () => {
    const p = point({ created_at: '2026-11-26T00:00:10Z' })
    const start = Date.parse('2026-11-26T00:00:00Z')
    expect(axisValue(p, 'relative', start)).toBe(10)
    expect(axisValue(p, 'wall')).toBe(start / 1000 + 10)
  })
  it('returns null when time is missing', () => {
    expect(axisValue(point(), 'relative', 0)).toBeNull()
    expect(axisValue(point(), 'wall')).toBeNull()
  })
})

describe('matchRuns', () => {
  const runs = [run('resnet50-a'), run('resnet50-b', { status: 'running' }), run('vit-b16-c')]
  it('filters by regex like tensorboard', () => {
    expect(matchRuns(runs, 'resnet.*', 'all').map((r) => r.id)).toEqual(['resnet50-a', 'resnet50-b'])
    expect(matchRuns(runs, '^vit', 'all').map((r) => r.id)).toEqual(['vit-b16-c'])
  })
  it('falls back to substring on invalid regex', () => {
    expect(matchRuns(runs, 'resnet[', 'all').map((r) => r.id)).toEqual(['resnet50-a', 'resnet50-b'])
  })
  it('combines status filter and empty query', () => {
    expect(matchRuns(runs, '', 'running').map((r) => r.id)).toEqual(['resnet50-b'])
    expect(matchRuns(runs, '  ', 'all')).toHaveLength(3)
  })
})

describe('tbToRuns', () => {
  const infos = [{ name: 'run-a', tags: ['loss'], raw_count: 2, files: 1 }, { name: 'run-b', tags: [], raw_count: 0, files: 0 }]
  const snaps = {
    'run-a': {
      name: 'run-a',
      available_series: [{ sample_kind: 'legacy' as const, name: 'loss' }],
      trends: [{
        sample_kind: 'legacy' as const, name: 'loss',
        points: [
          { global_step: 4, epoch: 0, value: 1, created_at: '2026-11-26T00:00:04Z' },
          { global_step: 9, epoch: 0, value: 0.5, created_at: '2026-11-26T00:00:09Z' },
        ],
      }],
    },
  }
  it('maps pseudo runs with relative-axis start and max step', () => {
    const runs = tbToRuns(infos, snaps, '/tb')
    expect(runs[0].id).toBe('tb:/tb:run-a')
    expect(runs[0].status).toBe('tfevents')
    expect(runs[0].started_at).toBe('2026-11-26T00:00:04.000Z')
    expect(runs[0].last_step).toBe(9)
    expect(runs[0].config?.name).toBe('run-a')
  })
  it('leaves runs without samples start-less', () => {
    const runs = tbToRuns(infos, snaps, '/tb')
    expect(runs[1].started_at).toBeUndefined()
    expect(runs[1].last_step).toBe(0)
  })
})

describe('buildCsv', () => {
  it('emits header and rows with empty cells for nulls', () => {
    const csv = buildCsv([1, 2], [{ name: 'a', values: [0.5, null] }, { name: 'b', values: [1, 2] }], 'step')
    expect(csv).toBe('step,a,b\n1,0.5,1\n2,,2')
  })
})
describe('selectable', () => {
  it('skips dead runs without records but keeps live and recorded ones', () => {
    expect(selectable(run('dead', { status: 'failed', last_step: 0 }))).toBe(false)
    expect(selectable(run('ok', { status: 'succeeded', last_step: 10 }))).toBe(true)
    expect(selectable(run('live', { status: 'running', last_step: 0 }))).toBe(true)
    expect(selectable(run('queued', { status: 'queued', last_step: 0 }))).toBe(true)
    expect(selectable(run('tb', { status: 'tfevents', last_step: 0 }))).toBe(true)
  })
})

describe('defaultCompareSelection', () => {
  const runs = [
    run('old', { submitted_at: '2026-11-01T00:00:00Z', last_step: 50 }),
    run('failed-newest', { status: 'failed', submitted_at: '2026-12-04T00:00:00Z', last_step: 0 }),
    run('running-live', { status: 'running', submitted_at: '2026-12-03T00:00:00Z', last_step: 0 }),
    run('new-a', { submitted_at: '2026-12-02T00:00:00Z', last_step: 20 }),
    run('new-b', { submitted_at: '2026-12-01T00:00:00Z', last_step: 20 }),
    run('new-c', { submitted_at: '2026-11-30T00:00:00Z', last_step: 20 }),
  ]
  it('preselects the three newest succeeded runs with recorded steps', () => {
    expect(defaultCompareSelection(runs)).toEqual(['new-a', 'new-b', 'new-c'])
    expect(defaultCompareSelection(runs, 2)).toEqual(['new-a', 'new-b'])
  })
  it('falls back to selectable live runs and tolerates empty input', () => {
    expect(defaultCompareSelection([runs[1], runs[2]])).toEqual(['running-live'])
    expect(defaultCompareSelection([])).toEqual([])
  })
})

describe('reconcileCompareSelection', () => {
  it('keeps stored order, drops missing ids, deduplicates and enforces the limit', () => {
    const runs = [run('a'), run('b'), run('c')]
    expect(reconcileCompareSelection(runs, ['c', 'missing', 'a', 'c'], 2)).toEqual(['c', 'a'])
    expect(reconcileCompareSelection(runs, [])).toEqual([])
  })
})

describe('displayLabel', () => {
  it('appends short id only when names collide', () => {
    const a = run('aaaaaa1111', { config: { name: 'same' } })
    const b = run('bbbbbb2222', { config: { name: 'same' } })
    const solo = run('cccccc3333', { config: { name: 'solo' } })
    const counts = new Map([['same', 2], ['solo', 1]])
    expect(displayLabel(a, counts)).toBe('same · aaaaaa')
    expect(displayLabel(b, counts)).toBe('same · bbbbbb')
    expect(displayLabel(solo, counts)).toBe('solo')
  })
})

describe('defaultTagsFor', () => {
  it('prefers native names and falls back to first available tags', () => {
    expect(defaultTagsFor(['train_loss', 'val_loss', 'train_IoU'])).toEqual(['train_loss', 'val_loss'])
    expect(defaultTagsFor(['train/loss', 'val/loss', 'train/IoU'])).toEqual(['train/loss', 'val/loss'])
    expect(defaultTagsFor(['hparams/a', 'hparams/b', 'train/train_loss', 'val/val_loss'])).toEqual(['train/train_loss', 'val/val_loss'])
    expect(defaultTagsFor([])).toEqual([])
  })
})
