import { describe, expect, it } from 'vitest'
import { filterRuns, sortRuns } from './run_archive'
import { formatRate, pathFor } from './host_signals'
import type { Run } from './api'

const run = (id: string, over: Partial<Run> = {}): Run => ({
  id, template_id: 'fixture', status: 'succeeded', submitted_at: '2026-11-26T00:00:00Z',
  updated_at: '2026-11-26T01:00:00Z', devices: [], launcher: 'none', last_step: 10, last_epoch: 1,
  output_dir: 'runs/' + id, config: { name: id }, ...over,
})

describe('filterRuns', () => {
  const runs = [run('alpha'), run('beta', { status: 'running', template_id: 'other' }), run('gamma-3', { status: 'failed' })]
  it('filters by status and template', () => {
    expect(filterRuns(runs, 'running', 'all', '').map((r) => r.id)).toEqual(['beta'])
    expect(filterRuns(runs, 'all', 'other', '').map((r) => r.id)).toEqual(['beta'])
  })
  it('searches name and id case-insensitively', () => {
    expect(filterRuns(runs, 'all', 'all', 'GAMMA').map((r) => r.id)).toEqual(['gamma-3'])
    expect(filterRuns(runs, 'all', 'all', 'bet').map((r) => r.id)).toEqual(['beta'])
  })
  it('combines filters and tolerates empty query', () => {
    expect(filterRuns(runs, 'succeeded', 'fixture', '  ')).toHaveLength(1)
    expect(filterRuns(runs, 'failed', 'other', '')).toHaveLength(0)
  })
})

describe('sortRuns', () => {
  const runs = [run('b', { last_step: 30 }), run('a', { last_step: 10 }), run('c', { last_step: 20 })]
  it('sorts numerically by step both directions', () => {
    expect(sortRuns(runs, { key: 'step', dir: 1 }).map((r) => r.last_step)).toEqual([10, 20, 30])
    expect(sortRuns(runs, { key: 'step', dir: -1 }).map((r) => r.last_step)).toEqual([30, 20, 10])
  })
  it('sorts by name without mutating input', () => {
    expect(sortRuns(runs, { key: 'name', dir: 1 }).map((r) => r.id)).toEqual(['a', 'b', 'c'])
    expect(runs.map((r) => r.id)).toEqual(['b', 'a', 'c'])
  })
})

describe('formatRate', () => {
  it('formats byte rates and rejects missing values', () => {
    expect(formatRate(1536)).toBe('1.5 KB/s')
    expect(formatRate(undefined)).toBe('—')
    expect(formatRate(Number.NaN)).toBe('—')
  })
})

describe('pathFor', () => {
  it('maps onto the given scale and clamps', () => {
    expect(pathFor([0, 100], 300, 80, 0, 100)).toBe('M0.0,80.0L300.0,0.0')
    expect(pathFor([200], 300, 80, 0, 100)).toBe('M150.0,0.0')
    expect(pathFor([], 300, 80, 0, 100)).toBe('')
  })
  it('survives a zero span', () => {
    expect(pathFor([5, 5], 300, 80, 5, 5)).toBe('M0.0,80.0L300.0,80.0')
  })
})