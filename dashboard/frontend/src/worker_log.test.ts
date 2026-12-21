import { describe, expect, it, vi } from 'vitest'
import type { DashboardEvent } from './api'
import { catchUpWorkerLogs, filterLogs, indexLogRows, LOG_WINDOW, logHighlights, logPattern, logRow, workerLogURL } from './worker_log'

function event(id: number, message: string, stream = 'stdout'): DashboardEvent {
  return { id, run_id: 'run', type: 'log', created_at: '2026-12-18T00:00:00Z', reliable: false, payload: { message, stream } }
}

describe('worker log display', () => {
  it('classifies only by text and highlights literal Unicode case-insensitive matches', () => {
    const rows = [logRow(event(3, '\x1b[31mValueError\x1b[0m: ÉCHEC [GPU]')), logRow(event(2, 'UserWarning: GPU')),
      logRow(event(1, 'progress from stderr', 'stderr'))]
    expect(rows.map((row) => row.level)).toEqual(['error', 'warn', 'other'])
    expect(rows[2].stderr).toBe(true)
    expect(filterLogs(rows, 'error', logPattern('échec [gpu]')).map((row) => row.id)).toEqual([3])
    expect(logHighlights(rows[0].text, logPattern('échec [gpu]')!)).toEqual([
      { text: 'ValueError: ', match: false }, { text: 'ÉCHEC [GPU]', match: true },
    ])
    expect(logHighlights('a'.repeat(1000), logPattern('a')!).length).toBe(65)
    expect(logPattern(' ')).toBeUndefined()
  })

  it('finds a match deep in 100,000 event history entries and keeps a fixed pinned window as SSE appends', () => {
    const rows = Array.from({ length: 100_000 }, (_, index) => {
      const id = 100_000 - index
      return logRow(event(id, id === 17 ? 'ERROR step 17: 损失溢出' : `train step ${id}: loss 0.3932`))
    })
    const pages = Array.from({ length: 196 }, (_, i) => rows.slice(i * 512, (i + 1) * 512))
    const pattern = logPattern('损失溢出')
    const start = performance.now()
    const matches = indexLogRows(pages.map((page) => filterLogs(page, 'all', pattern)))
    const elapsed = performance.now() - start
    expect(matches.count).toBe(1)
    expect(matches.rowAt(0)?.id).toBe(17)
    // Budget with CI headroom; report local timing separately from browser E2E.
    expect(elapsed).toBeLessThan(150)
    const initial = indexLogRows(pages)
    const updated = indexLogRows([[logRow(event(100_001, 'live'))], ...pages])
    expect(updated.windowAt(0).at(-1)?.id).toBe(100_001)
    expect(updated.windowAt(0)).toHaveLength(LOG_WINDOW)
    expect(updated.windowAt(updated.offsetFor(1200))).toEqual(initial.windowAt(initial.offsetFor(1200)))
    expect(updated.offsetFor(0)).toBe(updated.count)
    expect(updated.rowAt(-1)).toBeUndefined()
  })
})

describe('worker log endpoints', () => {
  it('builds same-origin project-scoped URLs', () => {
    expect(workerLogURL('r/a', 'raw', 'p & q')).toBe('/api/runs/r%2Fa/logs/raw?project_id=p+%26+q')
    expect(workerLogURL('run', 'history', 'p', 700)).toBe('/api/runs/run/logs/history?project_id=p&before=700')
  })

  it('replays reconnect gaps up to the existing history without duplicates', async () => {
    const signal = new AbortController().signal
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(Response.json({ events: [event(10, 'a'), event(9, 'b')], next_before: 9 }))
      .mockResolvedValueOnce(Response.json({ events: [event(7, 'c'), event(5, 'current'), event(1, 'old')], next_before: 1 }))
    vi.stubGlobal('fetch', fetchMock)
    try {
      const pages = await catchUpWorkerLogs('run', 'project', 5, signal)
      expect(pages.map((page) => page.map((row) => row.id))).toEqual([[10, 9], [7]])
      expect(fetchMock.mock.calls).toEqual([
        ['/api/runs/run/logs/history?project_id=project', { signal }],
        ['/api/runs/run/logs/history?project_id=project&before=9', { signal }],
      ])
    } finally {
      vi.unstubAllGlobals()
    }
  })
})
