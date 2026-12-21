import { describe, expect, it } from 'vitest'
import { EDIT_HISTORY_LIMIT, editHistory, reduceEditHistory } from './editor_history'
import { emptyState } from './serialization'

describe('workflow edit history', () => {
  const draftKey = 'project-a'
  const rename = (name: string) => ({ type: 'edit' as const, draftKey, update: (current: ReturnType<typeof emptyState>) => ({ ...current, name }) })
  const undo = { type: 'undo' as const, draftKey }
  const redo = { type: 'redo' as const, draftKey }

  it('retains exactly 100 steps across undo and redo', () => {
    let history = editHistory(draftKey, { ...emptyState(), name: '0' })
    for (let i = 1; i <= EDIT_HISTORY_LIMIT + 5; i++) history = reduceEditHistory(history, rename(String(i)))
    expect(history.past).toHaveLength(100)
    for (let i = 0; i < EDIT_HISTORY_LIMIT; i++) history = reduceEditHistory(history, undo)
    expect(history.present.name).toBe('5')
    expect(reduceEditHistory(history, undo)).toBe(history)
    expect(history.future).toHaveLength(100)
    for (let i = 0; i < EDIT_HISTORY_LIMIT; i++) history = reduceEditHistory(history, redo)
    expect(history.present.name).toBe('105')
    expect(reduceEditHistory(history, redo)).toBe(history)
  })

  it('keeps redo for no-ops but drops it after branching; ignores stale actions from another draft', () => {
    const base = editHistory(draftKey, emptyState())
    const undone = reduceEditHistory(reduceEditHistory(base, rename('new')), undo)
    expect(reduceEditHistory(undone, { type: 'edit', draftKey, update: (current) => current })).toBe(undone)
    expect(reduceEditHistory(undone, redo).present.name).toBe('new')
    const branched = reduceEditHistory(undone, rename('branched'))
    expect(branched.future).toEqual([])
    const switched = reduceEditHistory(branched, { type: 'reset', draftKey: 'project-b', state: base.present })
    expect(switched).toEqual(editHistory('project-b', base.present))
    expect(reduceEditHistory(switched, rename('stale'))).toBe(switched)
  })
})
