import { describe, expect, it } from 'vitest'
import { workflowDraftKey, workflowScopeKey } from './project_scope'
import { DRAFT_STORAGE_KEY } from './workflow/serialization'

describe('project scoped workflow drafts', () => {
  it('keeps the legacy key only for the default project without an experiment', () => {
    expect(workflowDraftKey()).toBe(DRAFT_STORAGE_KEY)
    expect(workflowDraftKey({ projectId: 'default' })).toBe(DRAFT_STORAGE_KEY)
  })

  it('separates projects and experiments', () => {
    const a = workflowDraftKey({ projectId: 'proj-a', experimentId: 'exp-1' })
    const b = workflowDraftKey({ projectId: 'proj-b', experimentId: 'exp-1' })
    const sameProjectOtherExperiment = workflowDraftKey({ projectId: 'proj-a', experimentId: 'exp-2' })
    expect(a).not.toBe(b)
    expect(a).not.toBe(sameProjectOtherExperiment)
    expect(a).toContain('proj-a')
    expect(a).toContain('exp-1')
  })

  it('changes the editor scope key when switching project or experiment', () => {
    expect(workflowScopeKey({ projectId: 'proj-a', experimentId: 'exp-1' }))
      .not.toBe(workflowScopeKey({ projectId: 'proj-b', experimentId: 'exp-1' }))
    expect(workflowScopeKey({ projectId: 'proj-a', experimentId: 'exp-1' }))
      .not.toBe(workflowScopeKey({ projectId: 'proj-a', experimentId: 'exp-2' }))
  })
})