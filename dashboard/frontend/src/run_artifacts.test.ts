import { expect, it } from 'vitest'
import type { Artifact } from './api'
import { comparableImages, imageArtifacts, imageCaption, imageURL } from './run_artifacts'

const image = (path: string, metadata?: Record<string, unknown>): Artifact => ({ kind: 'preview', path, url: `/api/artifact/${path}`, created_at: '', metadata })

it('compares only distinct files with the same explicit sample ID', () => {
  const active = image('step-1.png', { sample_id: 'sample-01', global_step: 1, epoch: 1 })
  const older = image('step-2.png', { sample_id: 'sample-01', global_step: 2 })
  const historical = image('old.png')
  expect(comparableImages(active, [active, older, historical, image('new.png', { sample_id: 'sample-02' })])).toEqual([older])
  expect(comparableImages(historical, [image('other-old.png')])).toEqual([])
  expect(imageCaption(historical)).toBe('Step unknown · epoch unknown')
  expect(imageCaption(active)).toBe('Step 1 · epoch 1')
  expect(imageURL(active, 27)).toBe('/api/artifact/step-1.png?retry=27')
  expect(imageArtifacts([active, { kind: 'checkpoint', path: 'epoch_1', created_at: '' }])).toEqual([active])
})

it('changes the image URL when an index refresh finds a new file version', () => {
  const before = image('old.png', { modified_at: '2026-11-26T05:39:52.001Z' })
  const after = image('old.png', { modified_at: '2026-11-26T05:39:52.002Z' })
  expect(imageURL(before, 0)).not.toBe(imageURL(after, 0))
  expect(imageURL(after, 42)).toContain('&retry=42')
})
