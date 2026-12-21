// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import { type Run } from './api'
import { ArtifactPanel } from './artifact_panel'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

it('confirms a scoped DELETE for exactly one checkpoint and immediately updates its list', async () => {
  const path = 'checkpoints/epoch 1'
  const run: Run = {
    id: 'run1', template_id: 'cpu-demo', status: 'succeeded', devices: [], launcher: 'python',
    submitted_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z',
    last_step: 1, last_epoch: 1, output_dir: '/out/demo',
  }
  const fetch = vi.fn(async (_url: string, init?: RequestInit) => init?.method === 'DELETE'
    ? Response.json({ deleted: true, disk_cleanup_complete: true })
    : Response.json({ artifacts: [{ kind: 'checkpoint', path, size_bytes: 772, created_at: run.submitted_at, delete_allowed: true }], total_size_bytes: 772, unknown_size_count: 0 }))
  vi.stubGlobal('fetch', fetch)
  const confirm = vi.fn().mockReturnValueOnce(false).mockReturnValueOnce(true)
  vi.stubGlobal('confirm', confirm)
  render(<ArtifactPanel run={run} revision={0} resuming={false} onResume={vi.fn()} projectId="project A" />)
  const remove = await screen.findByRole('button', { name: 'Delete checkpoint epoch 1' })
  fireEvent.click(remove)
  expect(fetch.mock.calls.filter(([, init]) => init?.method === 'DELETE')).toHaveLength(0)
  fireEvent.click(remove)
  await waitFor(() => expect(screen.queryByRole('button', { name: 'Delete checkpoint epoch 1' })).toBeNull())
  expect(confirm).toHaveBeenCalledTimes(2)
  expect(fetch.mock.calls.find(([, init]) => init?.method === 'DELETE')?.[0]).toBe('/api/runs/run1/artifact/checkpoints/epoch%201?project_id=project+A')
})
