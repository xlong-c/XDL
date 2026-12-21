// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/preact'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, type MetricSnapshot, type Run } from './api'
import { CompareWorkspace } from './compare_workspace'
import { RunArchive } from './run_archive'

vi.mock('uplot', () => ({ default: class {
  series = Array.from({ length: 32 }, () => ({ show: true }))
  setData() {}
  setSize() {}
  setSeries() {}
  destroy() {}
  batch(run: () => void) { run() }
} }))

const local: Run = {
  id: 'same-id', template_id: 'demo', status: 'succeeded', devices: [], launcher: 'python',
  submitted_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z', finished_at: '2026-01-01T00:01:00Z',
  last_step: 1, last_epoch: 0, output_dir: '/out', workflow_id: 'frozen', config: { name: 'Local' },
}
const remote: Run = { ...local, id: 'peer/lab-a/same-id', source: 'lab-a', config: { name: 'Remote' } }
const series = { sample_kind: 'train_step', name: 'train_loss' } as const
const snapshot: MetricSnapshot = {
  snapshot_event_id: 0, validation_configured: null, last_validation: null, validation: {},
  from_step: null, to_step: null, available_series: [series], metrics: [],
  trends: [{ ...series, points: [{ global_step: 1, epoch: 0, value: 0.5 }] }],
}

afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('Read-only peer records', () => {
  it('marks archive peer records as read-only even if one carries workflow metadata', () => {
    const onOpen = vi.fn()
    const onRerun = vi.fn()
    render(<RunArchive runs={[local, remote]} onOpen={onOpen} onRerun={onRerun} />)
    const remoteRow = screen.getByText('Remote').closest('tr')!
    expect(within(remoteRow).getByText('lab-a')).toBeTruthy()
    expect(within(remoteRow).getByText('Read only')).toBeTruthy()
    expect(within(remoteRow).queryByRole('button')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Open Local' }))
    fireEvent.click(screen.getByRole('button', { name: 'Rerun Local' }))
    expect(onOpen).toHaveBeenCalledWith(local.id)
    expect(onRerun).toHaveBeenCalledWith(local.id)
  })

  it('separates local and peer metric requests, without waiting for the peer to render local data', async () => {
    const localMetrics = vi.spyOn(api, 'metrics').mockResolvedValue(snapshot)
    const peerMetrics = vi.spyOn(api, 'peerMetrics').mockImplementation(() => new Promise(() => {}))
    render(<CompareWorkspace runs={[local, remote]} selectedIds={[local.id, remote.id]} onSelectedChange={vi.fn()} theme="dark" onNotice={vi.fn()} projectId="local-project" />)
    expect(screen.getByText('lab-a')).toBeTruthy()
    expect(peerMetrics).toHaveBeenCalledWith(remote.id, {}, expect.any(AbortSignal))
    await waitFor(() => expect(localMetrics).toHaveBeenCalledWith(local.id, { view: 'overview', series: ['train_step:train_loss'] }, expect.any(AbortSignal), 'local-project'))
    expect(localMetrics.mock.calls.every(([id]) => id === local.id)).toBe(true)
    expect(await screen.findByText('0.5000 / 0.5000')).toBeTruthy()
  })

  it('uses the typed peer overview endpoint for filtered trends as well as discovery', async () => {
    const peerMetrics = vi.spyOn(api, 'peerMetrics').mockResolvedValue(snapshot)
    render(<CompareWorkspace runs={[remote]} selectedIds={[remote.id]} onSelectedChange={vi.fn()} theme="dark" onNotice={vi.fn()} projectId="local-project" />)
    await waitFor(() => expect(peerMetrics).toHaveBeenCalledWith(remote.id, { series: ['train_step:train_loss'] }, expect.any(AbortSignal)))
  })
})
