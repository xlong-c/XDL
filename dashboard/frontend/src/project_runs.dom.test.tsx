// @vitest-environment happy-dom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import { api, type Project, type Run } from './api'
import { LANGUAGE_STORAGE_KEY } from './i18n'
import { App } from './main'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  localStorage.clear()
})

it('does not apply an old project response after switching projects', async () => {
  const stamp = '2026-01-01T00:00:00Z'
  const projects: Project[] = ['Alpha', 'Bravo'].map((name) => ({
    id: name.toLowerCase(), name, project_root: `/project/${name}`, output_root: `/out/${name}`,
    created_at: stamp, updated_at: stamp, experiment_count: 0, run_count: 1,
  }))
  const run = (id: string): Run => ({
    id: id.toLowerCase().replaceAll(' ', '-'), template_id: 'cpu-demo', status: 'succeeded', devices: [], launcher: 'python',
    submitted_at: stamp, updated_at: stamp, last_step: 1, last_epoch: 0,
    output_dir: `/out/${id}`, config: { name: id },
  })
  let finishOld!: (response: { runs: Run[] }) => void
  const oldResponse = new Promise<{ runs: Run[] }>((resolve) => { finishOld = resolve })
  const runs = vi.spyOn(api, 'runs').mockImplementation((id) => id === 'alpha'
    ? oldResponse : Promise.resolve({ runs: [run('Bravo record')] }))
  vi.spyOn(api, 'projects').mockResolvedValue({ projects, default_project_id: 'alpha' })
  vi.spyOn(api, 'system').mockResolvedValue({ sample: {} })
  vi.spyOn(api, 'peerRuns').mockResolvedValue({ runs: [], unavailable: [] })
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ templates: [], experiments: [], entries: [], alerts: [] })))
  vi.stubGlobal('EventSource', class { addEventListener() {} close() {} })
  localStorage.setItem(LANGUAGE_STORAGE_KEY, 'en')

  render(<App />)
  await waitFor(() => expect(runs).toHaveBeenCalledWith('alpha', undefined, expect.any(AbortSignal)))
  const oldSignal = runs.mock.calls[0][2]!
  fireEvent.click(screen.getByTitle('/project/Alpha'))
  fireEvent.click(screen.getByTitle('/project/Bravo'))
  fireEvent.click(screen.getByRole('button', { name: /Run archive/ }))
  await screen.findByText('Bravo record')
  expect(oldSignal.aborted).toBe(true)

  // The mock deliberately resolves despite abort, simulating an already-delivered response.
  await act(async () => { finishOld({ runs: [run('Alpha record')] }); await oldResponse })
  expect(screen.queryByText('Alpha record')).toBeNull()
  expect(screen.getByText('Bravo record')).toBeTruthy()
})
