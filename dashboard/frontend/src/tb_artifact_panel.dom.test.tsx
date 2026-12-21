// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import { api } from './api'
import { CompareWorkspace } from './compare_workspace'

afterEach(() => { cleanup(); vi.restoreAllMocks() })

it('shows read-only preview artifacts for a selected tfevents run only', async () => {
  const dir = '/logs'
  vi.spyOn(api, 'tbRuns').mockResolvedValue({ dir, runs: [{ name: 'images-only', tags: [], raw_count: 0, files: 1 }] })
  vi.spyOn(api, 'tbSnapshot').mockResolvedValue({ dir, runs: [{ name: 'images-only', trends: [], available_series: [] }] })
  const images = vi.spyOn(api, 'tbImages').mockResolvedValue({
    truncated: true,
    artifacts: [{ kind: 'image', path: 'example.png', created_at: '', url: '/api/tb/image/token', metadata: { global_step: 3, width: 10, height: 20 } }],
  })
  render(<CompareWorkspace runs={[]} selectedIds={[]} onSelectedChange={vi.fn()} theme="dark" onNotice={vi.fn()} />)
  expect(screen.queryByRole('region', { name: 'TensorBoard artifacts' })).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: 'tfevents' }))
  fireEvent.input(screen.getByRole('textbox', { name: 'TensorBoard logdir' }), { target: { value: dir } })
  fireEvent.click(screen.getByRole('button', { name: 'Load' }))
  fireEvent.click(await screen.findByRole('checkbox', { name: 'Select images-only' }))
  const panel = screen.getByRole('region', { name: 'TensorBoard artifacts' })
  expect((await within(panel).findByRole('img', { name: 'example.png' })).getAttribute('src')).toBe('/api/tb/image/token')
  expect(within(panel).getByText('Step 3 · 10×20')).toBeTruthy()
  expect(within(panel).getByText('Showing a limited subset of image summaries.')).toBeTruthy()
  expect(within(panel).queryByRole('button', { name: /copy path/i })).toBeNull()
  expect(images).toHaveBeenCalledWith(dir, 'images-only', expect.any(AbortSignal))
  fireEvent.click(screen.getByRole('button', { name: 'native' }))
  expect(screen.queryByRole('region', { name: 'TensorBoard artifacts' })).toBeNull()
})
