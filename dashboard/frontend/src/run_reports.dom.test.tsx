// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import type { Artifact } from './api'
import { ReportGallery, reportArtifacts, reportFilename } from './run_reports'

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals() })

const report = (path: string, format: string, size = 128): Artifact => ({
  kind: 'report', path, created_at: '', size_bytes: size, url: `/api/runs/run1/report/${path}`,
  metadata: { format },
})

const markdown = report('reports/evaluation.md', 'markdown', 2048)
const json = report('reports/metrics.json', 'json', 512)

it('keeps only indexed Markdown and JSON report artifacts with a URL', () => {
  const artifacts: Artifact[] = [
    markdown, json,
    { kind: 'report', path: 'reports/missing-url.md', created_at: '', metadata: { format: 'markdown' } },
    { kind: 'report', path: 'reports/raw.txt', created_at: '', url: '/x', metadata: { format: 'text' } },
    { kind: 'checkpoint', path: 'checkpoints/epoch_1', created_at: '' },
  ]
  expect(reportArtifacts(artifacts)).toEqual([markdown, json])
  expect(reportArtifacts([])).toEqual([])
  expect(reportFilename('reports/sub dir/evaluation.md')).toBe('evaluation.md')
  expect(reportFilename('plain')).toBe('plain')
})

it('lists reports, lazily loads the selected report and copies its path', async () => {
  const fetch = vi.fn(async (url: string) => {
    if (url.startsWith('/api/runs/run1/report/reports/evaluation.md')) {
      return Response.json({ path: 'reports/evaluation.md', format: 'markdown', content: '# Evaluation\n\naccuracy **0.9**', size_bytes: 25, modified_at: '2026-01-01T00:00:00Z' })
    }
    if (url.startsWith('/api/runs/run1/report/reports/metrics.json')) {
      return Response.json({ path: 'reports/metrics.json', format: 'json', content: '{"accuracy":0.9}', size_bytes: 17, modified_at: '2026-01-01T00:00:00Z' })
    }
    return new Response(null, { status: 404 })
  })
  vi.stubGlobal('fetch', fetch)
  const copyPath = vi.fn()
  const { container } = render(<ReportGallery runId="run1" reports={[markdown, json]} projectId="project A" revision={0} copyPath={copyPath} />)
  expect(screen.getByText('Reports')).toBeTruthy()
  expect(screen.getAllByRole('button')).toHaveLength(2)
  const markdownButton = screen.getByRole('button', { name: 'evaluation.md' })
  expect(markdownButton.getAttribute('aria-pressed')).toBe('false')
  fireEvent.click(markdownButton)
  expect(markdownButton.getAttribute('aria-pressed')).toBe('true')
  expect(await screen.findByRole('heading', { name: 'Evaluation' })).toBeTruthy()
  expect(container.querySelector('.report-markdown strong')?.textContent).toBe('0.9')
  expect(fetch.mock.calls[0][0]).toBe('/api/runs/run1/report/reports/evaluation.md?project_id=project+A')

  fireEvent.click(screen.getByRole('button', { name: 'Copy path for evaluation.md' }))
  expect(copyPath).toHaveBeenCalledWith('reports/evaluation.md')

  fireEvent.click(screen.getByRole('button', { name: 'metrics.json' }))
  expect(await screen.findByText('accuracy')).toBeTruthy()
  expect(screen.getByText('0.9')).toBeTruthy()
  expect(screen.queryByRole('heading', { name: 'Evaluation' })).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'metrics.json' }))
  await waitFor(() => expect(screen.queryByText('accuracy')).toBeNull())
  expect(fetch).toHaveBeenCalledTimes(2)
})

it('shows an empty state when no reports are indexed', () => {
  vi.stubGlobal('fetch', vi.fn())
  render(<ReportGallery runId="run1" reports={[]} revision={0} />)
  expect(screen.getByText('No reports found under reports/')).toBeTruthy()
  expect(fetch).not.toHaveBeenCalled()
})

it('shows a load error and retries with a fresh request', async () => {
  const fetch = vi.fn()
    .mockResolvedValueOnce(Response.json({ error: { code: 'report_too_large', message: 'report exceeds the 1 MiB read limit' } }, { status: 413 }))
    .mockResolvedValueOnce(Response.json({ path: 'reports/evaluation.md', format: 'markdown', content: 'Recovered', size_bytes: 9, modified_at: '' }))
  vi.stubGlobal('fetch', fetch)
  render(<ReportGallery runId="run1" reports={[markdown]} revision={0} />)
  fireEvent.click(screen.getByRole('button', { name: 'evaluation.md' }))
  expect(await screen.findByText(/report exceeds the 1 MiB read limit/)).toBeTruthy()
  expect(screen.getByRole('alert')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Reload' }))
  expect((await screen.findByText('Recovered')).textContent).toBe('Recovered')
  expect(fetch).toHaveBeenCalledTimes(2)
})

it('aborts a pending report request when another report is selected', async () => {
  let firstSignal: AbortSignal | undefined
  const fetch = vi.fn((url: string, init?: RequestInit) => {
    if (url.includes('evaluation.md')) {
      firstSignal = init?.signal ?? undefined
      return new Promise<Response>(() => undefined)
    }
    return Promise.resolve(Response.json({ path: 'reports/metrics.json', format: 'json', content: '{"ok":true}', size_bytes: 11, modified_at: '' }))
  })
  vi.stubGlobal('fetch', fetch)
  render(<ReportGallery runId="run1" reports={[markdown, json]} revision={0} />)
  fireEvent.click(screen.getByRole('button', { name: 'evaluation.md' }))
  expect(firstSignal).toBeDefined()
  expect(firstSignal?.aborted).toBe(false)
  fireEvent.click(screen.getByRole('button', { name: 'metrics.json' }))
  await waitFor(() => expect(firstSignal?.aborted).toBe(true))
  await screen.findByText('ok')
})
