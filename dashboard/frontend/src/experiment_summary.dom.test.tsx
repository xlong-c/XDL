// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import type { Experiment } from './api'
import { ExperimentSummaryPanel, type ExperimentSummary } from './experiment_summary'

const experiment: Experiment = { id: 'exp1', project_id: 'project A', name: 'Baseline', purpose: '', notes: '', revision: 2, created_at: '', updated_at: '' }
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it('shows scoped metrics and a raw parameter change for the previous run', async () => {
  const summary: ExperimentSummary = { experiment_id: 'exp1', runs: [
    { run_id: 'first', submitted_at: '', revision: 1, metrics: { train_loss: { latest: 3, best: 2, direction: 'min' } }, parameters_available: true, parameter_diff: null },
    { run_id: 'second', submitted_at: '', revision: 2, metrics: { train_loss: { latest: 1.5, best: 1, direction: 'min' } }, previous_run_id: 'first', parameters_available: true, parameter_diff: [{ key: 'lr', previous: 0.1, current: 0.01 }] },
  ] }
  const fetch = vi.fn(async (_url: string) => Response.json(summary))
  vi.stubGlobal('fetch', fetch)
  render(<ExperimentSummaryPanel experiment={experiment} projectId={experiment.project_id} onOpenRun={vi.fn()} />)
  expect(await screen.findByText('0.01')).toBeTruthy()
  expect(screen.getByText('0.1')).toBeTruthy()
  expect(screen.getByText('1.5 / 1')).toBeTruthy()
  expect(screen.getByText('3 / 2')).toBeTruthy()
  expect(fetch.mock.calls[0][0]).toBe('/api/experiments/exp1/summary?project_id=project+A')
  fireEvent.change(screen.getByRole('combobox'), { target: { value: 'first' } })
  expect(screen.queryByText('0.01')).toBeNull()
  expect(screen.getByText('First run; no previous run.')).toBeTruthy()
})

it('renders an empty experiment safely', async () => {
  vi.stubGlobal('fetch', vi.fn(async () => Response.json({ experiment_id: 'exp1', runs: [] })))
  render(<ExperimentSummaryPanel experiment={experiment} projectId={experiment.project_id} onOpenRun={vi.fn()} />)
  expect(await screen.findByText('No runs for this experiment yet.')).toBeTruthy()
})
