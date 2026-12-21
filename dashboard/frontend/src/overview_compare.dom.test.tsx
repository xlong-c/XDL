// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/preact'
import { useState } from 'preact/hooks'
import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, type MetricSnapshot, type Run } from './api'
import { CommandPalette, useCommandShortcut } from './command_palette'
import { CompareWorkspace } from './compare_workspace'
import { RunMatrix } from './run_matrix'

const runs: Run[] = ['Alpha', 'Bravo', 'Charlie'].map((name) => ({
  id: name.toLowerCase(), template_id: 'cpu-demo', status: 'running', devices: [], launcher: 'python',
  submitted_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z',
  last_step: 1, last_epoch: 0, output_dir: `/out/${name}`, config: { name },
}))

const snapshot: MetricSnapshot = {
  snapshot_event_id: 0, validation_configured: null, last_validation: null, validation: {},
  from_step: null, to_step: null, available_series: [], metrics: [], trends: [],
}

afterEach(() => { cleanup(); vi.restoreAllMocks() })

describe('Dashboard keyboard and selection', () => {
  it('moves between active run rows without hijacking the compare checkboxes', () => {
    vi.spyOn(api, 'metrics').mockResolvedValue(snapshot)
    const open = vi.fn()
    const compare = vi.fn()
    render(<RunMatrix runs={runs} theme="dark" compareIds={[]} onSelect={open} onToggleCompare={compare} />)
    const check = screen.getByRole('checkbox', { name: 'Compare Alpha' })
    check.focus()
    fireEvent.click(check)
    expect(compare).toHaveBeenCalledWith('alpha')
    fireEvent.keyDown(check, { key: 'j' })
    const bravo = screen.getByRole('button', { name: 'Bravo' })
    expect(document.activeElement).toBe(bravo)
    // Native buttons dispatch click on Enter; test the focused target's activation.
    fireEvent.click(bravo)
    expect(open).toHaveBeenCalledWith('bravo')
    fireEvent.keyDown(bravo, { key: 'k' })
    expect(document.activeElement).toBe(screen.getByRole('button', { name: 'Alpha' }))
  })

  it('selects three Compare runs and sends Enter to the chart region', () => {
    const metrics = vi.spyOn(api, 'metrics').mockResolvedValue(snapshot)
    const Compare = () => {
      const [ids, setIds] = useState<string[]>([])
      return <CompareWorkspace runs={runs} selectedIds={ids} onSelectedChange={setIds} theme="dark" onNotice={() => {}} projectId="demo" />
    }
    render(<Compare />)
    for (const run of runs) fireEvent.click(screen.getByRole('checkbox', { name: `Select ${run.config?.name}` }))
    const checkbox = screen.getByRole('checkbox', { name: 'Select Charlie' })
    expect((checkbox as HTMLInputElement).checked).toBe(true)
    fireEvent.keyDown(checkbox, { key: 'Enter' })
    const charts = screen.getByRole('region', { name: 'Comparison charts' })
    expect(document.activeElement).toBe(charts)
    const table = screen.getByRole('table')
    expect(within(table).getAllByRole('row')).toHaveLength(4)
    expect(metrics).toHaveBeenCalledWith('charlie', { view: 'overview' }, expect.any(AbortSignal), 'demo')
  })

  it('opens the palette only outside text editing, then finds and activates a command', () => {
    const compare = vi.fn()
    const TestPalette = () => {
      const [open, setOpen] = useState(false)
      useCommandShortcut(() => setOpen(true), open)
      return <><textarea aria-label="Draft" />{open && <CommandPalette commands={[
        { id: 'overview', label: 'Overview', action: vi.fn() }, { id: 'compare', label: 'Compare', action: compare },
      ]} onClose={() => setOpen(false)} />}</>
    }
    render(<TestPalette />)
    fireEvent.keyDown(screen.getByRole('textbox', { name: 'Draft' }), { key: 'k', ctrlKey: true })
    expect(screen.queryByRole('dialog')).toBeNull()
    fireEvent.keyDown(document.body, { key: 'k', metaKey: true })
    const input = screen.getByRole('searchbox')
    expect(document.activeElement).toBe(input)
    fireEvent.input(input, { target: { value: 'comp' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(compare).toHaveBeenCalledOnce()
    expect(screen.queryByRole('dialog')).toBeNull()
  })
})
