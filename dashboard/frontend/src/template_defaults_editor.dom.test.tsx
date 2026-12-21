// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen } from '@testing-library/preact'
import { afterEach, expect, it, vi } from 'vitest'
import { type Template } from './api'
import { TemplateDefaultsEditor } from './template_defaults_editor'

const original: Template = {
  id: 'demo', label: 'Demo template', summary: '', version: 1, revision: 'first-revision',
  requires_gpu: false, fields: [], editable_defaults_yaml: 'trainer.max_epochs: 1\n',
}

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

it('previews without writing, then replaces its base revision after saving', async () => {
  const yaml = 'trainer.max_epochs: 5\n'
  const fetch = vi.fn(async (url: string, init?: RequestInit) => {
    if (url === '/api/templates') return Response.json({ templates: [original] })
    return Response.json({ template: { ...original, revision: init?.method === 'PUT' ? 'next-revision' : original.revision }, yaml })
  })
  vi.stubGlobal('fetch', fetch)
  render(<TemplateDefaultsEditor />)
  const editor = await screen.findByRole('textbox') as HTMLTextAreaElement
  fireEvent.input(editor, { target: { value: yaml } })
  fireEvent.click(screen.getByRole('button', { name: 'Validate and preview' }))
  expect(await screen.findByText('Validated defaults (no files written)')).toBeTruthy()
  expect(fetch.mock.calls[1][0]).toBe('/api/templates/demo/validate')
  expect(fetch.mock.calls[1][1]?.method).toBe('POST')
  expect(JSON.parse(String(fetch.mock.calls[1][1]?.body))).toEqual({ revision: original.revision, yaml })

  fireEvent.click(screen.getByRole('button', { name: 'Save defaults' }))
  expect(await screen.findByText('Saved and reloaded.')).toBeTruthy()
  expect(fetch.mock.calls[2][0]).toBe('/api/templates/demo')
  expect(fetch.mock.calls[2][1]?.method).toBe('PUT')
  fireEvent.input(editor, { target: { value: 'trainer.max_epochs: 6\n' } })
  fireEvent.click(screen.getByRole('button', { name: 'Validate and preview' }))
  expect(await screen.findByText('Validated defaults (no files written)')).toBeTruthy()
  expect(JSON.parse(String(fetch.mock.calls[3][1]?.body)).revision).toBe('next-revision')
})

it('preserves the draft on a conflict and requires an explicit reload', async () => {
  const yaml = 'trainer.max_epochs: 5\n'
  const fetch = vi.fn(async (url: string) => url === '/api/templates'
    ? Response.json({ templates: [original] })
    : Response.json({ error: { code: 'template_changed', message: 'stale' } }, { status: 409 }))
  vi.stubGlobal('fetch', fetch)
  render(<TemplateDefaultsEditor />)
  const editor = await screen.findByRole('textbox') as HTMLTextAreaElement
  fireEvent.input(editor, { target: { value: yaml } })
  const save = screen.getByRole('button', { name: 'Save defaults' }) as HTMLButtonElement
  fireEvent.click(save)
  expect(await screen.findByRole('alert')).toHaveProperty('textContent', 'The template changed on disk. Copy your draft if needed, then reload before editing again.')
  expect(editor.value).toBe(yaml)
  expect(save.disabled).toBe(true)
  fireEvent.click(screen.getByRole('button', { name: 'Reload and discard draft' }))
  expect(await screen.findByDisplayValue('trainer.max_epochs: 1')).toBeTruthy()
  expect(fetch.mock.calls).toHaveLength(3)
})
