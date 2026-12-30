// @vitest-environment happy-dom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/preact'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import catalog from '../../../xdl/workflow/node_catalog.json'
import { api } from './api'
import { workflowDraftKey } from './project_scope'
import type { NodeCatalog } from './workflow/catalog'
import { edge, node, state } from './workflow/fixtures'
import { serializeDraft } from './workflow/serialization'
import { WorkflowEditor } from './workflow_editor'

const noop = () => undefined
const makeNode = (id: string) => node(id, 'transform', 'torchvision.transforms:ToTensor')
const pipelineName = () => screen.getByRole<HTMLInputElement>('textbox', { name: 'Pipeline name' })
const undoButton = () => screen.getByRole<HTMLButtonElement>('button', { name: 'Undo' })

beforeEach(() => {
  vi.spyOn(api, 'workflowCatalog').mockResolvedValue({ catalog: catalog as unknown as NodeCatalog })
  vi.spyOn(api, 'workflowComponents').mockResolvedValue({ components: [] })
  vi.spyOn(api, 'workflows').mockResolvedValue({ workflows: [] })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  window.localStorage.clear()
})

describe('Workflow editor history', () => {
  it('loads component metadata in the active project scope', async () => {
    const components = vi.spyOn(api, 'workflowComponents')
    render(<WorkflowEditor scope={{ projectId: 'external-project' }} gpus={[]} onQueued={noop} onNotice={noop} />)
    await waitFor(() => expect(components).toHaveBeenCalledWith('external-project', expect.any(AbortSignal)))
  })

  it('undoes 20 drags and one layout step, then restores the current draft after a reload', async () => {
    const scope = { projectId: 'demo', experimentId: 'train', revision: 1 }
    const key = 'xdl.dashboard.workflow.v3.demo.train'
    expect(workflowDraftKey(scope)).toBe(key)
    const original = state(Array.from({ length: 20 }, (_, i) => makeNode(`node-${i}`)), Array.from({ length: 19 }, (_, i) =>
      edge(`edge-${i}`, [`node-${i}`, 'pipeline'], [`node-${i + 1}`, 'pipeline']),
    ))
    window.localStorage.setItem(key, serializeDraft(original))
    const editor = <WorkflowEditor scope={scope} gpus={[]} onQueued={noop} onNotice={noop} />
    const view = render(editor)
    await screen.findByDisplayValue(original.name)
    const canvas = view.container.querySelector<HTMLElement>('.workflow-canvas')!
    const nodes = [...canvas.querySelectorAll<HTMLElement>('.workflow-node')]
    expect(nodes).toHaveLength(20)
    const initialDraft = window.localStorage.getItem(key)
    expect(undoButton().disabled).toBe(true)

    for (const [i, article] of nodes.entries()) {
      const pointer = { pointerId: 1, button: 0, clientX: 60, clientY: 60 }
      fireEvent.pointerDown(article, pointer)
      fireEvent.pointerMove(canvas, { ...pointer, clientX: 70 })
      fireEvent.pointerMove(canvas, { ...pointer, clientX: 80 + i, clientY: 90 })
      expect(article.style.left).toBe(`${60 + i}px`)
      if (i === 0) {
        expect(undoButton().disabled).toBe(true)
        expect(window.localStorage.getItem(key)).toBe(initialDraft)
      }
      fireEvent.pointerUp(window, { ...pointer, clientX: 80 + i, clientY: 90 })
    }
    const afterDrags = window.localStorage.getItem(key)
    expect(afterDrags).not.toBe(initialDraft)
    fireEvent.click(screen.getByRole('button', { name: 'Auto layout' }))
    const afterLayout = window.localStorage.getItem(key)
    expect(afterLayout).not.toBe(afterDrags)

    fireEvent.keyDown(canvas, { key: 'z', ctrlKey: true })
    expect(window.localStorage.getItem(key)).toBe(afterDrags)
    fireEvent.keyDown(canvas, { key: 'Z', metaKey: true, shiftKey: true })
    expect(window.localStorage.getItem(key)).toBe(afterLayout)
    for (let i = 0; i < 21; i++) fireEvent.keyDown(canvas, { key: 'z', ctrlKey: true })
    expect(window.localStorage.getItem(key)).toBe(initialDraft)
    expect(undoButton().disabled).toBe(true)
    fireEvent.keyDown(canvas, { key: 'Z', ctrlKey: true, shiftKey: true })
    const restoredDraft = window.localStorage.getItem(key)!
    expect(restoredDraft).not.toBe(initialDraft)
    view.unmount()

    const reloaded = render(editor)
    await waitFor(() => expect(reloaded.container.querySelector<HTMLElement>('.workflow-node')?.style.left).toBe('60px'))
    expect(undoButton().disabled).toBe(true)
    expect(window.localStorage.getItem(key)).toBe(restoredDraft)
  })

  it('reserves editable and composing events for the browser and leaves cancelled drags out of history', async () => {
    window.localStorage.setItem(workflowDraftKey(), serializeDraft(state([makeNode('only')], [])))
    const view = render(<WorkflowEditor gpus={[]} onQueued={noop} onNotice={noop} />)
    await screen.findByDisplayValue('test graph')
    const canvas = view.container.querySelector<HTMLElement>('.workflow-canvas')!
    const article = canvas.querySelector<HTMLElement>('.workflow-node')!
    const pointer = { pointerId: 2, button: 0, clientX: 60, clientY: 60 }
    fireEvent.pointerDown(article, pointer)
    fireEvent.pointerMove(canvas, { ...pointer, clientX: 130 })
    expect(article.style.left).toBe('110px')
    fireEvent.pointerCancel(window, pointer)
    expect(article.style.left).toBe('40px')
    expect(undoButton().disabled).toBe(true)

    const input = pipelineName()
    fireEvent.input(input, { target: { value: 'Edited name' } })
    const composing = { key: 'z', ctrlKey: true, isComposing: true }
    expect(fireEvent.keyDown(input, { key: 'z', ctrlKey: true })).toBe(true)
    expect(fireEvent.keyDown(canvas, composing)).toBe(true)
    expect(input.value).toBe('Edited name')
    const editable = document.createElement('div')
    editable.setAttribute('contenteditable', 'true')
    const child = editable.appendChild(document.createElement('span'))
    canvas.appendChild(editable)
    expect(fireEvent.keyDown(child, { key: 'z', metaKey: true })).toBe(true)
    editable.remove()

    expect(fireEvent.keyDown(canvas, { key: 'z', metaKey: true })).toBe(false)
    expect(input.value).toBe('test graph')
  })
})
