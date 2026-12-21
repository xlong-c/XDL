import type { EditorState, Graph, NodePosition } from './types'

export const EDIT_HISTORY_LIMIT = 100

export type EditHistory = {
  draftKey: string
  past: EditorState[]
  present: EditorState
  future: EditorState[]
}

export type EditAction =
  | { type: 'reset'; draftKey: string; state: EditorState }
  | { type: 'edit'; draftKey: string; update: (current: EditorState) => EditorState }
  | { type: 'undo' | 'redo'; draftKey: string }

export function editHistory(draftKey: string, present: EditorState): EditHistory {
  return { draftKey, past: [], present, future: [] }
}

export function reduceEditHistory(history: EditHistory, action: EditAction): EditHistory {
  if (action.type === 'reset') return editHistory(action.draftKey, action.state)
  if (action.draftKey !== history.draftKey) return history

  switch (action.type) {
    case 'edit': {
      const present = action.update(history.present)
      if (present === history.present) return history
      const past = [...history.past.slice(1 - EDIT_HISTORY_LIMIT), history.present]
      return { ...history, past, present, future: [] }
    }
    case 'undo': {
      const present = history.past.at(-1)
      if (!present) return history
      return { ...history, past: history.past.slice(0, -1), present, future: [history.present, ...history.future] }
    }
    case 'redo': {
      const [present, ...future] = history.future
      if (!present) return history
      return { ...history, past: [...history.past, history.present], present, future }
    }
  }
}

export function positionNode(graph: Graph, id: string, position: NodePosition): Graph {
  const node = graph.nodes.find((item) => item.id === id)
  if (!node || (node.position.x === position.x && node.position.y === position.y)) return graph
  return { ...graph, nodes: graph.nodes.map((item) => item === node ? { ...node, position } : item) }
}

export function preservesNativeKeys(event: KeyboardEvent): boolean {
  if (event.defaultPrevented || event.isComposing || event.keyCode === 229) return true
  const target = event.target
  if (!(target instanceof Element)) return false
  const editable = target.closest('[contenteditable]:is([contenteditable=""], [contenteditable="true" i], [contenteditable="plaintext-only" i], [contenteditable="false" i])')
  return Boolean(target.closest('input, textarea, select')) || (editable !== null && editable.getAttribute('contenteditable')?.toLowerCase() !== 'false')
}
