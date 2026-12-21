import type { Graph, WorkflowNode } from './types'
import { topologicalLayers } from './validation'

type LayoutOptions = {
  padding: number
  columnWidth: number
  rowHeight: (node: WorkflowNode) => number
  rank?: (node: WorkflowNode) => number
}

export function layoutGraph(graph: Graph, { padding, columnWidth, rowHeight, rank }: LayoutOptions): Graph {
  const byId = new Map(graph.nodes.map((node) => [node.id, node]))
  const layers = topologicalLayers(graph.nodes, graph.edges)
  const columns = new Map<string, number>()
  const order = new Map<string, number>()
  const incoming = new Map<string, Set<string>>()
  const outgoing = new Map<string, Set<string>>()

  layers.forEach((ids, column) => ids.forEach((id) => columns.set(id, column)))
  // Kahn appends unresolved nodes in one fallback layer. A same-layer edge
  // identifies it without running a second traversal; leave it in stable ID order.
  const fallback = graph.edges.some(({ from, to }) => columns.has(from.node) && columns.get(from.node) === columns.get(to.node))
    ? layers.length - 1 : layers.length

  layers.forEach((ids, column) => {
    if (rank && column < fallback) ids.sort((a, b) => rank(byId.get(a)!) - rank(byId.get(b)!))
    ids.forEach((id, row) => {
      order.set(id, row)
      incoming.set(id, new Set())
      outgoing.set(id, new Set())
    })
  })
  for (const { from, to } of graph.edges) {
    const left = columns.get(from.node)
    const right = columns.get(to.node)
    if (left === undefined || right === undefined || left >= right || right >= fallback) continue
    incoming.get(to.node)!.add(from.node)
    outgoing.get(from.node)!.add(to.node)
  }

  const normalizedRow = (id: string): number => (order.get(id)! + 0.5) / layers[columns.get(id)!].length
  const sweep = (column: number, neighbors: Map<string, Set<string>>) => {
    const ids = layers[column]
    const scores = new Map(ids.map((id) => {
      const adjacent = neighbors.get(id)!
      const score = adjacent.size
        ? [...adjacent].reduce((sum, other) => sum + normalizedRow(other), 0) / adjacent.size
        : normalizedRow(id)
      return [id, score]
    }))
    ids.sort((a, b) => scores.get(a)! - scores.get(b)!)
    ids.forEach((id, row) => order.set(id, row))
  }
  for (let column = 1; column < fallback; column += 1) sweep(column, incoming)
  for (let column = fallback - 2; column >= 0; column -= 1) sweep(column, outgoing)

  const placed = new Map<string, WorkflowNode>()
  layers.forEach((ids, column) => {
    const x = padding + column * columnWidth
    let y = padding
    for (const id of ids) {
      const node = byId.get(id)!
      if (node.position.x !== x || node.position.y !== y) placed.set(id, { ...node, position: { x, y } })
      y += rowHeight(node)
    }
  })
  return placed.size ? { ...graph, nodes: graph.nodes.map((node) => placed.get(node.id) ?? node) } : graph
}
