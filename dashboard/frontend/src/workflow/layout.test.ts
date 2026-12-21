import { describe, expect, it } from 'vitest'
import { edge, node, state } from './fixtures'
import { layoutGraph } from './layout'

const makeNode = (id: string) => node(id, 'transform', 'torchvision.transforms:ToTensor')
const link = (from: string, to: string) => edge(`${from}-${to}`, [from, 'pipeline'], [to, 'pipeline'])
const options = { padding: 10, columnWidth: 300, rowHeight: () => 100 }

describe('workflow auto layout', () => {
  it('uses barycenters to uncross two edges while preserving other node and edge data', () => {
    const original = state(['a', 'b', 'c', 'd'].map(makeNode), [link('a', 'd'), link('b', 'c')])
    const arranged = layoutGraph(original, options)
    expect(arranged.nodes.map((item) => item.position)).toEqual([
      { x: 10, y: 10 }, { x: 10, y: 110 }, { x: 310, y: 110 }, { x: 310, y: 10 },
    ])
    expect(arranged.edges).toBe(original.edges)
    expect(arranged.nodes[0]).toEqual({ ...original.nodes[0], position: { x: 10, y: 10 } })
    expect(original.nodes[0].position).toEqual({ x: 40, y: 40 })
    expect(layoutGraph(arranged, options)).toBe(arranged)
  })

  it('places cyclic and downstream unresolved nodes in a stable final layer', () => {
    const original = state(['q', 'd', 'b', 'a', 'c', 'p'].map(makeNode), [
      link('p', 'q'), link('q', 'b'), link('a', 'b'), link('b', 'a'), link('b', 'c'), link('c', 'd'), link('missing', 'p'),
    ])
    const arranged = layoutGraph(original, { ...options, rank: (item) => -item.id.charCodeAt(0) })
    expect(Object.fromEntries(arranged.nodes.map(({ id, position }) => [id, position]))).toEqual({
      p: { x: 10, y: 10 }, q: { x: 310, y: 10 },
      a: { x: 610, y: 10 }, b: { x: 610, y: 110 }, c: { x: 610, y: 210 }, d: { x: 610, y: 310 },
    })
  })
})
