import { expect, test } from 'bun:test'
import { DirectedGraph } from 'graphology'
import { findConnectors } from './findConnectors'

test('ranks splits within each component, ignoring loops, direction and reciprocal links', () => {
  const graph = new DirectedGraph()
  graph.mergeEdge('hub', 'a')
  graph.mergeEdge('a', 'hub')
  graph.mergeEdge('b', 'hub')
  graph.mergeEdge('hub', 'c')
  graph.mergeEdge('hub', 'hub')
  graph.mergeEdge('x', 'y')
  graph.mergeEdge('z', 'y')
  graph.addNode('isolated')
  expect(findConnectors(graph)).toEqual([
    { id: 'hub', label: 'hub', groups: 3, pairs: 3 },
    { id: 'y', label: 'y', groups: 2, pairs: 1 }
  ])
})

test('a deep chain needs no recursion and ranks its midpoint first', () => {
  const graph = new DirectedGraph()
  for (let i = 0; i < 10000; i++) graph.mergeEdge(String(i), String(i + 1))
  const results = findConnectors(graph)
  expect(results).toHaveLength(9999)
  expect(results[0]).toEqual({ id: '5000', label: '5000', groups: 2, pairs: 25000000 })
})
