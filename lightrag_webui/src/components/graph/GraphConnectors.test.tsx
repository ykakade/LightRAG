import { afterEach, expect, test } from 'bun:test'
import { act, cleanup, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { DirectedGraph } from 'graphology'
import { renderWithProviders } from '@/test/render'
import { useGraphStore } from '@/stores/graph'
import GraphConnectors from './GraphConnectors'

const initial = useGraphStore.getState()
afterEach(() => {
  cleanup()
  useGraphStore.setState(initial)
})

test('refreshes after expansion, filters by label and centers the selected node by ID', async () => {
  const user = userEvent.setup()
  const graph = new DirectedGraph()
  graph.mergeEdge('a', 'b')
  graph.mergeEdge('b', 'c')
  graph.mergeEdge('c', 'a')
  graph.setNodeAttribute('b', 'label', 'Beta')
  initial.setSigmaGraph(graph)
  renderWithProviders(<GraphConnectors />)
  await user.click(screen.getByRole('button', { name: 'Connector entities' }))
  expect(await screen.findByText(/No single entity/)).toBeVisible()

  act(() => {
    graph.mergeEdge('d', 'b')
    graph.mergeEdge('e', 'd')
    initial.setGraphCounts(graph.order, graph.size)
  })
  expect(screen.getByRole('button', { name: /d Groups 2 · Separated pairs 3/ })).toBeVisible()
  await user.type(screen.getByRole('searchbox'), 'ETA')
  expect(screen.getByRole('status')).toHaveTextContent('1 / 1')
  await user.click(screen.getByRole('button', { name: /Beta Groups 2 · Separated pairs 4/ }))
  expect(useGraphStore.getState().selectedNode).toBe('b')
  expect(useGraphStore.getState().moveToSelectedNode).toBe(true)
  expect(screen.queryAllByRole('searchbox')).toHaveLength(0)
})
