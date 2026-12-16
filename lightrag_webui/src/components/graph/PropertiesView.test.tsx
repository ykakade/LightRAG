import { afterEach, expect, test } from 'bun:test'
import { act, cleanup, fireEvent, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { DirectedGraph } from 'graphology'
import { renderWithProviders } from '@/test/render'
import { RawGraph, useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'
import PropertiesView from './PropertiesView'

const initialGraph = useGraphStore.getState()
const initialLabel = useSettingsStore.getState().queryLabel

afterEach(() => {
  cleanup()
  useGraphStore.setState(initialGraph)
  useSettingsStore.setState({ queryLabel: initialLabel })
})

function renderHub() {
  const rawGraph = new RawGraph()
  const sigmaGraph = new DirectedGraph()
  for (let i = 0; i <= 8; i++) {
    const id = String(i)
    sigmaGraph.addNode(id)
    rawGraph.nodeIdMap[id] = i
    rawGraph.nodes.push({
      id, labels: [`Node ${i}`], properties: { entity_id: `Entity ${i}` },
      size: 1, x: 0, y: 0, color: 'blue', degree: i === 0 ? 8 : 1
    })
    if (!i) continue
    const dynamicId = `sigma-${i}`
    const [source, target] = i % 2 ? ['0', id] : [id, '0']
    sigmaGraph.addEdgeWithKey(dynamicId, source, target)
    rawGraph.edges.push({
      id: `stored-${i}`, dynamicId, source, target,
      properties: i === 1 ? {} : {
        weight: i === 8 ? '10' : i - 2,
        keywords: i === 2 ? 'science<SEP>Biology' : 'history'
      }
    })
  }
  rawGraph.buildDynamicMap()
  useSettingsStore.setState({ queryLabel: '*' })
  useGraphStore.setState({
    rawGraph, sigmaGraph, selectedNode: '0', graphDataFetchAttempted: true
  })
  renderWithProviders(<PropertiesView />)
  return sigmaGraph
}

test('pages by descending weight and keeps the last page valid when the graph shrinks', () => {
  const graph = renderHub()
  const rows = screen.getAllByRole('listitem')
  expect(rows).toHaveLength(6)
  expect(rows.map(row => within(row).getByText(/^Entity/).textContent))
    .toEqual(['Entity 8', 'Entity 7', 'Entity 6', 'Entity 5', 'Entity 4', 'Entity 3'])
  fireEvent.click(screen.getByRole('button', { name: 'Next Page' }))
  expect(screen.getByRole('status').textContent).toBe('Showing 7 to 8 of 8 entries')
  const [zero, missing] = screen.getAllByRole('listitem')
  expect(within(zero).getByText('science, Biology')).toBeVisible()
  expect(within(zero).getByText('Weight 0')).toBeVisible()
  expect(within(missing).queryAllByText(/Weight/)).toHaveLength(0)
  act(() => {
    graph.dropNode('1')
    graph.dropNode('2')
    useGraphStore.getState().setGraphCounts(graph.order, graph.size)
  })
  expect(screen.getByRole('status').textContent).toBe('Showing 1 to 6 of 6 entries')
})

test('filters across pages and opens the incoming edge by its Sigma key from the keyboard', async () => {
  const user = userEvent.setup()
  renderHub()
  const search = screen.getByRole('searchbox', { name: 'Filter by entity or keyword' })
  fireEvent.change(search, { target: { value: 'missing' } })
  expect(screen.getByRole('status').textContent).toBe('No matching relationships')
  fireEvent.change(search, { target: { value: ' BIO ' } })
  expect(screen.getAllByRole('listitem')).toHaveLength(1)
  act(() => screen.getByRole('button', { name: 'Inspect relationship with Entity 2' }).focus())
  await user.keyboard('{Enter}')
  expect(screen.getByRole('heading', { name: 'Relationship' })).toBeVisible()
  expect(useGraphStore.getState().selectedEdge).toBe('sigma-2')
})

test('following a filtered neighbour moves the camera and starts a fresh search', () => {
  renderHub()
  fireEvent.change(screen.getByRole('searchbox'), { target: { value: 'entity 7' } })
  expect(screen.getAllByRole('listitem')).toHaveLength(1)
  fireEvent.click(screen.getByRole('button', { name: /^Entity 7/ }))
  expect(useGraphStore.getState().selectedNode).toBe('7')
  expect(useGraphStore.getState().moveToSelectedNode).toBe(true)
  expect(screen.getByRole('searchbox')).toHaveValue('')
  expect(screen.getByRole('button', { name: /^Entity 0/ })).toBeVisible()
})
