import { afterEach, describe, expect, test } from 'bun:test'
import { act, cleanup, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { DirectedGraph } from 'graphology'

import Legend from './Legend'
import { renderWithProviders } from '@/test/render'
import { useGraphStore } from '@/stores/graph'

/**
 * Three people, one organization and one location, wired so that the edge
 * p1->o1 crosses types. `stale` is in the color map from an earlier graph but
 * has no node here, so it must not get a row.
 */
const seedGraph = () => {
  const graph = new DirectedGraph()
  const add = (id: string, entityType: string) =>
    graph.addNode(id, { label: id, x: 0, y: 0, size: 5, color: '#000', entityType })
  add('p1', 'person')
  add('p2', 'person')
  add('p3', 'person')
  add('o1', 'organization')
  add('l1', 'location')
  graph.addEdgeWithKey('e1', 'p1', 'o1', { label: 'works at' })
  useGraphStore.setState({
    sigmaGraph: graph,
    graphNodeCount: graph.order,
    graphEdgeCount: graph.size,
    typeColorMap: new Map([
      ['person', '#4169E1'],
      ['organization', '#00cc00'],
      ['stale', '#123456'],
      ['location', '#cf6d17']
    ]),
    hiddenEntityTypes: new Set(),
    selectedNode: 'o1',
    focusedNode: 'l1',
    selectedEdge: 'e1',
    focusedEdge: null
  })
}

afterEach(() => {
  cleanup()
  useGraphStore.setState({
    sigmaGraph: null,
    graphNodeCount: 0,
    graphEdgeCount: 0,
    typeColorMap: new Map(),
    hiddenEntityTypes: new Set(),
    selectedNode: null,
    focusedNode: null,
    selectedEdge: null,
    focusedEdge: null
  })
})

const typeButton = (name: RegExp) => screen.getByRole('button', { name })
const pressed = (name: RegExp) => typeButton(name).getAttribute('aria-pressed')
const hidden = () => Array.from(useGraphStore.getState().hiddenEntityTypes).sort()

describe('Legend type filter', () => {
  test('hides, isolates and restores entity types, and drops selections it hides', async () => {
    seedGraph()
    const user = userEvent.setup()
    renderWithProviders(<Legend />)

    // One row per type present in the graph, with its node count; no stale row.
    const list = screen.getByRole('list', { name: 'Legend' })
    expect(within(list).getAllByRole('listitem').map((li) => li.textContent)).toEqual([
      'Person3Only',
      'Organization1Only',
      'Location1Only'
    ])
    expect(pressed(/^Organization/)).toBe('true')
    expect(screen.queryAllByRole('button', { name: 'Show all' })).toHaveLength(0)

    // Hiding Organization clears the selection of its node and of the edge
    // touching it, but not the focus on the still-visible location node.
    await user.click(typeButton(/^Organization/))
    expect(hidden()).toEqual(['organization'])
    expect(pressed(/^Organization/)).toBe('false')
    let state = useGraphStore.getState()
    expect([state.selectedNode, state.selectedEdge, state.focusedNode]).toEqual([null, null, 'l1'])
    expect(screen.getByRole('status').textContent).toBe('4 of 5 nodes shown')

    // "Only" on Person hides every other row's type; Organization stays hidden.
    await user.click(screen.getByRole('button', { name: 'Show only Person' }))
    expect(hidden()).toEqual(['location', 'organization'])
    state = useGraphStore.getState()
    expect(state.focusedNode).toBe(null)
    expect(screen.getByRole('status').textContent).toBe('3 of 5 nodes shown')

    // A hidden type keeps its row even once the graph no longer has its nodes.
    act(() => {
      const graph = useGraphStore.getState().sigmaGraph!
      graph.dropNode('l1')
      useGraphStore.setState({ graphNodeCount: graph.order })
    })
    expect(pressed(/^Location/)).toBe('false')
    expect(within(typeButton(/^Location/)).getByText('0').textContent).toBe('0')

    await user.click(screen.getByRole('button', { name: 'Show all' }))
    expect(hidden()).toEqual([])
    expect(screen.getByRole('status').textContent).toBe('')
    // With nothing hidden, the node-less Location row goes away again.
    expect(screen.queryAllByRole('button', { name: /^Location/ })).toHaveLength(0)
  })

  test('selecting a node whose type is hidden shows that type again', () => {
    seedGraph()
    useGraphStore.setState({ hiddenEntityTypes: new Set(['person', 'location']) })

    useGraphStore.getState().setSelectedNode('p2', true)

    const state = useGraphStore.getState()
    expect(state.selectedNode).toBe('p2')
    expect(state.moveToSelectedNode).toBe(true)
    expect(hidden()).toEqual(['location'])
  })
})
