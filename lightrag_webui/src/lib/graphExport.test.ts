import { describe, expect, test } from 'bun:test'
import { UndirectedGraph } from 'graphology'

import { RawGraph } from '@/stores/graph'
import {
  GRAPH_JSON_FORMAT,
  composeLayers,
  escapeXml,
  graphExportFileName,
  snapshotGraph,
  toGraphJson,
  toGraphML
} from './graphExport'

const meta = {
  label: 'Acme & Co',
  maxDepth: 2,
  maxNodes: 500,
  exportedAt: new Date('2026-12-18T09:08:07Z')
}

/** Two entities and a relation, shaped like a `/graphs` payload after the viewer built it. */
const buildGraphs = () => {
  const raw = new RawGraph()
  raw.nodes = [
    {
      id: 'Acme',
      labels: ['Acme'],
      properties: { entity_type: 'organization', description: 'Maker of <widgets> & "gadgets"', rank: 3 },
      size: 10, x: 0, y: 0, color: '#00cc00', degree: 1
    },
    {
      id: 'Ada',
      labels: ['Ada'],
      properties: { entity_type: 'person', rank: 2.5, x: 'not a coordinate' },
      size: 8, x: 0, y: 0, color: '#4169E1', degree: 1
    }
  ]
  raw.edges = [
    {
      id: 'Acme-Ada',
      source: 'Acme',
      target: 'Ada',
      type: 'DIRECTED',
      properties: { weight: 2, keywords: 'founder', description: 'Ada founded Acme' },
      dynamicId: 'e-dyn-1'
    }
  ]
  raw.nodeIdMap = { Acme: 0, Ada: 1 }
  raw.edgeIdMap = { 'Acme-Ada': 0 }
  raw.buildDynamicMap()

  const sigma = new UndirectedGraph()
  // Positions differ from the raw ones: the export must keep the layout on screen.
  sigma.addNode('Acme', { label: 'Acme', x: 12.5, y: -3, size: 14, color: '#00cc00' })
  sigma.addNode('Ada', { label: 'Ada', x: -7, y: 4.25, size: 9, color: '#4169E1' })
  sigma.addEdgeWithKey('e-dyn-1', 'Acme', 'Ada', { size: 2 })
  return { raw, sigma }
}

describe('snapshotGraph', () => {
  test('pairs rendered positions with raw properties and drops nodes the raw graph lacks', () => {
    const { raw, sigma } = buildGraphs()
    // A node only sigma knows (like the empty-graph placeholder) and its edge stay out.
    sigma.addNode('placeholder', { label: 'Graph is empty', x: 0, y: 0, size: 15 })
    sigma.addEdgeWithKey('e-ghost', 'Ada', 'placeholder')

    const snapshot = snapshotGraph(sigma, raw)

    expect(snapshot.nodes.map((n) => n.id)).toEqual(['Acme', 'Ada'])
    expect(snapshot.nodes[0]).toMatchObject({ x: 12.5, y: -3, size: 14, labels: ['Acme'] })
    expect(snapshot.nodes[0].properties.entity_type).toBe('organization')
    expect(snapshot.edges).toEqual([
      {
        id: 'Acme-Ada',
        source: 'Acme',
        target: 'Ada',
        type: 'DIRECTED',
        properties: { weight: 2, keywords: 'founder', description: 'Ada founded Acme' }
      }
    ])
  })

  test('is empty without a raw graph', () => {
    const { sigma } = buildGraphs()
    expect(snapshotGraph(sigma, null)).toEqual({ nodes: [], edges: [] })
  })
})

describe('toGraphJson', () => {
  test('records the format, the query that loaded the view and the counts', () => {
    const { raw, sigma } = buildGraphs()
    const doc = JSON.parse(toGraphJson(snapshotGraph(sigma, raw), meta))
    expect(doc).toMatchObject({
      format: GRAPH_JSON_FORMAT,
      version: 1,
      exported_at: '2026-12-18T09:08:07.000Z',
      query: { label: 'Acme & Co', max_depth: 2, max_nodes: 500 },
      node_count: 2,
      edge_count: 1
    })
    expect(doc.nodes[1].properties.rank).toBe(2.5)
  })
})

describe('toGraphML', () => {
  // happy-dom's XML parser rejects dotted attribute names such as GraphML's
  // standard `attr.name`, so the document is read with its HTML parser. That
  // still decodes entities, so escaping is checked; well-formedness is
  // checked against a real XML parser outside this suite (see the PR).
  const parse = (xml: string) => new DOMParser().parseFromString(xml, 'text/html')

  const keyByName = (doc: Document, domain: string) =>
    Object.fromEntries(
      [...doc.getElementsByTagName('key')]
        .filter((k) => k.getAttribute('for') === domain)
        .map((k) => [k.getAttribute('attr.name'), { id: k.getAttribute('id'), type: k.getAttribute('attr.type') }])
    )

  const dataOf = (el: Element, keyId: string | null | undefined) =>
    [...el.getElementsByTagName('data')].find((d) => d.getAttribute('key') === keyId)?.textContent

  test('writes typed attributes, Gephi visuals and escaped text', () => {
    const { raw, sigma } = buildGraphs()
    const doc = parse(toGraphML(snapshotGraph(sigma, raw), meta))

    const nodeKeys = keyByName(doc, 'node')
    // Integers and fractions in one key merge to double; strings stay strings.
    expect(nodeKeys.rank.type).toBe('double')
    expect(nodeKeys.description.type).toBe('string')
    // A property named like a visual is renamed instead of overwriting it.
    expect(nodeKeys['property.x'].type).toBe('string')
    expect(nodeKeys.x.type).toBe('double')
    expect(keyByName(doc, 'edge').weight.type).toBe('long')

    const [acme, ada] = [...doc.getElementsByTagName('node')]
    expect(acme.getAttribute('id')).toBe('Acme')
    expect(dataOf(acme, nodeKeys.description.id)).toBe('Maker of <widgets> & "gadgets"')
    expect(dataOf(acme, nodeKeys.x.id)).toBe('12.5')
    expect([nodeKeys.r, nodeKeys.g, nodeKeys.b].map((k) => dataOf(acme, k.id))).toEqual(['0', '204', '0'])
    expect(dataOf(ada, nodeKeys['property.x'].id)).toBe('not a coordinate')
    expect(dataOf(ada, nodeKeys.x.id)).toBe('-7')

    const edge = doc.getElementsByTagName('edge')[0]
    expect([edge.getAttribute('source'), edge.getAttribute('target')]).toEqual(['Acme', 'Ada'])
    const graph = doc.getElementsByTagName('graph')[0]
    expect(graph.getAttribute('edgedefault')).toBe('undirected')
    const graphKeys = keyByName(doc, 'graph')
    expect(dataOf(graph, graphKeys.query_label.id)).toBe('Acme & Co')
    expect(dataOf(graph, graphKeys.query_max_nodes.id)).toBe('500')
  })

  test('drops characters XML 1.0 cannot carry', () => {
    expect(escapeXml('a\u0000b\u001Fc\uD800d\tok')).toBe('abcd\tok')
  })
})

describe('graphExportFileName', () => {
  const when = new Date(2026, 11, 18, 9, 8, 7)

  test.each([
    ['Acme & Co / R&D', 'png', 'lightrag-graph-Acme-Co-R-D-20261218-090807.png'],
    ['*', 'graphml', 'lightrag-graph-all-20261218-090807.graphml'],
    ['人工智能', 'json', 'lightrag-graph-人工智能-20261218-090807.json'],
    ['../..', 'json', 'lightrag-graph-graph-20261218-090807.json']
  ] as const)('%s as %s', (label, format, expected) => {
    expect(graphExportFileName(label, format, when)).toBe(expected)
  })
})

describe('composeLayers', () => {
  type Call = [string, ...unknown[]]

  const fakeCanvas = (name: string, width: number, height: number, calls?: Call[]) =>
    ({
      name,
      width,
      height,
      getContext: () =>
        calls && {
          set fillStyle(v: string) { calls.push(['fillStyle', v]) },
          fillRect: (...a: unknown[]) => calls.push(['fillRect', ...a]),
          drawImage: (c: { name: string }, ...a: unknown[]) => calls.push(['drawImage', c.name, ...a])
        }
    }) as unknown as HTMLCanvasElement

  test('paints the background, then every layer but the mouse layer, in stacking order', () => {
    const calls: Call[] = []
    const output = fakeCanvas('output', 0, 0, calls)
    const result = composeLayers(
      {
        edges: fakeCanvas('edges', 1600, 900),
        nodes: fakeCanvas('nodes', 1600, 900),
        labels: fakeCanvas('labels', 1600, 900),
        mouse: fakeCanvas('mouse', 1600, 900)
      },
      '#123456',
      () => output
    )
    expect([result.width, result.height]).toEqual([1600, 900])
    expect(calls).toEqual([
      ['fillStyle', '#123456'],
      ['fillRect', 0, 0, 1600, 900],
      ['drawImage', 'edges', 0, 0, 1600, 900],
      ['drawImage', 'nodes', 0, 0, 1600, 900],
      ['drawImage', 'labels', 0, 0, 1600, 900]
    ])
  })
})
