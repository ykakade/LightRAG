import { afterEach, beforeAll, describe, expect, mock, spyOn, test } from 'bun:test'
import { act, cleanup, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { UndirectedGraph } from 'graphology'

import { renderWithProviders } from '@/test/render'
import { RawGraph, useGraphStore } from '@/stores/graph'
import { useSettingsStore } from '@/stores/settings'

/**
 * ExportControl reads the sigma renderer through `useSigma`, which needs a
 * live WebGL SigmaContainer. The hook is stubbed with a renderer that records
 * calls, and ExportControl is imported AFTER the mock so it picks the stub up.
 * The real module is not kept to restore: importing it loads sigma, which
 * reads `WebGL2RenderingContext` at import time and so cannot load under
 * happy-dom at all, so no other test can depend on it.
 */
let ExportControl: typeof import('./ExportControl').default
const rendererCalls: string[] = []

beforeAll(async () => {
  mock.module('@react-sigma/core', () => ({
    useSigma: () => ({
      refresh: () => rendererCalls.push('refresh'),
      getCanvases: () => {
        rendererCalls.push('getCanvases')
        return {}
      },
      getContainer: () => document.body
    })
  }))
  ExportControl = (await import('./ExportControl')).default
})

const initialLabel = useSettingsStore.getState().queryLabel

afterEach(() => {
  cleanup()
  rendererCalls.length = 0
  act(() => {
    useGraphStore.getState().reset()
    useSettingsStore.getState().setQueryLabel(initialLabel)
  })
})

const seedGraph = () => {
  const raw = new RawGraph()
  raw.nodes = [
    { id: 'Acme', labels: ['Acme'], properties: { entity_type: 'organization' }, size: 10, x: 0, y: 0, color: '#00cc00', degree: 1 },
    { id: 'Ada', labels: ['Ada'], properties: { entity_type: 'person' }, size: 8, x: 0, y: 0, color: '#4169E1', degree: 1 }
  ]
  raw.edges = [
    { id: 'Acme-Ada', source: 'Acme', target: 'Ada', properties: { keywords: 'founder' }, dynamicId: 'e1' }
  ]
  raw.nodeIdMap = { Acme: 0, Ada: 1 }
  raw.edgeIdMap = { 'Acme-Ada': 0 }
  raw.buildDynamicMap()
  const sigma = new UndirectedGraph()
  sigma.addNode('Acme', { label: 'Acme', x: 1, y: 2, size: 10, color: '#00cc00' })
  sigma.addNode('Ada', { label: 'Ada', x: 3, y: 4, size: 8, color: '#4169E1' })
  sigma.addEdgeWithKey('e1', 'Acme', 'Ada')
  act(() => {
    useGraphStore.getState().setRawGraph(raw)
    useGraphStore.getState().setSigmaGraph(sigma as any)
    useSettingsStore.getState().setQueryLabel('Acme')
  })
}

/** Capture what the control hands the browser to save. */
const captureDownloads = () => {
  const saved: Array<{ name: string; blob: Blob }> = []
  const blobs = new Map<string, Blob>()
  const createUrl = spyOn(URL, 'createObjectURL').mockImplementation((blob: Blob | MediaSource) => {
    const url = `blob:test/${blobs.size}`
    blobs.set(url, blob as Blob)
    return url
  })
  const revokeUrl = spyOn(URL, 'revokeObjectURL').mockImplementation(() => {})
  const click = spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (this: HTMLAnchorElement) {
    saved.push({ name: this.download, blob: blobs.get(this.getAttribute('href') ?? '')! })
  })
  return { saved, restore: () => { createUrl.mockRestore(); revokeUrl.mockRestore(); click.mockRestore() } }
}

const exportButton = () => screen.getByRole('button', { name: 'Export Graph' })

describe('ExportControl', () => {
  test('is disabled while no graph is loaded', () => {
    renderWithProviders(<ExportControl />)
    expect(exportButton().hasAttribute('disabled')).toBe(true)
  })

  test('saves the displayed graph as GraphML named after the query label', async () => {
    seedGraph()
    const downloads = captureDownloads()
    try {
      const user = userEvent.setup()
      renderWithProviders(<ExportControl />)
      await user.click(exportButton())
      await user.click(await screen.findByText('GraphML (Gephi, yEd, Cytoscape)'))

      await waitFor(() => expect(downloads.saved.length).toBe(1))
      const [{ name, blob }] = downloads.saved
      expect(name).toMatch(/^lightrag-graph-Acme-\d{8}-\d{6}\.graphml$/)
      expect(blob.type).toBe('application/graphml+xml')
      const xml = await blob.text()
      expect(xml).toContain('<node id="Ada">')
      expect(xml).toContain('<edge id="e0" source="Acme" target="Ada">')
      // The PNG path's renderer access is not touched by a data export.
      expect(rendererCalls).toEqual([])
    } finally {
      downloads.restore()
    }
  })

  test('renders before reading the canvases for a PNG', async () => {
    seedGraph()
    // happy-dom has no 2D canvas, so encoding fails after the layers are read;
    // that failure is reported through console.error and a toast.
    const consoleError = spyOn(console, 'error').mockImplementation(() => {})
    try {
      const user = userEvent.setup()
      renderWithProviders(<ExportControl />)
      await user.click(exportButton())
      await user.click(await screen.findByText('PNG image (current view)'))
      // The WebGL layers keep no drawing buffer: reading them before a
      // synchronous refresh would capture a blank image.
      await waitFor(() => expect(rendererCalls).toEqual(['refresh', 'getCanvases']))
    } finally {
      consoleError.mockRestore()
    }
  })
})
