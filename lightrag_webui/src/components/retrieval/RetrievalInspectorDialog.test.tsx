/// <reference types="bun" />
import { afterEach, describe, expect, test } from 'bun:test'
import { act, cleanup, fireEvent, screen, waitFor } from '@testing-library/react'

import type { QueryDataRequest, QueryDataResponse } from '@/api/lightrag'
import { renderWithProviders } from '@/test/render'
import { useSettingsStore } from '@/stores/settings'
import RetrievalInspectorDialog, { matchesFilter } from './RetrievalInspectorDialog'

afterEach(cleanup)

const REQUEST: QueryDataRequest = { query: 'Who works with Alice?', mode: 'local', top_k: 9 }

const RESULT: QueryDataResponse = {
  status: 'success',
  message: 'Query executed successfully',
  data: {
    entities: [
      { entity_name: 'Alice', entity_type: 'person', description: 'A researcher.', reference_id: '1' },
      { entity_name: 'Quantum Lab', entity_type: 'organization', description: 'A lab.', reference_id: '2' }
    ],
    relationships: [
      { src_id: 'Alice', tgt_id: 'Bob', keywords: 'colleague', weight: 2.5, reference_id: '1' }
    ],
    chunks: [{ content: 'Alice and Bob share an office.', chunk_id: 'chunk-1', reference_id: '1' }],
    references: [
      { reference_id: '1', file_path: 'team.md' },
      { reference_id: '2', file_path: 'labs.md' }
    ]
  },
  metadata: {
    query_mode: 'local',
    keywords: { high_level: ['collaboration'], low_level: ['Alice'] },
    processing_info: {
      total_entities_found: 14,
      entities_after_truncation: 3,
      total_relations_found: 6,
      relations_after_truncation: 1,
      final_chunks_count: 1,
      rerank_applied: false
    }
  }
}

const open = async (fetchData: (r: QueryDataRequest) => Promise<QueryDataResponse>) =>
  act(async () =>
    renderWithProviders(
      <RetrievalInspectorDialog open onOpenChange={() => {}} request={REQUEST} fetchData={fetchData} />
    )
  )

describe('RetrievalInspectorDialog', () => {
  test('replays the recorded request and shows keywords, counts and results', async () => {
    const calls: QueryDataRequest[] = []
    await open(async (request) => {
      calls.push(request)
      return RESULT
    })

    await waitFor(() => expect(screen.queryAllByText('Quantum Lab')).toHaveLength(1))
    expect(calls).toEqual([REQUEST])
    expect(screen.queryAllByText('collaboration')).toHaveLength(1)
    // Kept vs found, from processing_info rather than the array lengths.
    expect(screen.queryAllByText('Entities 3 / 14')).toHaveLength(1)
    expect(screen.queryAllByText('Relations 1 / 6')).toHaveLength(1)
    expect(screen.queryAllByText('Not reranked')).toHaveLength(1)
    expect(screen.getByRole('tab', { name: 'Chunks (1)' }).textContent).toBe('Chunks (1)')

    // The filter narrows the active tab.
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'lab' } })
    expect(screen.queryAllByText('Quantum Lab')).toHaveLength(1)
    expect(screen.queryAllByText('Alice')).toHaveLength(1) // the low-level keyword only
  })

  test('"Show in graph" opens the knowledge graph on that entity', async () => {
    const before = useSettingsStore.getState()
    const previous = { label: before.queryLabel, tab: before.currentTab }
    let closed = false
    await act(async () =>
      renderWithProviders(
        <RetrievalInspectorDialog
          open
          onOpenChange={(value) => { closed = !value }}
          request={REQUEST}
          fetchData={async () => RESULT}
        />
      )
    )
    await waitFor(() => expect(screen.queryAllByText('Quantum Lab')).toHaveLength(1))
    try {
      fireEvent.click(screen.getAllByRole('button', { name: 'Show in graph' })[1])
      const after = useSettingsStore.getState()
      expect(after.queryLabel).toBe('Quantum Lab')
      expect(after.currentTab).toBe('knowledge-graph')
      expect(closed).toBe(true)
    } finally {
      useSettingsStore.getState().setQueryLabel(previous.label)
      useSettingsStore.getState().setCurrentTab(previous.tab)
    }
  })

  test('a failure status from the server is shown as an error', async () => {
    await open(async () => ({
      status: 'failure',
      message: 'Document filter matched nothing',
      data: {},
      metadata: {}
    }))
    await waitFor(() => expect(screen.queryAllByRole('alert')).toHaveLength(1))
    expect(screen.getByRole('alert').textContent?.includes('Document filter matched nothing')).toBe(true)
    expect(screen.queryAllByRole('tab')).toHaveLength(0)
  })
})

describe('matchesFilter', () => {
  test('matches any field, ignoring case and surrounding space', () => {
    expect(matchesFilter('  LAB ', 'Alice', undefined, 'Quantum lab')).toBe(true)
    expect(matchesFilter('bob', 'Alice', null, 3)).toBe(false)
    expect(matchesFilter('', 'anything')).toBe(true)
  })
})
