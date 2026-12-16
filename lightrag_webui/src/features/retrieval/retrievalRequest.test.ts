import { describe, expect, test } from 'bun:test'
import type { QueryRequest } from '@/api/lightrag'
import { retrievalRequestFor } from './retrievalRequest'

describe('retrievalRequestFor', () => {
  test('keeps only the fields that decide retrieval', () => {
    const request: QueryRequest = {
      query: 'Who founded the lab?',
      mode: 'mix',
      top_k: 11,
      chunk_top_k: 4,
      max_entity_tokens: 1000,
      max_relation_tokens: 2000,
      max_total_tokens: 9000,
      enable_rerank: true,
      stream: true,
      response_type: 'Bullet Points',
      user_prompt: 'Be brief',
      include_progress: true,
      conversation_history: [{ role: 'user', content: 'earlier' }],
      only_need_context: true
    }
    expect(retrievalRequestFor(request)).toEqual({
      query: 'Who founded the lab?',
      mode: 'mix',
      top_k: 11,
      chunk_top_k: 4,
      max_entity_tokens: 1000,
      max_relation_tokens: 2000,
      max_total_tokens: 9000,
      enable_rerank: true
    })
  })

  test('leaves unset fields to the server default', () => {
    const picked = retrievalRequestFor({ query: 'q?', mode: 'naive' })
    expect(Object.keys(picked ?? {}).sort()).toEqual(['mode', 'query'])
  })

  test('bypass mode has no retrieval to inspect', () => {
    expect(retrievalRequestFor({ query: 'q?', mode: 'bypass', top_k: 5 }) === undefined).toBe(true)
  })
})
