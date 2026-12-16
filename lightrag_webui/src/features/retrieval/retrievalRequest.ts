import type { QueryDataRequest, QueryRequest } from '@/api/lightrag'

/**
 * Picks the retrieval-only part of a query request, for the retrieval
 * inspector to replay through `POST /query/data`.
 *
 * Returns `undefined` for bypass mode: a bypass query sends the question
 * straight to the LLM and retrieves nothing, so there is nothing to inspect.
 *
 * Only fields that were actually set are copied, so a field left to the
 * server default stays a server default when the retrieval is replayed.
 */
export function retrievalRequestFor(request: QueryRequest): QueryDataRequest | undefined {
  if (request.mode === 'bypass') return undefined

  const picked: QueryDataRequest = { query: request.query, mode: request.mode }
  if (request.top_k !== undefined) picked.top_k = request.top_k
  if (request.chunk_top_k !== undefined) picked.chunk_top_k = request.chunk_top_k
  if (request.max_entity_tokens !== undefined) {
    picked.max_entity_tokens = request.max_entity_tokens
  }
  if (request.max_relation_tokens !== undefined) {
    picked.max_relation_tokens = request.max_relation_tokens
  }
  if (request.max_total_tokens !== undefined) {
    picked.max_total_tokens = request.max_total_tokens
  }
  if (request.enable_rerank !== undefined) picked.enable_rerank = request.enable_rerank
  return picked
}
