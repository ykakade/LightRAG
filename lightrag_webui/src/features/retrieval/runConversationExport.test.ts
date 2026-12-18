/// <reference types="bun" />
import { afterEach, beforeEach, describe, expect, spyOn, test } from 'bun:test'
import { toast } from 'sonner'
import { createInstance, type TFunction } from 'i18next'
import en from '@/locales/en.json'
import type { MessageWithError } from '@/types/retrieval'
import { runConversationExport } from './runConversationExport'

const i18n = createInstance()
i18n.init({ lng: 'en', resources: { en: { translation: en } }, interpolation: { escapeValue: false } })
const t = i18n.t.bind(i18n) as TFunction

const AT = new Date(2026, 11, 17, 9, 30, 5)
const messages: MessageWithError[] = [
  { id: 'u1', role: 'user', content: 'Who founded Acme?' },
  { id: 'a1', role: 'assistant', content: 'Alice.\n\n### References\n- [1] acme.pdf', aiGenerated: true },
  { id: 'u2', role: 'user', content: 'Context only?' },
  { id: 'a2', role: 'assistant', content: '-----Entities-----', aiGenerated: false }
]

let downloads: { fileName: string; text: string; mimeType: string }[]
let success: ReturnType<typeof spyOn<typeof toast, 'success'>>
let failure: ReturnType<typeof spyOn<typeof toast, 'error'>>

beforeEach(() => {
  downloads = []
  success = spyOn(toast, 'success').mockImplementation(() => 0)
  failure = spyOn(toast, 'error').mockImplementation(() => 0)
})

afterEach(() => {
  success.mockRestore()
  failure.mockRestore()
})

const run = (format: 'markdown' | 'eval', input: MessageWithError[]) =>
  runConversationExport(format, input, t, {
    download: (fileName, text, mimeType) => downloads.push({ fileName, text, mimeType }),
    now: () => AT
  })

describe('runConversationExport', () => {
  test('downloads the eval dataset and says how many questions were left out', () => {
    run('eval', messages)
    expect(downloads).toHaveLength(1)
    expect(downloads[0].fileName).toBe('lightrag-eval-cases-20261217-093005.json')
    expect(downloads[0].mimeType).toBe('application/json')
    expect(JSON.parse(downloads[0].text).test_cases.map((c: { question: string }) => c.question))
      .toEqual(['Who founded Acme?'])
    expect(success.mock.calls[0][0]).toBe(
      'Downloaded 1 evaluation case(s) to lightrag-eval-cases-20261217-093005.json; ' +
        'skipped 1 question(s) without a complete LLM answer'
    )
  })

  test('downloads nothing when no question has a complete LLM answer', () => {
    run('eval', messages.slice(2))
    expect(downloads).toHaveLength(0)
    expect(success).toHaveBeenCalledTimes(0)
    expect(failure.mock.calls[0][0]).toBe(en.retrievePanel.retrieval.exportEvalEmpty)
  })

  test('the transcript keeps every question, answered or not', () => {
    run('markdown', messages)
    expect(downloads.map((d) => [d.fileName, d.mimeType])).toEqual([
      ['lightrag-conversation-20261217-093005.md', 'text/markdown']
    ])
    expect(downloads[0].text.includes('> Context only?')).toBe(true)
    expect(success.mock.calls[0][0]).toBe('Downloaded lightrag-conversation-20261217-093005.md')
  })
})
