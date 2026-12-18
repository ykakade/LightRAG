/// <reference types="bun" />
import { describe, expect, test } from 'bun:test'
import type { MessageWithError } from '@/types/retrieval'
import {
  conversationToEvalDataset,
  conversationToMarkdown,
  exportFileName,
  splitReferences
} from './exportConversation'

let nextId = 0
const user = (content: string): MessageWithError => ({
  id: `u${nextId++}`,
  role: 'user',
  content
})
const assistant = (
  content: string,
  extra: Partial<MessageWithError> = {}
): MessageWithError => ({
  id: `a${nextId++}`,
  role: 'assistant',
  content,
  aiGenerated: true,
  ...extra
})

const CITED = [
  'Alice founded Acme in 2019 [1].',
  '',
  '### References',
  '',
  '- [1] reports/acme.pdf',
  '* [2] notes\\board.md',
  '- [3] reports/acme.pdf'
].join('\n')

describe('splitReferences', () => {
  test('takes the cited titles off the end of the answer, deduplicated', () => {
    expect(splitReferences(CITED)).toEqual({
      body: 'Alice founded Acme in 2019 [1].',
      sources: ['reports/acme.pdf', 'notes\\board.md']
    })
  })

  test('ignores a References heading inside a code fence and keeps the last real one', () => {
    const answer = [
      '## References',
      'Early section that discusses references.',
      '```md',
      '### References',
      '- [9] not-a-source.md',
      '```',
      'Body.',
      '### References',
      '- [1] real.md',
      '## Appendix',
      '- [2] after-the-section.md'
    ].join('\n')
    const split = splitReferences(answer)
    expect(split.sources).toEqual(['real.md'])
    expect(split.body.endsWith('Body.')).toBe(true)
    expect(split.body.includes('not-a-source.md')).toBe(true)

    // A fenced heading alone is example text, not the answer's references.
    const fencedOnly = 'Example:\n```md\n### References\n- [1] example.md\n```'
    expect(splitReferences(fencedOnly)).toEqual({ body: fencedOnly, sources: [] })
  })

  test('an answer without a References heading has no sources', () => {
    expect(splitReferences('  Plain answer [1].  ')).toEqual({
      body: 'Plain answer [1].',
      sources: []
    })
  })
})

describe('conversationToEvalDataset', () => {
  test('keeps only complete LLM answers and counts what it skipped', () => {
    const messages = [
      user('/local Who founded Acme?'),
      assistant(CITED, { queryMode: 'local' }),
      user('What failed?'),
      assistant('Error: Failed to get response', { isError: true }),
      user('What stopped?'),
      assistant('Partial', { isAborted: true }),
      user('Context only?'),
      assistant('-----Entities-----', { aiGenerated: false }),
      user('Still thinking?'),
      assistant('<think>hmm', { isThinking: true, displayContent: '' }),
      { id: 's', role: 'system', content: 'Error loading message', isError: true } as MessageWithError,
      user('Reasoned?'),
      assistant('<think>steps</think>Final answer.', {
        thinkingContent: 'steps',
        displayContent: 'Final answer.'
      })
    ]
    const result = conversationToEvalDataset(messages, { project: 'acme' })
    expect(result.included).toBe(2)
    expect(result.skipped).toEqual({
      not_generated: 1,
      error: 1,
      stopped: 1,
      empty: 1,
      duplicate: 0
    })
    expect(result.dataset.test_cases).toEqual([
      {
        case_id: 'webui-001',
        // The /mode prefix is input syntax, not part of the question.
        question: 'Who founded Acme?',
        ground_truth: 'Alice founded Acme in 2019 [1].',
        project: 'acme',
        expected_sources: ['reports/acme.pdf', 'notes\\board.md']
      },
      {
        case_id: 'webui-002',
        question: 'Reasoned?',
        // Reasoning is not part of the ground truth.
        ground_truth: 'Final answer.',
        project: 'acme'
      }
    ])
  })

  test('a repeated question keeps its last answer, so case_ids stay unique', () => {
    const result = conversationToEvalDataset([
      user('Who founded Acme?'),
      assistant('First answer.'),
      user('Other question?'),
      assistant('Other answer.'),
      user('/mix  who   founded ACME?'),
      assistant('Second answer.')
    ])
    expect(result.skipped.duplicate).toBe(1)
    expect(result.dataset.test_cases.map((c) => [c.case_id, c.question, c.ground_truth])).toEqual([
      ['webui-001', 'Other question?', 'Other answer.'],
      ['webui-002', 'who   founded ACME?', 'Second answer.']
    ])
    expect(result.dataset.test_cases[0].project).toBe('lightrag_webui')
  })

  test('an answer that is only a References section is skipped as empty', () => {
    const result = conversationToEvalDataset([
      user('Sources?'),
      assistant('### References\n- [1] a.md')
    ])
    expect(result.included).toBe(0)
    expect(result.skipped.empty).toBe(1)
  })
})

describe('conversationToMarkdown', () => {
  test('writes each question with its mode, reasoning, answer and status', () => {
    const markdown = conversationToMarkdown(
      [
        user('/hybrid First line\nsecond line'),
        assistant('<think>plan</think>The answer.', {
          queryMode: 'hybrid',
          thinkingContent: 'plan',
          displayContent: 'The answer.',
          responseTime: 2.5
        }),
        user('Interrupted?'),
        assistant('Half an ans', { isAborted: true, queryMode: 'naive' }),
        user('Unanswered?')
      ],
      { exportedAt: new Date('2026-12-17T08:30:05Z') }
    )
    expect(markdown).toBe(
      [
        '# LightRAG conversation',
        '',
        'Exported 2026-12-17T08:30:05.000Z · 3 questions',
        '',
        '---',
        '',
        '## Question 1',
        '',
        '> First line',
        '> second line',
        '',
        '<sub>mode `hybrid` · 2.5s</sub>',
        '',
        '<details>',
        '<summary>Reasoning</summary>',
        '',
        'plan',
        '',
        '</details>',
        '',
        '### Answer',
        '',
        'The answer.',
        '',
        '---',
        '',
        '## Question 2',
        '',
        '> Interrupted?',
        '',
        '<sub>mode `naive`</sub>',
        '',
        '### Answer',
        '',
        'Half an ans',
        '',
        '_Stopped by the user; the answer may be incomplete._',
        '',
        '---',
        '',
        '## Question 3',
        '',
        '> Unanswered?',
        '',
        '### Answer',
        '',
        '_No answer._',
        ''
      ].join('\n')
    )
  })
})

test('file names carry the local export time and the format', () => {
  const at = new Date(2026, 11, 7, 9, 3, 5)
  expect(exportFileName('markdown', at)).toBe('lightrag-conversation-20261207-090305.md')
  expect(exportFileName('eval', at)).toBe('lightrag-eval-cases-20261207-090305.json')
})
