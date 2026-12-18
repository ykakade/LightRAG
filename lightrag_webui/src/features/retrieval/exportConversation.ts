import type { QueryMode } from '@/api/lightrag'
import type { MessageWithError } from '@/types/retrieval'
import { SUPPORTED_QUERY_MODES } from '@/features/retrieval/queryInput'

/**
 * Turn a Retrieval conversation into a file the user can keep.
 *
 * Two formats:
 * - `markdown`: a readable transcript (questions, answers, reasoning, timing),
 *   for sharing an answer or filing it with a bug report.
 * - `eval`: a dataset in the shape `lightrag/evaluation/eval_rag_quality.py`
 *   loads (`{"test_cases": [{question, ground_truth, ...}]}`), so answers a
 *   user has checked by hand become regression cases. Only completed answers
 *   written by the LLM qualify: an errored, stopped or context-only reply is
 *   not a ground truth. The documents the answer cites in its `References`
 *   section become `expected_sources`.
 *
 * Everything here is pure; the component only downloads the returned text.
 */

export type ConversationExportFormat = 'markdown' | 'eval'

export type TurnStatus =
  /** A complete answer written by the LLM. */
  | 'answered'
  /** Text the LLM did not write: context-only / prompt-only debug output or a canned reply. */
  | 'not_generated'
  | 'error'
  | 'stopped'
  /** No answer text: still streaming, or the assistant message is missing. */
  | 'empty'

export interface ConversationTurn {
  /** The question as sent, without a `/mode ` prefix. */
  question: string
  /** The question exactly as typed. */
  displayedQuestion: string
  /** The mode the answer was produced with, when known. */
  mode?: QueryMode
  /** Answer text without `<think>` reasoning. */
  answer: string
  thinking?: string
  responseTime?: number | null
  status: TurnStatus
}

const THINK_BLOCK = /<think>[\s\S]*?<\/think>/g

const splitModePrefix = (input: string): { query: string; mode?: QueryMode } => {
  const match = input.match(/^\/(\w+)\s+([\s\S]+)/)
  if (match && SUPPORTED_QUERY_MODES.includes(match[1] as QueryMode)) {
    return { query: match[2].trim(), mode: match[1] as QueryMode }
  }
  return { query: input.trim() }
}

const answerText = (message: MessageWithError): string => {
  if (message.displayContent !== undefined && message.displayContent !== null) {
    return message.displayContent.trim()
  }
  // A dangling `<think>` (stopped mid-reasoning) leaves no answer text.
  const withoutThinking = message.content.replace(THINK_BLOCK, '')
  const open = withoutThinking.indexOf('<think>')
  return (open >= 0 ? withoutThinking.slice(0, open) : withoutThinking).trim()
}

const turnStatus = (answer: MessageWithError | undefined, text: string): TurnStatus => {
  if (!answer) return 'empty'
  if (answer.isAborted) return 'stopped'
  if (answer.isError) return 'error'
  if (answer.isThinking || !text) return 'empty'
  if (answer.aiGenerated === false) return 'not_generated'
  return 'answered'
}

/**
 * Pair each user message with the assistant message that follows it. System
 * messages (restore placeholders) and assistant messages without a question
 * are skipped.
 */
export function conversationTurns(messages: readonly MessageWithError[]): ConversationTurn[] {
  const turns: ConversationTurn[] = []
  for (let i = 0; i < messages.length; i++) {
    const message = messages[i]
    if (message.role !== 'user') continue
    const next = messages[i + 1]
    const answer = next?.role === 'assistant' ? next : undefined
    const { query, mode: prefixMode } = splitModePrefix(message.content)
    const text = answer ? answerText(answer) : ''
    turns.push({
      question: query,
      displayedQuestion: message.content,
      mode: answer?.queryMode ?? prefixMode,
      answer: text,
      thinking: answer?.thinkingContent?.trim() || undefined,
      responseTime: answer?.responseTime,
      status: turnStatus(answer, text)
    })
  }
  return turns
}

/** Matches the heading the query prompts ask for (`### References`). */
const REFERENCES_HEADING = /^\s{0,3}#{1,6}\s*references\s*:?\s*$/i
/** `- [1] Title`, `* [1] Title`, `1. [1] Title` or `[1] Title`. */
const REFERENCE_ITEM = /^\s*(?:[-*+]|\d+[.)])?\s*\[\^?\s*\d+\s*\]\s*(.+?)\s*$/
const HEADING = /^\s{0,3}#{1,6}\s/

export interface SplitAnswer {
  /** The answer without its trailing References section. */
  body: string
  /** Document titles cited in the References section, deduplicated, in order. */
  sources: string[]
}

/**
 * Split the trailing `References` section off an answer. The LAST such
 * heading wins, so an answer that discusses "references" earlier keeps that
 * text. Without a heading the answer is returned whole with no sources.
 */
export function splitReferences(answer: string): SplitAnswer {
  const lines = answer.split(/\r?\n/)
  let headingIndex = -1
  let inFence = false
  lines.forEach((line, index) => {
    if (/^\s*(```|~~~)/.test(line)) inFence = !inFence
    else if (!inFence && REFERENCES_HEADING.test(line)) headingIndex = index
  })
  if (headingIndex < 0) return { body: answer.trim(), sources: [] }

  const sources: string[] = []
  for (const line of lines.slice(headingIndex + 1)) {
    if (HEADING.test(line)) break
    const match = line.match(REFERENCE_ITEM)
    if (!match) continue
    const title = match[1].replace(/^\*\*(.+)\*\*$/, '$1').trim()
    if (title && !sources.includes(title)) sources.push(title)
  }
  return { body: lines.slice(0, headingIndex).join('\n').trim(), sources }
}

const pad = (value: number): string => String(value).padStart(2, '0')

/** `20261217-093005`, in local time, for file names. */
export function exportTimestamp(date: Date): string {
  return (
    `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-` +
    `${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`
  )
}

export function exportFileName(format: ConversationExportFormat, date: Date): string {
  const stamp = exportTimestamp(date)
  return format === 'eval'
    ? `lightrag-eval-cases-${stamp}.json`
    : `lightrag-conversation-${stamp}.md`
}

const STATUS_NOTES: Record<Exclude<TurnStatus, 'answered'>, string> = {
  not_generated: '_Not written by the LLM (retrieved context, prompt, or a fixed reply)._',
  error: '_The query failed._',
  stopped: '_Stopped by the user; the answer may be incomplete._',
  empty: '_No answer._'
}

/** Quote every line, so a multi-line question stays one block quote. */
const blockQuote = (text: string): string =>
  text
    .split(/\r?\n/)
    .map((line) => (line ? `> ${line}` : '>'))
    .join('\n')

export interface MarkdownExportOptions {
  exportedAt: Date
  title?: string
}

export function conversationToMarkdown(
  messages: readonly MessageWithError[],
  { exportedAt, title = 'LightRAG conversation' }: MarkdownExportOptions
): string {
  const turns = conversationTurns(messages)
  const out: string[] = [
    `# ${title}`,
    '',
    `Exported ${exportedAt.toISOString()} · ${turns.length} ${turns.length === 1 ? 'question' : 'questions'}`
  ]
  turns.forEach((turn, index) => {
    const meta: string[] = []
    if (turn.mode) meta.push(`mode \`${turn.mode}\``)
    if (typeof turn.responseTime === 'number' && turn.responseTime > 0) {
      meta.push(`${turn.responseTime}s`)
    }
    out.push('', '---', '', `## Question ${index + 1}`, '', blockQuote(turn.question))
    if (meta.length) out.push('', `<sub>${meta.join(' · ')}</sub>`)
    if (turn.thinking) {
      out.push('', '<details>', '<summary>Reasoning</summary>', '', turn.thinking, '', '</details>')
    }
    out.push('', '### Answer', '')
    if (turn.answer) out.push(turn.answer)
    if (turn.status !== 'answered') {
      if (turn.answer) out.push('')
      out.push(STATUS_NOTES[turn.status])
    }
  })
  return out.join('\n') + '\n'
}

export interface EvalTestCase {
  case_id: string
  question: string
  ground_truth: string
  project: string
  expected_sources?: string[]
}

export interface EvalExport {
  dataset: { test_cases: EvalTestCase[] }
  included: number
  /** Questions left out, by reason. */
  skipped: Record<Exclude<TurnStatus, 'answered'> | 'duplicate', number>
}

export interface EvalExportOptions {
  /** Written to every case's `project` field. */
  project?: string
}

/**
 * Build an evaluation dataset from the answered questions. A question asked
 * more than once keeps its LAST answer (the one the user saw most recently),
 * so `case_id`s stay unique and the dataset has one ground truth per question.
 */
export function conversationToEvalDataset(
  messages: readonly MessageWithError[],
  { project = 'lightrag_webui' }: EvalExportOptions = {}
): EvalExport {
  const skipped: EvalExport['skipped'] = {
    not_generated: 0,
    error: 0,
    stopped: 0,
    empty: 0,
    duplicate: 0
  }
  const byQuestion = new Map<string, { question: string; body: string; sources: string[] }>()
  for (const turn of conversationTurns(messages)) {
    if (turn.status !== 'answered') {
      skipped[turn.status] += 1
      continue
    }
    const { body, sources } = splitReferences(turn.answer)
    if (!body || !turn.question) {
      skipped.empty += 1
      continue
    }
    const key = turn.question.replace(/\s+/g, ' ').trim().toLowerCase()
    if (byQuestion.has(key)) {
      skipped.duplicate += 1
      byQuestion.delete(key) // re-insert so the case order follows the last answer
    }
    byQuestion.set(key, { question: turn.question, body, sources })
  }

  const testCases = [...byQuestion.values()].map(({ question, body, sources }, index) => {
    const testCase: EvalTestCase = {
      case_id: `webui-${String(index + 1).padStart(3, '0')}`,
      question,
      ground_truth: body,
      project
    }
    if (sources.length) testCase.expected_sources = sources
    return testCase
  })
  return { dataset: { test_cases: testCases }, included: testCases.length, skipped }
}

/** Start a browser download of `text`. */
export function downloadTextFile(fileName: string, text: string, mimeType: string): void {
  const blob = new Blob([text], { type: `${mimeType};charset=utf-8` })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = fileName
  anchor.style.display = 'none'
  document.body.appendChild(anchor)
  try {
    anchor.click()
  } finally {
    anchor.remove()
    // Revoke after the click has been dispatched; some browsers read the URL
    // asynchronously.
    setTimeout(() => URL.revokeObjectURL(url), 0)
  }
}
