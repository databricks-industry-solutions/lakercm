import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import RELAY_CUT from '../../api/fixtures/relay_stream_cut.json'
import ChatInterface from '../ChatInterface/ChatInterface'
import ReviewerAssistantPane from '../ReviewerAssistant/ReviewerAssistantPane'

// A reply cut after part of the answer keeps that part, marked
// "Incomplete answer", with the error in a notice under it. The rule depends on the bubble's state, not on the error's
// code; an error with nothing shown yet is the error bubble it always was.
//
// Both chat surfaces rendered for real, on the REAL chatApi.js and
// @ag-ui/client HttpAgent. Only fetch is stubbed (and getConversation, an
// axios call outside the stream).
//
// The kept partial isn't saved: no assistant row is written for a turn without
// RUN_FINISHED, so after a reload it's gone. That's expected (backend work,
// out of scope).

vi.mock('../../api/chatApi', async (importOriginal) => ({
  ...(await importOriginal()),
  getConversation: vi.fn().mockResolvedValue({ messages: [] }),
}))
vi.mock('../../api/lakeRcmApi', () => ({
  recordDocumentProposal: vi.fn().mockResolvedValue({ id: 'p1' }),
  setProposalDisposition: vi.fn().mockResolvedValue({}),
  saveDocumentNotes: vi.fn().mockResolvedValue({}),
  getDocumentNotes: vi.fn().mockResolvedValue({ note_text: '' }),
}))
vi.mock('../../hooks/useLiveTranscription', () => ({
  useLiveTranscription: () => ({
    isRecording: false,
    start: () => {},
    stop: async () => '',
    committedPhrases: [],
    interimText: '',
    error: null,
    supported: false,
  }),
}))

const STOPPED = 'The assistant stopped before finishing. See the app logs.'
const UNREACHABLE = 'The assistant could not be reached. See the app logs.'
// relayFetch's text for a body cut on the browser's hop (chatApi.js
// guardRunStream turns the failed body read into relay_stream_cut).
const CUT = 'The connection to the chat service dropped before the answer finished. Try again in a moment.'
const PARTIAL = RELAY_CUT.partial_text

const frame = (event) => `data: ${JSON.stringify(event)}\n\n`
const RUN_STARTED = frame({ type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-1' })
const TRACE = frame({
  type: 'RAW',
  event: { event: 'on_custom_event', name: 'trace_marker', data: { trace_id: 'tr-123' } },
})
const text = (messageId, delta) =>
  frame({ type: 'TEXT_MESSAGE_START', messageId, role: 'assistant' }) +
  frame({ type: 'TEXT_MESSAGE_CONTENT', messageId, delta })
const runError = (message, code) => frame({ type: 'RUN_ERROR', message, code })

// The relay's bytes for a cut after a partial answer, with a trace marker
// right after RUN_STARTED (so thumbs would show if nothing hid them).
const [N36_START, ...N36_REST] = RELAY_CUT.browser.split(/(?<=\n\n)/)
const N36_CUT = N36_START + TRACE + N36_REST.join('')
// The frames the relay sent before its RUN_ERROR. In the real cut below the
// browser's body read then fails, and relayFetch's guard ends the run.
const N36_PARTIAL = N36_REST.join('').slice(0, N36_REST.join('').lastIndexOf('data: {"type": "RUN_ERROR"'))

const ANSWER_TEXT = 'Second answer.'
const ANSWER =
  frame({ type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-2' }) +
  text('m2', ANSWER_TEXT) +
  frame({ type: 'TEXT_MESSAGE_END', messageId: 'm2' }) +
  frame({ type: 'RUN_FINISHED', threadId: 'conv-1', runId: 'run-2' })

const sse = (bytes) =>
  new Response(bytes, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
const answering = (...bodies) => {
  const fetch_ = vi.fn()
  for (const body of bodies) fetch_.mockImplementationOnce(async () => sse(body))
  return fetch_
}
// A 200 event stream that sends `bytes`, then fails the body read the way a
// browser does when the connection drops (Chrome: TypeError "network error").
const cutByTheBrowser = (bytes) =>
  new Response(
    new ReadableStream({
      start(controller) {
        controller.enqueue(new TextEncoder().encode(bytes))
        setTimeout(() => controller.error(new TypeError('network error')), 5)
      },
    }),
    { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
  )

const sendOnTheChatPage = async () => {
  const user = userEvent.setup()
  render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
  const box = screen.getByRole('textbox')
  await waitFor(() => expect(box).not.toBeDisabled())
  await user.type(box, 'how many documents wait for review?{Enter}')
  await waitFor(() => expect(box).not.toBeDisabled())
  return user
}
const sendInThePane = async () => {
  const user = userEvent.setup()
  render(
    <ReviewerAssistantPane
      documentId="doc-1"
      currentUser={{ workspace_host: '', experiment_id: '', transcription_available: false }}
      onClose={() => {}}
      fieldLabelForKey={(k) => k}
    />
  )
  const box = screen.getByRole('textbox')
  await user.type(box, 'check this')
  await user.click(screen.getByRole('button', { name: 'Send' }))
  await waitFor(() => expect(box).not.toBeDisabled())
  return user
}
const SURFACES = [
  ['the chat page (ChatInterface)', sendOnTheChatPage],
  ['the reviewer pane (ReviewerAssistantPane)', sendInThePane],
]

let console_
beforeAll(() => {
  // jsdom has no layout; the chat surfaces scroll their lists as text arrives.
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})
beforeEach(() => {
  vi.unstubAllGlobals()
  window.localStorage.clear()
  console_ = {
    warn: vi.spyOn(console, 'warn').mockImplementation(() => {}),
    error: vi.spyOn(console, 'error').mockImplementation(() => {}),
  }
})
afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

const lastAssistantBubble = () => {
  const all = document.querySelectorAll('.msg--assistant')
  return all[all.length - 1]
}
const liveRegion = () => screen.getByTestId('chat-error-live')
const expectNoThumbs = () => {
  expect(screen.queryByRole('button', { name: 'Mark response helpful' })).toBeNull()
  expect(screen.queryByRole('button', { name: 'Mark response not helpful' })).toBeNull()
}
const expectASilentConsole = () => {
  expect(console_.warn).not.toHaveBeenCalled()
  expect(console_.error).not.toHaveBeenCalled()
}

describe.each(SURFACES)('%s', (_name, send) => {
  // Case 1, with the relay's frame and with a real cut on the browser's
  // hop, which relayFetch's guard reports as relay_stream_cut.
  it.each([
    ['the relay N36 frame', () => sse(N36_CUT), STOPPED],
    ['a browser cut through N45 relay_stream_cut', () => cutByTheBrowser(N36_START + TRACE + N36_PARTIAL), CUT],
  ])('tokens then an error (%s): the partial stays, marked incomplete, with the notice under it', async (_c, respond, errorText) => {
    vi.stubGlobal('fetch', vi.fn().mockImplementationOnce(async () => respond()))
    await send()

    const bubble = lastAssistantBubble()
    expect(bubble).toHaveClass('msg--error')
    expect(within(bubble).getByText(PARTIAL)).toBeInTheDocument()
    expect(within(bubble).getByTestId('msg-incomplete-tag')).toHaveTextContent('Incomplete answer')
    const notice = within(bubble).getByTestId('msg-error-notice')
    expect(notice.textContent).toBe(errorText)
    expect(bubble.querySelector('.msg__markdown').contains(notice)).toBe(false)
    expect(bubble.querySelector('.msg__markdown').textContent).not.toContain(errorText)
    // Reading order: the tag, the partial text, the notice, Try again.
    const order = [...bubble.querySelectorAll('[data-testid], .msg__markdown, .msg__retry-btn')].map(
      (el) => el.dataset.testid || el.className
    )
    expect(order).toEqual(['msg-incomplete-tag', 'msg__markdown', 'msg-error-notice', 'msg__retry-btn'])
    const retry = within(bubble).getByRole('button', { name: 'Try again' })
    expect(retry).toHaveAttribute('aria-describedby', `${within(bubble).getByTestId('msg-incomplete-tag').id} ${notice.id}`)
    expect(notice.id).not.toBe('')
    // A trace marker came first, and still no thumbs; copy stays.
    expectNoThumbs()
    expect(within(bubble).getByRole('button', { name: 'Copy response' })).toBeInTheDocument()
    expect(liveRegion().textContent).toBe(`Incomplete answer. ${errorText}`)
    expect(liveRegion()).toHaveAttribute('aria-live', 'polite')
    expect(document.querySelector('[role="alert"]')).toBeNull()
    expectASilentConsole()
  })

  // Case 2: nothing shown before the error. The bubble is today's error
  // bubble, plus no thumbs, the error class, the live region.
  it('an error with no tokens is the error bubble it was', async () => {
    vi.stubGlobal('fetch', answering(RUN_STARTED + TRACE + runError(UNREACHABLE, 'agent_unreachable')))
    await send()

    const bubble = lastAssistantBubble()
    expect(bubble).toHaveClass('msg--error')
    const markdown = bubble.querySelector('.msg__markdown')
    expect(markdown.textContent.trim()).toBe(UNREACHABLE)
    expect(within(bubble).getByTestId('msg-error-notice')).toBe(markdown)
    expect(within(bubble).queryByTestId('msg-incomplete-tag')).toBeNull()
    expect(bubble.querySelector('.msg__error-notice')).toBeNull()
    const retry = within(bubble).getByRole('button', { name: 'Try again' })
    expect(retry).toHaveAttribute('aria-describedby', markdown.id)
    expectNoThumbs()
    expect(within(bubble).getByRole('button', { name: 'Copy response' })).toBeInTheDocument()
    expect(liveRegion().textContent).toBe(UNREACHABLE)
    expectASilentConsole()
  })

  // Case 3: the card whose result arrived stays done; the one in flight at
  // the cut shows Stopped (not spinning, not done).
  it('a tool running at the cut shows Stopped', async () => {
    const tools =
      RUN_STARTED +
      frame({ type: 'TOOL_CALL_START', toolCallId: 'tc1', toolCallName: 'search_documents' }) +
      frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc1', delta: '{}' }) +
      frame({ type: 'TOOL_CALL_END', toolCallId: 'tc1' }) +
      frame({ type: 'TOOL_CALL_RESULT', messageId: 'r1', toolCallId: 'tc1', content: '[]', role: 'tool' }) +
      frame({ type: 'TOOL_CALL_START', toolCallId: 'tc2', toolCallName: 'get_document_details' }) +
      frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc2', delta: '{}' }) +
      runError(STOPPED, 'agent_stream_cut')
    vi.stubGlobal('fetch', answering(tools))
    await send()

    const bubble = lastAssistantBubble()
    const cards = bubble.querySelectorAll('.tool-card')
    expect(cards).toHaveLength(2)
    expect(cards[0]).toHaveClass('tool-card--done')
    expect(cards[1]).toHaveClass('tool-card--stopped')
    expect(within(cards[1]).getByText('Stopped')).toBeInTheDocument()
    expect(within(cards[0]).queryByText('Stopped')).toBeNull()
    expect(bubble.querySelector('.tool-card--running, .tool-card__spinner')).toBeNull()
    // Tool cards alone count as a partial answer.
    expect(within(bubble).getByTestId('msg-incomplete-tag')).toBeInTheDocument()
    expect(within(bubble).getByTestId('msg-error-notice').textContent).toBe(STOPPED)
    expectASilentConsole()
  })

  // Case 4: an open table or code fence in the partial can't swallow the
  // notice, because the notice isn't part of the markdown string.
  it.each([
    ['an open table', '| Status | Count |\n|---|---|\n| waiting | 12 |\n| held', 'table'],
    ['an open code fence', 'The query:\n\n```sql\nSELECT count(*)\nFROM documents', 'pre'],
  ])('a partial that ends inside %s: the notice is outside it and visible', async (_c, partial, tag) => {
    vi.stubGlobal('fetch', answering(RUN_STARTED + text('m1', partial) + runError(STOPPED, 'agent_stream_cut')))
    await send()

    const bubble = lastAssistantBubble()
    const block = bubble.querySelector(`.msg__markdown ${tag}`)
    expect(block).not.toBeNull()
    const notice = within(bubble).getByTestId('msg-error-notice')
    expect(notice).toBeVisible()
    expect(notice.textContent).toBe(STOPPED)
    expect(notice.closest('table, pre, code, ul, ol')).toBeNull()
    expect(block.textContent).not.toContain(STOPPED)
    expect(bubble.querySelector('.msg__markdown').textContent).not.toContain(STOPPED)
    expect(within(bubble).getByTestId('msg-incomplete-tag')).toBeVisible()
  })

  // Case 5: Try again sends the question again as a new turn; the old bubble
  // keeps what it shows but loses its button.
  it('after Try again, the old bubble keeps its partial answer and has no button', async () => {
    const fetch_ = answering(N36_CUT, ANSWER)
    vi.stubGlobal('fetch', fetch_)
    const user = await send()
    const old = lastAssistantBubble()
    expect(liveRegion().textContent).toBe(`Incomplete answer. ${STOPPED}`)

    await user.click(within(old).getByRole('button', { name: 'Try again' }))

    expect(await screen.findByText(ANSWER_TEXT)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('textbox')).not.toBeDisabled())
    expect(fetch_).toHaveBeenCalledTimes(2)
    expect(within(old).queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(within(old).getByText(PARTIAL)).toBeInTheDocument()
    expect(within(old).getByTestId('msg-error-notice').textContent).toBe(STOPPED)
    // The new turn cleared the announcement and the answer has no error.
    expect(liveRegion().textContent).toBe('')
    expect(lastAssistantBubble()).not.toHaveClass('msg--error')
    expectASilentConsole()
  })

  // Case 5, keyboard: Try again goes away under the focus, so
  // focus would fall to the body with the composer disabled. When the new
  // turn ends, the composer has it.
  it('Try again from the keyboard: the composer has focus once the answer is in', async () => {
    vi.stubGlobal('fetch', answering(N36_CUT, ANSWER))
    const user = await send()
    const retry = within(lastAssistantBubble()).getByRole('button', { name: 'Try again' })
    retry.focus()
    expect(retry).toHaveFocus()

    await user.keyboard('{Enter}')

    expect(await screen.findByText(ANSWER_TEXT)).toBeInTheDocument()
    const box = screen.getByRole('textbox')
    await waitFor(() => expect(box).not.toBeDisabled())
    await waitFor(() => expect(box).toHaveFocus())
  })

  // Case 5, the guard: focus the user put somewhere else during the turn
  // stays there.
  it('Try again, then the user moves focus during the turn: focus stays where they put it', async () => {
    let answer
    const fetch_ = vi
      .fn()
      .mockImplementationOnce(async () => sse(N36_CUT))
      .mockImplementationOnce(() => new Promise((resolve) => (answer = resolve)))
    vi.stubGlobal('fetch', fetch_)
    const user = await send()
    const old = lastAssistantBubble()
    within(old).getByRole('button', { name: 'Try again' }).focus()
    await user.keyboard('{Enter}')
    await waitFor(() => expect(fetch_).toHaveBeenCalledTimes(2))
    const copy = within(old).getByRole('button', { name: 'Copy response' })
    copy.focus()

    answer(sse(ANSWER))

    expect(await screen.findByText(ANSWER_TEXT)).toBeInTheDocument()
    await waitFor(() => expect(screen.getByRole('textbox')).not.toBeDisabled())
    expect(copy).toHaveFocus()
  })
})

// The pane takes no focus when it opens (the chat page's history load already
// focuses its composer, ChatInterface.jsx loadHistory).
it('the reviewer pane takes no focus on mount', async () => {
  render(
    <ReviewerAssistantPane
      documentId="doc-1"
      currentUser={{ workspace_host: '', experiment_id: '', transcription_available: false }}
      onClose={() => {}}
      fieldLabelForKey={(k) => k}
    />
  )
  await waitFor(() => expect(screen.getByRole('textbox')).not.toBeDisabled())
  expect(document.activeElement).toBe(document.body)
})
