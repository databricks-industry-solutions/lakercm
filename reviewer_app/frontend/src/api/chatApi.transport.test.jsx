import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import RELAY_CUT from './fixtures/relay_stream_cut.json'
import ChatInterface from '../components/ChatInterface/ChatInterface'
import ReviewerAssistantPane from '../components/ReviewerAssistant/ReviewerAssistantPane'

// What the chat surfaces show when the agent's stream fails on the
// network after the reviewer app has already answered 200 (a read timeout, or
// the agent's stream cut mid-turn by a crash or a roll).
//
// The relay (routes/chat.py stream_upstream) now ends the stream with its own
// RUN_ERROR frame. RELAY_CUT.browser holds its exact bytes for a cut after a
// partial answer; reviewer_app/tests/test_agent_relay_transport_errors.py
// checks the relay sends them.
//
// Everything below runs the REAL chatApi.js and the real @ag-ui/client
// HttpAgent. Only fetch is stubbed (and, for the page, getConversation, an
// axios call that has nothing to do with the stream).
//
// Pinned here, on both surfaces:
//   * the relay's bytes give the partial text, then ONE error with the fixed
//     text, then done, and nothing on the console;
//   * the page and the pane show that text in the error bubble with Try again.
//     The partial text stays in the bubble, marked "Incomplete
//     answer", with the text in a notice under it. It's gone after a reload:
//     no row is saved for a turn without RUN_FINISHED;
//   * without the relay's frame the cut is blamed on the wrong hop: the
//     browser's own body error ("network error", Chrome's wording, with a
//     console error) instead of relayFetch's relay_stream_cut text.

vi.mock('./chatApi', async (importOriginal) => ({
  ...(await importOriginal()),
  getConversation: vi.fn().mockResolvedValue({ messages: [] }),
}))
vi.mock('./lakeRcmApi', () => ({
  recordDocumentProposal: vi.fn().mockResolvedValue({ id: 'p1' }),
  setProposalDisposition: vi.fn().mockResolvedValue({}),
  saveDocumentNotes: vi.fn().mockResolvedValue({}),
  getDocumentNotes: vi.fn().mockResolvedValue({ note_text: '' }),
}))
vi.mock('../hooks/useLiveTranscription', () => ({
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

const STOPPED_TEXT = 'The assistant stopped before finishing. See the app logs.'
const UNREACHABLE_TEXT = 'The assistant could not be reached. See the app logs.'
const PARTIAL = RELAY_CUT.partial_text

const enc = new TextEncoder()

const answerWithBytes = (bytes) =>
  vi.fn(
    async () =>
      new Response(bytes, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
  )

// The relay sent the partial frames, then uvicorn dropped the
// connection. The browser's body read rejects; Chrome says "network error".
const cutByTheBrowser = (bytes) =>
  vi.fn(
    async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(enc.encode(bytes))
            setTimeout(() => controller.error(new TypeError('network error')), 5)
          },
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
      )
  )

// The frames the relay forwarded before its RUN_ERROR.
const BEFORE_THE_FRAME = RELAY_CUT.browser.slice(
  0,
  RELAY_CUT.browser.lastIndexOf('data: {"type": "RUN_ERROR"')
)

const collect = async (iterable) => {
  const out = []
  for await (const event of iterable) out.push(event)
  return out
}

// A fresh module per adapter test, so each one gets its own HttpAgent.
const loadApi = async () => {
  vi.resetModules()
  return import('./chatApi')
}

const SURFACES = [
  ['streamChatAGUI', (api) => api.streamChatAGUI('conv-1', 'hi', undefined, 'auto')],
  [
    'streamReviewerAgent',
    (api) => api.streamReviewerAgent('conv-1', 'hi', 'doc-1', undefined, 'auto'),
  ],
]

const spyOnConsole = () => ({
  warn: vi.spyOn(console, 'warn').mockImplementation(() => {}),
  error: vi.spyOn(console, 'error').mockImplementation(() => {}),
})

beforeAll(() => {
  // jsdom has no layout; the chat surfaces scroll their lists as text arrives.
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})

beforeEach(() => {
  vi.unstubAllGlobals()
  window.localStorage.clear()
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('the relay frame for a stream cut mid-turn', () => {
  it('ends with one RUN_ERROR carrying the fixed text and the code', () => {
    expect(RELAY_CUT.code).toBe('agent_stream_cut')
    expect(RELAY_CUT.browser.endsWith('\n\n')).toBe(true)
    const frames = RELAY_CUT.browser.split('\n\n').filter(Boolean)
    const last = JSON.parse(frames[frames.length - 1].slice('data: '.length))
    expect(last).toEqual({ type: 'RUN_ERROR', message: STOPPED_TEXT, code: 'agent_stream_cut' })
    expect(frames.filter((f) => f.includes('"RUN_ERROR"'))).toHaveLength(1)
    expect(BEFORE_THE_FRAME).toContain(PARTIAL)
  })
})

describe.each(SURFACES)('%s: a transport error on the relay', (_name, run) => {
  it('yields the partial text, then one error with the fixed text, and logs nothing', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(RELAY_CUT.browser))
    const events = await collect(run(await loadApi()))

    expect(events).toEqual([
      { type: 'durability', state: 'durable', reason: null },
      { type: 'message_start', message_id: 'm1' },
      { type: 'token', content: PARTIAL },
      { type: 'error', content: STOPPED_TEXT },
      { type: 'done' },
    ])
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })

  it('yields the unreachable text when the agent was never reached', async () => {
    const console_ = spyOnConsole()
    const frame = `data: ${JSON.stringify({
      type: 'RUN_ERROR',
      message: UNREACHABLE_TEXT,
      code: 'agent_unreachable',
    })}\n\n`
    vi.stubGlobal('fetch', answerWithBytes(frame))
    const events = await collect(run(await loadApi()))

    expect(events).toEqual([{ type: 'error', content: UNREACHABLE_TEXT }, { type: 'done' }])
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })

  // relayFetch's guard gives this cut a fixed text, one that blames the hop
  // from the browser to the chat service, not the browser's own error
  // ("network error", with a console error).
  const RELAY_STREAM_CUT_TEXT =
    'The connection to the chat service dropped before the answer finished. Try again in a moment.'

  it("blames the browser's hop without the relay's frame (why the relay sends one)", async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', cutByTheBrowser(BEFORE_THE_FRAME))
    const events = await collect(run(await loadApi()))

    // The complete frames before the cut still go through, then the error.
    expect(events.slice(-3)).toEqual([
      { type: 'token', content: PARTIAL },
      { type: 'error', content: RELAY_STREAM_CUT_TEXT },
      { type: 'done' },
    ])
    expect(events.slice(-2)[0].content).not.toBe(STOPPED_TEXT)
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })
})

// The upstream ended with bytes after its last blank line, then the relay's
// HTTP client failed to close. The relay holds that tail until cleanup
// succeeds, so its RUN_ERROR comes right after the complete frames.
const CLOSE_FAILS = RELAY_CUT.close_fails
const RUN_ERROR_AT = CLOSE_FAILS.browser.lastIndexOf('data: {"type": "RUN_ERROR"')
// What the relay sent before that fix: the tail, then the RUN_ERROR glued on.
const TAIL_THEN_FRAME =
  CLOSE_FAILS.browser.slice(0, RUN_ERROR_AT) +
  CLOSE_FAILS.tail +
  CLOSE_FAILS.browser.slice(RUN_ERROR_AT)

describe.each(SURFACES)('%s: a relay cleanup failure after an unfinished tail', (_name, run) => {
  it('yields the partial text, then the fixed text, and logs nothing', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(CLOSE_FAILS.browser))
    const events = await collect(run(await loadApi()))

    expect(events.slice(-3)).toEqual([
      { type: 'token', content: PARTIAL },
      { type: 'error', content: STOPPED_TEXT },
      { type: 'done' },
    ])
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })

  it('showed a JSON syntax error when the frame was glued to the tail (why it is held)', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(TAIL_THEN_FRAME))
    const events = await collect(run(await loadApi()))

    const errors = events.filter((e) => e.type === 'error')
    expect(errors).toHaveLength(1)
    expect(errors[0].content).not.toBe(STOPPED_TEXT)
    expect(errors[0].content).toMatch(/JSON/)
    expect(console_.error).toHaveBeenCalled()
  })
})

// The bubble, as a person sees it: the page and the pane rendered for real, on
// the real adapter, with the relay's bytes coming back from fetch.
const expectTheFixedTextWithTryAgain = async () => {
  expect((await screen.findByTestId('msg-error-notice')).textContent).toBe(STOPPED_TEXT)
  expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
  // Kept, marked incomplete, with the notice under it (not inside
  // the markdown). It's gone after a reload: no row is saved for a turn
  // without RUN_FINISHED.
  expect(screen.getByText(PARTIAL)).toBeInTheDocument()
  expect(screen.getByTestId('msg-incomplete-tag')).toHaveTextContent('Incomplete answer')
}

describe('the chat page (ChatInterface) on a stream cut mid-turn', () => {
  it('shows the fixed text in the error bubble with Try again, and logs nothing', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(RELAY_CUT.browser))
    const user = userEvent.setup()
    render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
    const box = screen.getByRole('textbox')
    await waitFor(() => expect(box).not.toBeDisabled())
    await user.type(box, 'show the queue{Enter}')
    await waitFor(() => expect(box).not.toBeDisabled())

    await expectTheFixedTextWithTryAgain()
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })
})

describe('the reviewer pane (ReviewerAssistantPane) on a stream cut mid-turn', () => {
  it('shows the fixed text in the error bubble with Try again, and logs nothing', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(RELAY_CUT.browser))
    const user = userEvent.setup()
    render(
      <ReviewerAssistantPane
        documentId="doc-1"
        currentUser={{ workspace_host: '', experiment_id: '', transcription_available: false }}
        onClose={() => {}}
        fieldLabelForKey={(k) => k}
      />
    )
    await user.type(screen.getByRole('textbox'), 'check this')
    await user.click(screen.getByRole('button', { name: 'Send' }))

    await expectTheFixedTextWithTryAgain()
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })
})
