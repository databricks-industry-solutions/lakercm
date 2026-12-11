import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import RELAY_CUT from './fixtures/relay_stream_cut.json'
import ChatInterface from '../components/ChatInterface/ChatInterface'
import ReviewerAssistantPane from '../components/ReviewerAssistant/ReviewerAssistantPane'

// As a person sees it: the chat page and the reviewer pane rendered for
// real, on the real chatApi.js and @ag-ui/client HttpAgent, with only fetch
// stubbed (and getConversation, an axios call outside the stream).
//
// Pinned here, on both surfaces: a chat failure with no HTTP status shows
// relayFetch's fixed text with Try again, never the browser's own words, and
// nothing reaches the console. A cut after RUN_FINISHED keeps the answer.
//
// NOT pinned here: whether a partial answer stays in the bubble next to the
// error. That is the partial-answer rule, so these tests read the error text and
// the Try again button, not the whole bubble.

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

const UNREACHABLE =
  'The chat service could not be reached. Check your connection, or reload the page and sign in again.'
const CUT =
  'The connection to the chat service dropped before the answer finished. Try again in a moment.'
const ENDED = 'The chat service ended the answer before it finished. Try again, or see the app logs.'
const BROWSER_WORDS = ['Failed to fetch', 'network error']

const enc = new TextEncoder()
const PARTIAL_FRAMES = RELAY_CUT.browser.slice(
  0,
  RELAY_CUT.browser.lastIndexOf('data: {"type": "RUN_ERROR"')
)
const END_FRAMES =
  'data: {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": " waiting for review."}\n\n' +
  'data: {"type": "TEXT_MESSAGE_END", "messageId": "m1"}\n\n' +
  'data: {"type": "RUN_FINISHED", "threadId": "conv-1", "runId": "run-1"}\n\n'
const FULL_TEXT = `${RELAY_CUT.partial_text} waiting for review.`

// A 200 event stream: `bytes`, then `end` ('close' or an Error).
const streamAnswer = (bytes, end) =>
  new Response(
    new ReadableStream({
      start(controller) {
        if (bytes) controller.enqueue(enc.encode(bytes))
        setTimeout(() => (end === 'close' ? controller.close() : controller.error(end)), 5)
      },
    }),
    { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
  )
const failedToFetch = async () => {
  throw new TypeError('Failed to fetch')
}

const sendOnTheChatPage = async () => {
  const user = userEvent.setup()
  render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
  const box = screen.getByRole('textbox')
  await waitFor(() => expect(box).not.toBeDisabled())
  await user.type(box, 'how many documents wait for review?{Enter}')
  return { user, box }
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
  await user.type(screen.getByRole('textbox'), 'check this')
  await user.click(screen.getByRole('button', { name: 'Send' }))
  return { user, box: screen.getByRole('textbox') }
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

// The turn is over once the box takes input again.
const turnOver = async (box) => waitFor(() => expect(box).not.toBeDisabled())

const expectASilentConsole = () => {
  expect(console_.warn).not.toHaveBeenCalled()
  expect(console_.error).not.toHaveBeenCalled()
}

describe.each(SURFACES)('%s, no HTTP status', (_name, send) => {
  it.each([
    ['A1: fetch rejects', failedToFetch, UNREACHABLE],
    ['B1: the body read fails mid-reply', async () => streamAnswer(PARTIAL_FRAMES, new TypeError('network error')), CUT],
    ['C1: the body ends before the run does', async () => streamAnswer(PARTIAL_FRAMES, 'close'), ENDED],
  ])('%s: the fixed text with Try again, and nothing logged', async (_case, impl, text) => {
    vi.stubGlobal('fetch', vi.fn(impl))
    const { box } = await send()

    // The bubble's error is read through its hook: the surface's live
    // region carries the same text for screen readers.
    expect((await screen.findByTestId('msg-error-notice')).textContent.trim()).toBe(text)
    await turnOver(box)
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    for (const words of BROWSER_WORDS) expect(screen.queryByText(words, { exact: false })).toBeNull()
    expectASilentConsole()
  })

  it('B7: a cut after RUN_FINISHED keeps the whole answer, with no Try again', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => streamAnswer(PARTIAL_FRAMES + END_FRAMES, new TypeError('network error')))
    )
    const { box } = await send()

    expect(await screen.findByText(FULL_TEXT)).toBeInTheDocument()
    await turnOver(box)
    expect(screen.queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(screen.queryByText(CUT)).toBeNull()
    expectASilentConsole()
  })

  it('Try again after A1 sends the question again and shows the answer', async () => {
    const fetch_ = vi
      .fn()
      .mockImplementationOnce(failedToFetch)
      .mockImplementationOnce(async () => streamAnswer(PARTIAL_FRAMES + END_FRAMES, 'close'))
    vi.stubGlobal('fetch', fetch_)
    const { user, box } = await send()
    expect((await screen.findByTestId('msg-error-notice')).textContent.trim()).toBe(UNREACHABLE)
    await turnOver(box)

    await user.click(screen.getByRole('button', { name: 'Try again' }))

    expect(await screen.findByText(FULL_TEXT)).toBeInTheDocument()
    await turnOver(box)
    expect(fetch_).toHaveBeenCalledTimes(2)
    expectASilentConsole()
  })
})
