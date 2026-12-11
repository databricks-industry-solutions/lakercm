import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ChatInterface from '../components/ChatInterface/ChatInterface'
import ReviewerAssistantPane from '../components/ReviewerAssistant/ReviewerAssistantPane'

// What the chat surfaces show when /api/copilotkit itself answers a
// non-2xx status (the reviewer app's own error, or the Databricks Apps proxy's
// error page in front of it). The bubble never shows
// "HTTP <status>: <the whole body>". It shows a fixed text for the status
// class, with Try again (relayFetch in chatApi.js; chatApi.test.jsx pins every
// status case at the adapter).
//
// The page and the pane are rendered for real, on the REAL chatApi.js and the
// real @ag-ui/client HttpAgent. Only fetch is stubbed (and getConversation, an
// axios call that has nothing to do with the stream). The module mocks below
// are why this is its own file: they would leak into chatApi.test.jsx.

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

// The Apps proxy's 502 page, as in chatApi.test.jsx: the head is what the relay
// logged for the proxy's page on a preview slot, the tail is made up.
const APPS_502_PAGE =
  '\n<!DOCTYPE html>\n<html lang="en">\n\n<head>\n    <meta charset="UTF-8">\n' +
  '    <meta name="viewport" content="width=device-width, initial-scale=1.0">\n' +
  '    <title>Databricks App - 502 Bad Gateway</title>\n    <style>\n        body {\n' +
  '            font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto,' +
  ' sans-serif;\n        }\n    </style>\n</head>\n\n<body>\n    <h1>502 Bad Gateway</h1>\n' +
  '    <p>The app is not available right now.</p>\n</body>\n\n</html>\n'

// [case, status, content type, body, the bubble's text, bits of the body]
const CASES = [
  [
    'the Apps proxy 502 page',
    502,
    'text/html; charset=utf-8',
    APPS_502_PAGE,
    'The chat service is unavailable right now (HTTP 502). Try again in a moment.',
    ['DOCTYPE', 'Bad Gateway', 'font-family', 'not available right now'],
  ],
  [
    'the owner lookup 503',
    503,
    'application/json',
    JSON.stringify({ detail: "could not check the conversation's owner" }),
    'The chat service is unavailable right now (HTTP 503). Try again in a moment.',
    ['"detail"', "conversation's owner"],
  ],
]

const RUN_STARTED = { type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-1' }
const RUN_FINISHED = { type: 'RUN_FINISHED', threadId: 'conv-1', runId: 'run-1' }
const ANSWER_TEXT = 'Four documents wait for review.'
const ANSWER_SSE = [
  RUN_STARTED,
  { type: 'TEXT_MESSAGE_START', messageId: 'm1', role: 'assistant' },
  { type: 'TEXT_MESSAGE_CONTENT', messageId: 'm1', delta: ANSWER_TEXT },
  { type: 'TEXT_MESSAGE_END', messageId: 'm1' },
  RUN_FINISHED,
]
  .map((e) => `data: ${JSON.stringify(e)}\n\n`)
  .join('')

// The first chat request gets the error status, any later one a normal answer.
const errorThenAnswer = (status, contentType, body) => {
  let calls = 0
  return vi.fn(async () => {
    calls += 1
    if (calls === 1) {
      return new Response(body, { status, headers: { 'Content-Type': contentType } })
    }
    return new Response(ANSWER_SSE, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    })
  })
}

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

// The bubble as a person sees it: the class text with Try again, and nothing
// of the body anywhere on the page. Then Try again sends the turn once more.
// The bubble's error is read through its hook: the surface's live region
// carries the same text for screen readers.
const expectTheClassTextThenTryAgain = async (status, text, bodyBits, fetch_) => {
  expect((await screen.findByTestId('msg-error-notice')).textContent.trim()).toBe(text)
  const page = document.body.textContent
  expect(page).not.toContain(`HTTP ${status}:`)
  for (const bit of bodyBits) expect(page).not.toContain(bit)

  const user = userEvent.setup()
  await user.click(screen.getByRole('button', { name: 'Try again' }))
  expect(await screen.findByText(ANSWER_TEXT)).toBeInTheDocument()
  expect(fetch_).toHaveBeenCalledTimes(2)
}

describe('the chat page (ChatInterface) when /api/copilotkit answers a non-2xx status', () => {
  it.each(CASES)(
    '%s: the class text with Try again, and nothing logged',
    async (_case, status, contentType, body, text, bodyBits) => {
      const console_ = spyOnConsole()
      const fetch_ = errorThenAnswer(status, contentType, body)
      vi.stubGlobal('fetch', fetch_)
      const user = userEvent.setup()
      render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
      const box = screen.getByRole('textbox')
      await waitFor(() => expect(box).not.toBeDisabled())
      await user.type(box, 'how many documents wait for review?{Enter}')

      await expectTheClassTextThenTryAgain(status, text, bodyBits, fetch_)
      expect(console_.warn).not.toHaveBeenCalled()
      expect(console_.error).not.toHaveBeenCalled()
    }
  )
})

describe('the reviewer pane (ReviewerAssistantPane) when /api/copilotkit answers a non-2xx status', () => {
  it.each(CASES)(
    '%s: the class text with Try again, and nothing logged',
    async (_case, status, contentType, body, text, bodyBits) => {
      const console_ = spyOnConsole()
      const fetch_ = errorThenAnswer(status, contentType, body)
      vi.stubGlobal('fetch', fetch_)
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

      await expectTheClassTextThenTryAgain(status, text, bodyBits, fetch_)
      expect(console_.warn).not.toHaveBeenCalled()
      expect(console_.error).not.toHaveBeenCalled()
    }
  )
})
