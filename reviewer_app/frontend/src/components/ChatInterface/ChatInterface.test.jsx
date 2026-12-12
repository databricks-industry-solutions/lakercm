import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ChatInterface from './ChatInterface'

// The live /chat bubble for a turn with two model messages (text, a tool call,
// more text). The adapter marks each message with a message_start event
// (chatApi.test.jsx pins that against the real AG-UI client); here the page
// turns the boundary into a paragraph break. Before, the bubble read
// "I'll check the review queue.## Review Queue".
//
// The bubble's exact content is read back through its Copy button, which copies
// message.content as it is.

vi.mock('../../api/chatApi', () => ({
  streamChatAGUI: vi.fn(),
  getConversation: vi.fn(),
}))
const mockTranscription = vi.hoisted(() => ({
  isRecording: false,
  start: () => {},
  stop: async () => '',
  committedPhrases: [],
  interimText: '',
  error: null,
  supported: false,
}))
vi.mock('../../hooks/useLiveTranscription', () => ({
  useLiveTranscription: () => mockTranscription,
}))

const chatApi = await import('../../api/chatApi')

const stream = (events) =>
  async function* () {
    for (const e of events) yield e
  }

// A turn as the adapter yields it: each model message opens with message_start.
const messages = (...texts) =>
  texts.flatMap((text, i) => [
    { type: 'message_start', message_id: `m${i + 1}` },
    { type: 'token', content: text },
  ])

beforeAll(() => {
  // jsdom has no layout; ChatInterface scrolls its message list as text arrives.
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})

beforeEach(() => {
  vi.clearAllMocks()
  window.localStorage.clear()
  chatApi.getConversation.mockResolvedValue({ messages: [] })
})

const replyTo = async (events) => {
  chatApi.streamChatAGUI.mockImplementation(stream([...events, { type: 'done' }]))
  const user = userEvent.setup()
  render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
  const box = screen.getByRole('textbox')
  await waitFor(() => expect(box).not.toBeDisabled())
  await user.type(box, 'show the queue{Enter}')
  await waitFor(() => expect(box).not.toBeDisabled())
  // The bubble's content exactly, as its Copy button copies it.
  await user.click(await screen.findByRole('button', { name: 'Copy response' }))
  return navigator.clipboard.readText()
}

describe('ChatInterface: model messages in one turn', () => {
  it('puts a paragraph break between two model messages', async () => {
    expect(await replyTo(messages('A', 'B'))).toBe('A\n\nB')
  })

  it('leaves a one-message reply exactly as it streamed', async () => {
    const events = [
      { type: 'message_start', message_id: 'm1' },
      { type: 'token', content: 'Hel' },
      { type: 'token', content: 'lo' },
    ]
    expect(await replyTo(events)).toBe('Hello')
  })

  it('adds no break after a message that already ends in a newline', async () => {
    expect(await replyTo(messages('A\n', 'B'))).toBe('A\nB')
  })

  it('adds nothing for a message that opens and sends no text', async () => {
    const events = [...messages('A'), { type: 'message_start', message_id: 'm2' }]
    expect(await replyTo(events)).toBe('A')
  })

  it('renders the second message as its own block, not run on (the live bug)', async () => {
    const events = [
      { type: 'message_start', message_id: 'm1' },
      { type: 'token', content: "I'll check the review queue." },
      { type: 'tool_call', tool: 'get_review_queue', input: {}, status: 'running', run_id: 't1' },
      { type: 'tool_result', tool: 'get_review_queue', output_preview: '[]', status: 'completed', run_id: 't1' },
      { type: 'message_start', message_id: 'm2' },
      { type: 'token', content: '## Review Queue' },
    ]
    expect(await replyTo(events)).toBe("I'll check the review queue.\n\n## Review Queue")
    expect(screen.getByRole('heading', { name: 'Review Queue' })).toBeInTheDocument()
    expect(screen.queryByText(/queue\.## Review/)).toBeNull()
  })
})
