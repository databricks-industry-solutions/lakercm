import { Profiler } from 'react'
import { beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ConversationDurabilityNotice, {
  CONVERSATION_DURABILITY_COPY,
} from './ConversationDurabilityNotice'
import {
  reportConversationDurability,
  resetConversationDurabilityForTests,
  seedConversationDurability,
} from './conversationDurabilityStore'
import ChatInterface from '../ChatInterface/ChatInterface'
import ReviewerAssistantPane from '../ReviewerAssistant/ReviewerAssistantPane'

// The notice that tells a reviewer the agent isn't saving conversations
// durably. What it shows, when, and where, per the run's contract:
//   * durable clears it, ephemeral shows it, and unknown / missing / malformed
//     change nothing (so at first: no notice);
//   * the /api/me seed applies once and never over a newer stream value;
//   * one always-mounted polite live region, not remounted on a repeat;
//   * at the top of both chat surfaces, outside the message scroll.

vi.mock('../../api/chatApi', () => ({
  streamChatAGUI: vi.fn(),
  streamReviewerAgent: vi.fn(),
  getConversation: vi.fn(),
}))
vi.mock('../../api/lakeRcmApi', () => ({
  recordDocumentProposal: vi.fn(),
  setProposalDisposition: vi.fn(),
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
const lakeRcmApi = await import('../../api/lakeRcmApi')

const EPHEMERAL = { state: 'ephemeral', reason: 'checkpointer_init_failed' }
const DURABLE = { state: 'durable', reason: null }
const UNKNOWN = { state: 'unknown', reason: 'agent_unreachable' }

// Every value that must change nothing, from any starting state.
const NO_CHANGE = [
  ['unknown', UNKNOWN],
  ['a missing value', undefined],
  ['null', null],
  ['a bare string', 'ephemeral'],
  ['an array', []],
  ['an empty object', {}],
  ['a state in the wrong case', { state: 'EPHEMERAL', reason: null }],
  ['a non-string state', { state: 42, reason: null }],
  ['a reason without a state', { reason: 'graph_memory' }],
  // durable is paired with reason null; anything else makes it malformed,
  // and a malformed value must not clear a warning.
  ['durable with a reason code', { state: 'durable', reason: 'graph_memory' }],
  ['durable with a numeric reason', { state: 'durable', reason: 42 }],
  ['durable with an empty reason', { state: 'durable', reason: '' }],
  ['durable with a non-string reason', { state: 'durable', reason: 0 }],
  ['durable with no reason field', { state: 'durable' }],
  // ephemeral needs a string or null reason.
  ['ephemeral with a numeric reason', { state: 'ephemeral', reason: 42 }],
  ['ephemeral with an object reason', { state: 'ephemeral', reason: { code: 7 } }],
  ['ephemeral with no reason field', { state: 'ephemeral' }],
]

const region = () => screen.getByRole('status')
const noticeShown = () => screen.queryByText(CONVERSATION_DURABILITY_COPY) !== null
const report = (value) => act(() => reportConversationDurability(value))
const seed = (value) => act(() => seedConversationDurability(value))

const stream = (events) =>
  async function* () {
    for (const e of events) yield e
  }

beforeAll(() => {
  // jsdom has no layout; ChatInterface scrolls its message list as text arrives.
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})

beforeEach(() => {
  act(() => resetConversationDurabilityForTests())
  window.localStorage.clear()
  chatApi.getConversation.mockResolvedValue({ messages: [] })
  chatApi.streamChatAGUI.mockImplementation(stream([{ type: 'done' }]))
  chatApi.streamReviewerAgent.mockImplementation(stream([{ type: 'done' }]))
  lakeRcmApi.recordDocumentProposal.mockResolvedValue({ id: 'p1' })
  lakeRcmApi.setProposalDisposition.mockResolvedValue({})
})

describe('ConversationDurabilityNotice — states', () => {
  it('uses the exact agreed copy', () => {
    expect(CONVERSATION_DURABILITY_COPY).toBe(
      "Chat memory isn't being saved right now, so the assistant may forget earlier messages in this conversation."
    )
  })

  it('shows nothing until a state is known, with its live region already mounted', () => {
    render(<ConversationDurabilityNotice />)
    expect(region()).toHaveAttribute('aria-live', 'polite')
    expect(region()).toHaveAttribute('aria-atomic', 'true')
    expect(region()).toBeEmptyDOMElement()
  })

  it('shows on ephemeral and clears on durable', () => {
    render(<ConversationDurabilityNotice />)
    report(EPHEMERAL)
    expect(noticeShown()).toBe(true)
    // The text is inside the live region, so it is announced.
    expect(region()).toContainElement(screen.getByText(CONVERSATION_DURABILITY_COPY))

    report(DURABLE)
    expect(noticeShown()).toBe(false)
    expect(region()).toBeEmptyDOMElement()
  })

  it('keeps the reason code out of the UI', () => {
    render(<ConversationDurabilityNotice />)
    report({ state: 'ephemeral', reason: 'graph_memory' })
    expect(region().textContent).not.toMatch(/graph_memory|checkpointer|reason/i)
  })

  it.each(NO_CHANGE)('shows nothing at first on %s', (_label, value) => {
    render(<ConversationDurabilityNotice />)
    report(value)
    expect(region()).toBeEmptyDOMElement()
  })

  it.each(NO_CHANGE)('keeps a shown notice up on %s', (_label, value) => {
    render(<ConversationDurabilityNotice />)
    report(EPHEMERAL)
    report(value)
    expect(noticeShown()).toBe(true)
  })

  it.each(NO_CHANGE)('keeps a cleared notice down on %s', (_label, value) => {
    render(<ConversationDurabilityNotice />)
    report(EPHEMERAL)
    report(DURABLE)
    report(value)
    expect(noticeShown()).toBe(false)
  })

  // Fail visible: the code is never shown, so one the UI doesn't know must not
  // hide a real loss.
  it.each([
    ['a null reason', { state: 'ephemeral', reason: null }],
    ['a code the UI has never seen', { state: 'ephemeral', reason: 'some_future_code' }],
    ['an over-long code', { state: 'ephemeral', reason: 'x'.repeat(200) }],
  ])('shows on ephemeral with %s', (_label, value) => {
    render(<ConversationDurabilityNotice />)
    report(value)
    expect(noticeShown()).toBe(true)
  })
})

describe('ConversationDurabilityNotice — accessibility', () => {
  it('does not re-render or remount when the same state repeats', () => {
    // Every chat request carries the event. A remount would re-insert the text
    // into the live region and could have it announced on every turn.
    const onRender = vi.fn()
    render(
      <Profiler id="notice" onRender={onRender}>
        <ConversationDurabilityNotice />
      </Profiler>
    )
    report(EPHEMERAL)
    const wrapper = region()
    const notice = wrapper.firstElementChild
    const renders = onRender.mock.calls.length

    report(EPHEMERAL)
    report({ state: 'ephemeral', reason: 'graph_memory' })
    report(UNKNOWN)

    expect(onRender.mock.calls.length).toBe(renders)
    expect(region()).toBe(wrapper)
    expect(region().firstElementChild).toBe(notice)
  })

  it('has no title, Retry or dismiss, takes no focus, and hides its icon', () => {
    render(
      <>
        <button type="button">elsewhere</button>
        <ConversationDurabilityNotice />
      </>
    )
    const elsewhere = screen.getByRole('button', { name: 'elsewhere' })
    elsewhere.focus()
    report(EPHEMERAL)

    expect(screen.getAllByRole('button')).toEqual([elsewhere])
    expect(screen.queryByRole('heading')).toBeNull()
    expect(document.activeElement).toBe(elsewhere)
    const icon = region().querySelector('.conversation-durability__icon')
    expect(icon).toHaveAttribute('aria-hidden', 'true')
  })
})

describe('ConversationDurabilityNotice — /api/me seed', () => {
  it('shows from the /api/me seed', () => {
    render(<ConversationDurabilityNotice />)
    seed(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })

  it('applies the seed only once', () => {
    render(<ConversationDurabilityNotice />)
    seed(EPHEMERAL)
    seed(DURABLE)
    expect(noticeShown()).toBe(true)
  })

  it('never lets a late /api/me reply overwrite a newer stream value', () => {
    render(<ConversationDurabilityNotice />)
    report(DURABLE)
    seed(EPHEMERAL)
    expect(noticeShown()).toBe(false)
  })

  it('never lets a late /api/me reply clear a notice the stream raised', () => {
    render(<ConversationDurabilityNotice />)
    report(EPHEMERAL)
    seed(DURABLE)
    expect(noticeShown()).toBe(true)
  })

  it('still applies the seed after a stream that only said unknown', () => {
    // Unknown is not a known value, so the /api/me state is the latest known.
    render(<ConversationDurabilityNotice />)
    report(UNKNOWN)
    seed(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })

  it.each([
    ['durable with a reason code', { state: 'durable', reason: 'graph_memory' }],
    ['durable with no reason field', { state: 'durable' }],
    ['durable with an object reason', { state: 'durable', reason: { code: 'x' } }],
    ['ephemeral with a numeric reason', { state: 'ephemeral', reason: 42 }],
    ['ephemeral with no reason field', { state: 'ephemeral' }],
  ])('judges a seed of %s by the stream rules: no change', (_label, value) => {
    // The seed is then spent, and the stream still decides.
    render(<ConversationDurabilityNotice />)
    seed(value)
    expect(region()).toBeEmptyDOMElement()
    seed(EPHEMERAL)
    expect(region()).toBeEmptyDOMElement()
    report(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })

  // A malformed stream event is not "a newer stream value": it changes nothing,
  // so the /api/me seed that arrives after it still applies.
  it.each(NO_CHANGE)('still applies a valid seed after a stream event of %s', (_label, value) => {
    render(<ConversationDurabilityNotice />)
    report(value)
    seed(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })

  it('still applies a valid seed after several malformed stream events', () => {
    render(<ConversationDurabilityNotice />)
    report({ state: 'durable', reason: 42 })
    report({ state: 'ephemeral', reason: 42 })
    report({ state: 'durable' })
    seed(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })

  it('shows from an ephemeral seed with a code the UI has never seen', () => {
    render(<ConversationDurabilityNotice />)
    seed({ state: 'ephemeral', reason: 'some_future_code' })
    expect(noticeShown()).toBe(true)
  })

  it('treats a missing /api/me field (an older reviewer app) as no notice', () => {
    render(<ConversationDurabilityNotice />)
    seed(undefined)
    expect(region()).toBeEmptyDOMElement()
    // The stream can still raise it afterwards.
    report(EPHEMERAL)
    expect(noticeShown()).toBe(true)
  })
})

describe('ChatInterface — durability notice', () => {
  const renderChat = () =>
    render(<ChatInterface conversationId="conv-1" currentUser={{}} />)

  const sendTurn = async (user, text) => {
    const box = screen.getByRole('textbox')
    await waitFor(() => expect(box).not.toBeDisabled())
    await user.type(box, `${text}{Enter}`)
    await waitFor(() => expect(box).not.toBeDisabled())
  }

  it('sits above the message list, outside the message scroll', () => {
    const { container } = renderChat()
    report(EPHEMERAL)
    const status = region()
    const surface = container.querySelector('.chat-interface')
    const messages = container.querySelector('.chat-interface__messages')

    expect(status.parentElement).toBe(surface)
    expect(status.nextElementSibling).toBe(messages)
    expect(messages).not.toContainElement(status)
    expect(noticeShown()).toBe(true)
  })

  it('follows the stream: ephemeral shows, unknown and malformed durable keep, durable clears', async () => {
    const user = userEvent.setup()
    renderChat()
    await waitFor(() => expect(chatApi.getConversation).toHaveBeenCalled())
    expect(region()).toBeEmptyDOMElement()

    chatApi.streamChatAGUI.mockImplementation(
      stream([
        { type: 'durability', state: 'ephemeral', reason: 'graph_memory' },
        { type: 'token', content: 'First answer' },
        { type: 'done' },
      ])
    )
    await sendTurn(user, 'one')
    expect(await screen.findByText('First answer')).toBeInTheDocument()
    expect(noticeShown()).toBe(true)

    chatApi.streamChatAGUI.mockImplementation(
      stream([
        { type: 'durability', state: 'unknown', reason: 'agent_unreachable' },
        { type: 'token', content: 'Second answer' },
        { type: 'done' },
      ])
    )
    await sendTurn(user, 'two')
    expect(await screen.findByText('Second answer')).toBeInTheDocument()
    expect(noticeShown()).toBe(true)

    chatApi.streamChatAGUI.mockImplementation(
      stream([
        { type: 'durability', state: 'durable', reason: 'graph_memory' },
        { type: 'token', content: 'Malformed answer' },
        { type: 'done' },
      ])
    )
    await sendTurn(user, 'two and a half')
    expect(await screen.findByText('Malformed answer')).toBeInTheDocument()
    expect(noticeShown()).toBe(true)

    chatApi.streamChatAGUI.mockImplementation(
      stream([
        { type: 'durability', state: 'durable', reason: null },
        { type: 'token', content: 'Third answer' },
        { type: 'done' },
      ])
    )
    await sendTurn(user, 'three')
    expect(await screen.findByText('Third answer')).toBeInTheDocument()
    expect(noticeShown()).toBe(false)
  })

  it('shows no notice for a stream without the event (an older reviewer app)', async () => {
    const user = userEvent.setup()
    chatApi.streamChatAGUI.mockImplementation(
      stream([{ type: 'token', content: 'Plain answer' }, { type: 'done' }])
    )
    renderChat()
    await sendTurn(user, 'hello')
    expect(await screen.findByText('Plain answer')).toBeInTheDocument()
    expect(region()).toBeEmptyDOMElement()
  })
})

describe('ReviewerAssistantPane — durability notice', () => {
  const renderPane = () =>
    render(
      <ReviewerAssistantPane
        documentId="doc-1"
        currentUser={{}}
        onClose={() => {}}
        fieldLabelForKey={(k) => k}
      />
    )

  it('sits under the header, outside the message scroll', () => {
    const { container } = renderPane()
    report(EPHEMERAL)
    const status = region()
    const header = container.querySelector('.ra-header')
    const messages = container.querySelector('.ra-messages')

    expect(header.nextElementSibling).toBe(status)
    expect(messages).not.toContainElement(status)
    expect(noticeShown()).toBe(true)
  })

  it('shows from the stream event, keeps on a malformed durable, clears on durable', async () => {
    const user = userEvent.setup()
    renderPane()
    expect(region()).toBeEmptyDOMElement()

    chatApi.streamReviewerAgent.mockImplementation(
      stream([
        { type: 'durability', state: 'ephemeral', reason: 'checkpointer_not_ready' },
        { type: 'token', content: 'Looks fine.' },
        { type: 'done' },
      ])
    )
    await user.type(screen.getByRole('textbox'), 'check this')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(await screen.findByText('Looks fine.')).toBeInTheDocument()
    expect(noticeShown()).toBe(true)

    chatApi.streamReviewerAgent.mockImplementation(
      stream([
        { type: 'durability', state: 'durable', reason: 42 },
        { type: 'token', content: 'Malformed turn.' },
        { type: 'done' },
      ])
    )
    await waitFor(() => expect(screen.getByRole('textbox')).not.toBeDisabled())
    await user.type(screen.getByRole('textbox'), 'more')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(await screen.findByText('Malformed turn.')).toBeInTheDocument()
    expect(noticeShown()).toBe(true)

    chatApi.streamReviewerAgent.mockImplementation(
      stream([
        { type: 'durability', state: 'durable', reason: null },
        { type: 'token', content: 'Still fine.' },
        { type: 'done' },
      ])
    )
    await waitFor(() => expect(screen.getByRole('textbox')).not.toBeDisabled())
    await user.type(screen.getByRole('textbox'), 'again')
    await user.click(screen.getByRole('button', { name: 'Send' }))
    expect(await screen.findByText('Still fine.')).toBeInTheDocument()
    expect(noticeShown()).toBe(false)
  })

  it('shares the state with the full-screen chat', () => {
    // One store per tab: a warning raised in /chat is still true in the pane.
    report(EPHEMERAL)
    renderPane()
    expect(noticeShown()).toBe(true)
  })
})
