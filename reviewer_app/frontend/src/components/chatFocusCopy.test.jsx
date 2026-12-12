import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import RELAY_CUT from '../api/fixtures/relay_stream_cut.json'
import ChatInterface from './ChatInterface/ChatInterface'
import ReviewerAssistantPane from './ReviewerAssistant/ReviewerAssistantPane'

// Where focus goes when a chat turn ends, and what Copy writes for a
// bubble kept after a cut, on /chat (ChatInterface) and in the in-document
// pane (ReviewerAssistantPane). The real chatApi.js and HttpAgent run; only
// fetch is stubbed (and getConversation, an axios call outside the stream).
//
// The focus rule: when a turn ends and the turn lost focus (body, a disabled
// control, or still the composer), its bubble's Try again if it ended in
// error, else the composer. Focus the user moved anywhere else stays. Nothing
// moves on mount, or after a conversation change before loadHistory's own
// focus.
//
// jsdom 29 keeps focus on a control that becomes disabled; Chrome drops it to
// the body (the HTML focus fixup rule), which is the Enter-send gap. The cases
// marked "as Chrome does" add that step with blinkDropsFocusWhenDisabled().
//
// Also pinned here: /chat's Send button has an accessible name,
// and the pane's mic button starts dictation (it passed onClick, which
// MicButton ignores; MicButton takes onToggle).

const history = vi.hoisted(() => ({ conv2: null }))
const mic = vi.hoisted(() => ({ supported: false, start: null }))
vi.mock('../api/chatApi', async (importOriginal) => ({
  ...(await importOriginal()),
  getConversation: vi.fn(async (id) =>
    id === 'conv-2' ? new Promise((resolve) => (history.conv2 = resolve)) : { messages: [] }
  ),
}))
vi.mock('../api/lakeRcmApi', () => ({
  recordDocumentProposal: vi.fn().mockResolvedValue({ id: 'p1' }),
  setProposalDisposition: vi.fn().mockResolvedValue({}),
  saveDocumentNotes: vi.fn().mockResolvedValue({}),
  getDocumentNotes: vi.fn().mockResolvedValue({ note_text: '' }),
}))
vi.mock('../hooks/useLiveTranscription', () => ({
  useLiveTranscription: () => ({
    isRecording: false,
    start: (...args) => mic.start?.(...args),
    stop: async () => '',
    committedPhrases: [],
    interimText: '',
    error: null,
    supported: mic.supported,
  }),
}))

const STOPPED = 'The assistant stopped before finishing. See the app logs.'
const UNREACHABLE = 'The assistant could not be reached. See the app logs.'
const TIMEOUT_TEXT =
  'The chat service sent nothing for 4 minutes, so the answer was stopped. Try again, or see the app logs.'
const PARTIAL = RELAY_CUT.partial_text

const frame = (event) => `data: ${JSON.stringify(event)}\n\n`
const started = (run) => frame({ type: 'RUN_STARTED', threadId: 'conv-1', runId: run })
const answerBody = (n) =>
  started(`run-${n}`) +
  frame({ type: 'TEXT_MESSAGE_START', messageId: `m${n}`, role: 'assistant' }) +
  frame({ type: 'TEXT_MESSAGE_CONTENT', messageId: `m${n}`, delta: `Answer ${n}.` }) +
  frame({ type: 'TEXT_MESSAGE_END', messageId: `m${n}` }) +
  frame({ type: 'RUN_FINISHED', threadId: 'conv-1', runId: `run-${n}` })
const emptyErrorBody = (n) =>
  started(`run-${n}`) + frame({ type: 'RUN_ERROR', message: UNREACHABLE, code: 'agent_unreachable' })
// The relay's bytes for a cut after a partial answer.
const cutBody = () => RELAY_CUT.browser
const TOOL_THEN_CUT =
  started('run-t') +
  frame({ type: 'TOOL_CALL_START', toolCallId: 'tc1', toolCallName: 'search_documents' }) +
  frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc1', delta: '{}' })

const sse = (bytes) => new Response(bytes, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
// fetch answers each turn with the next body; a function body is held until
// the test releases it.
const answering = (...bodies) => {
  const f = vi.fn()
  for (const b of bodies) f.mockImplementationOnce(async () => sse(b))
  return f
}
const held = () => {
  const h = {}
  h.fetch = () => new Promise((resolve) => (h.release = (bytes) => resolve(sse(bytes))))
  return h
}

let observer
beforeAll(() => {
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})
beforeEach(() => {
  vi.unstubAllGlobals()
  window.localStorage.clear()
  history.conv2 = null
  mic.supported = false
  mic.start = null
})
afterEach(() => {
  observer?.disconnect()
  observer = null
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

// What Chrome does and jsdom 29 doesn't: a focused control that becomes
// disabled loses focus to the body. jsdom's blur() skips a disabled control,
// so the control is enabled for the blur and disabled again.
const blinkDropsFocusWhenDisabled = () => {
  observer = new MutationObserver((records) => {
    for (const { target } of records) {
      if (target.disabled && document.activeElement === target) {
        target.disabled = false
        target.blur()
        target.disabled = true
      }
    }
  })
  observer.observe(document.body, { subtree: true, attributes: true, attributeFilter: ['disabled'] })
}

const chat = () => render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
const pane = ({ transcription = false } = {}) =>
  render(
    <ReviewerAssistantPane
      documentId="doc-1"
      currentUser={{ workspace_host: '', experiment_id: '', transcription_available: transcription }}
      onClose={() => {}}
      fieldLabelForKey={(k) => k}
    />
  )
const box = () => screen.getByRole('textbox')
const sendButton = () => document.querySelector('.chat-interface__send, .ra-send')
const suggestion = () => document.querySelector('.suggested-prompts__card, .ra-suggestion')
const turnEnded = async () => {
  await waitFor(() => expect(box()).not.toBeDisabled())
  // Effects after the last commit, and anything a stray timer would do.
  await act(async () => new Promise((r) => setTimeout(r, 20)))
}
const lastBubble = () => {
  const all = document.querySelectorAll('.msg--assistant')
  return all[all.length - 1]
}
const tryAgainOf = (bubble) => within(bubble).getByRole('button', { name: 'Try again' })

const SENDS = {
  'Enter, as Chrome does (focus dropped)': async (user) => {
    blinkDropsFocusWhenDisabled()
    await user.type(box(), 'how many documents wait?{Enter}')
  },
  'Enter, as jsdom does (focus kept on the disabled composer)': async (user) => {
    await user.type(box(), 'how many documents wait?{Enter}')
  },
  'the Send button': async (user) => {
    await user.type(box(), 'how many documents wait?')
    await user.click(sendButton())
  },
  'a suggestion': async (user) => {
    await user.click(suggestion())
  },
}

describe.each([
  ['chat', chat],
  ['pane', pane],
])('%s', (_surface, mount) => {
  describe('1 Copy', () => {
    it('1a an incomplete bubble copies the marker, the partial, then the notice', async () => {
      vi.stubGlobal('fetch', answering(cutBody()))
      const user = userEvent.setup()
      mount()
      await user.type(box(), 'how many documents wait?{Enter}')
      await turnEnded()
      await user.click(within(lastBubble()).getByRole('button', { name: 'Copy response' }))
      expect(await navigator.clipboard.readText()).toBe(`Incomplete answer:\n\n${PARTIAL}\n\n${STOPPED}`)
    })

    it('1b a complete bubble copies its content as it is', async () => {
      vi.stubGlobal('fetch', answering(answerBody(1)))
      const user = userEvent.setup()
      mount()
      await user.type(box(), 'q{Enter}')
      await turnEnded()
      await user.click(within(lastBubble()).getByRole('button', { name: 'Copy response' }))
      expect(await navigator.clipboard.readText()).toBe('Answer 1.')
    })

    it('1c an empty error bubble copies its error text as it is', async () => {
      vi.stubGlobal('fetch', answering(emptyErrorBody(1)))
      const user = userEvent.setup()
      mount()
      await user.type(box(), 'q{Enter}')
      await turnEnded()
      await user.click(within(lastBubble()).getByRole('button', { name: 'Copy response' }))
      expect(await navigator.clipboard.readText()).toBe(UNREACHABLE)
    })
  })

  describe.each(Object.keys(SENDS))('2 an ordinary send by %s', (how) => {
    it('2a answered: the composer has focus', async () => {
      vi.stubGlobal('fetch', answering(answerBody(1)))
      const user = userEvent.setup()
      mount()
      await waitFor(() => expect(box()).not.toBeDisabled())
      await SENDS[how](user)
      await turnEnded()
      expect(lastBubble()).not.toHaveClass('msg--error')
      expect(box()).toHaveFocus()
    })

    it('2b ends in error: its Try again has focus, described by the error', async () => {
      vi.stubGlobal('fetch', answering(emptyErrorBody(1)))
      const user = userEvent.setup()
      mount()
      await waitFor(() => expect(box()).not.toBeDisabled())
      await SENDS[how](user)
      await turnEnded()
      const retry = tryAgainOf(lastBubble())
      expect(retry).toHaveFocus()
      expect(document.getElementById(retry.getAttribute('aria-describedby')).textContent.trim()).toBe(UNREACHABLE)
    })
  })

  describe('3 Try again', () => {
    it.each([
      ['the keyboard', (user, retry) => (retry.focus(), user.keyboard('{Enter}'))],
      ['a click', (user, retry) => user.click(retry)],
    ])('3a by %s, and it fails again: the new bubble\'s Try again has focus', async (_how, press) => {
      vi.stubGlobal('fetch', answering(cutBody(), cutBody()))
      const user = userEvent.setup()
      mount()
      await user.type(box(), 'how many documents wait?{Enter}')
      await turnEnded()
      const old = lastBubble()
      await press(user, tryAgainOf(old))
      await waitFor(() => expect(document.querySelectorAll('.msg--assistant')).toHaveLength(2))
      await turnEnded()
      const fresh = lastBubble()
      expect(fresh).not.toBe(old)
      const retry = tryAgainOf(fresh)
      expect(retry).toHaveFocus()
      const notice = within(fresh).getByTestId('msg-error-notice')
      // The tag, then the notice (E2): focus reads what the live region says.
      const tag = within(fresh).getByTestId('msg-incomplete-tag')
      expect(retry.getAttribute('aria-describedby')).toBe(`${tag.id} ${notice.id}`)
      const described = retry
        .getAttribute('aria-describedby')
        .split(' ')
        .map((id) => document.getElementById(id).textContent.trim())
      expect(described).toEqual(['Incomplete answer', STOPPED])
      expect(notice.textContent).toBe(STOPPED)
      expect(within(old).queryByRole('button', { name: 'Try again' })).toBeNull()
      // The live region still has the error for the new turn.
      expect(screen.getByTestId('chat-error-live').textContent).toBe(`Incomplete answer. ${STOPPED}`)
    })

    it('3b by the keyboard, and it is answered: the composer has focus', async () => {
      vi.stubGlobal('fetch', answering(cutBody(), answerBody(2)))
      const user = userEvent.setup()
      mount()
      await user.type(box(), 'how many documents wait?{Enter}')
      await turnEnded()
      tryAgainOf(lastBubble()).focus()
      await user.keyboard('{Enter}')
      expect(await screen.findByText('Answer 2.')).toBeInTheDocument()
      await turnEnded()
      expect(box()).toHaveFocus()
    })
  })

  describe('4 focus the user moved during the turn stays there', () => {
    it.each([
      ['answered', answerBody(2)],
      ['ends in error', emptyErrorBody(2)],
    ])('4a to an earlier bubble\'s Copy, %s', async (_outcome, body) => {
      const h = held()
      const f = vi.fn().mockImplementationOnce(async () => sse(answerBody(1))).mockImplementationOnce(h.fetch)
      vi.stubGlobal('fetch', f)
      const user = userEvent.setup()
      mount()
      blinkDropsFocusWhenDisabled()
      await user.type(box(), 'first{Enter}')
      await turnEnded()
      await user.type(box(), 'second{Enter}')
      await waitFor(() => expect(h.release).toBeTypeOf('function'))
      const copy = screen.getAllByRole('button', { name: 'Copy response' })[0]
      copy.focus()
      h.release(body)
      await turnEnded()
      expect(copy).toHaveFocus()
    })

    // A drag-select leaves focus on the body, so only the
    // selection tells it apart from a lost focus. Focusing the composer would
    // take the selection, and Ctrl+C would copy nothing.
    it.each([
      ['answered', answerBody(2)],
      ['ends in error', emptyErrorBody(2)],
    ])('4c text selected in an earlier bubble, %s: focus and the selection stay', async (_outcome, body) => {
      const h = held()
      const f = vi.fn().mockImplementationOnce(async () => sse(answerBody(1))).mockImplementationOnce(h.fetch)
      vi.stubGlobal('fetch', f)
      const user = userEvent.setup()
      mount()
      blinkDropsFocusWhenDisabled()
      await user.type(box(), 'first{Enter}')
      await turnEnded()
      await user.type(box(), 'second{Enter}')
      await waitFor(() => expect(h.release).toBeTypeOf('function'))
      expect(document.activeElement).toBe(document.body)
      const earlier = document.querySelectorAll('.msg--assistant')[0].querySelector('.msg__markdown')
      document.getSelection().selectAllChildren(earlier)
      h.release(body)
      await turnEnded()
      expect(document.activeElement).toBe(document.body)
      expect(document.getSelection().toString()).toBe('Answer 1.')
    })

    it('4b to the turn\'s own tool card, and the turn is cut', async () => {
      const enc = new TextEncoder()
      let ctl
      const body = new ReadableStream({ start: (c) => (ctl = c) })
      vi.stubGlobal('fetch', vi.fn().mockImplementationOnce(async () => sse(body)))
      const user = userEvent.setup()
      mount()
      blinkDropsFocusWhenDisabled()
      await user.type(box(), 'q{Enter}')
      await waitFor(() => expect(ctl).toBeDefined())
      ctl.enqueue(enc.encode(TOOL_THEN_CUT))
      // The card renders during the turn; the user moves to it before the end.
      const card = await waitFor(() => {
        const el = lastBubble().querySelector('.tool-card__header')
        expect(el).not.toBeNull()
        return el
      })
      card.focus()
      ctl.enqueue(enc.encode(frame({ type: 'RUN_ERROR', message: STOPPED, code: 'agent_stream_cut' })))
      ctl.close()
      await turnEnded()
      expect(card).toHaveFocus()
      expect(tryAgainOf(lastBubble())).not.toHaveFocus()
    })
  })

  // Asides in the composer: an icon-only Send needs a name, and the mic
  // must reach its handler. The tests elsewhere render the mic as unsupported.
  it('7 Send has an accessible name', async () => {
    mount()
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(screen.getByRole('button', { name: 'Send' })).toBe(sendButton())
  })

  it('8 the mic button starts dictation', async () => {
    mic.supported = true
    mic.start = vi.fn()
    const user = userEvent.setup()
    mount({ transcription: true })
    await waitFor(() => expect(box()).not.toBeDisabled())
    await user.click(screen.getByRole('button', { name: 'Start dictation' }))
    expect(mic.start).toHaveBeenCalledTimes(1)
  })
})

describe('5 no focus move beyond today\'s', () => {
  it('5a the pane takes no focus on mount', async () => {
    pane()
    await turnEnded()
    expect(document.activeElement).toBe(document.body)
  })

  it('5b /chat with no conversation takes no focus on mount', async () => {
    render(<ChatInterface conversationId={null} currentUser={{}} />)
    await turnEnded()
    expect(document.activeElement).toBe(document.body)
  })

  it('5c /chat, a conversation change mid-turn: nothing until the history loads, then the composer', async () => {
    const h = held()
    vi.stubGlobal('fetch', vi.fn().mockImplementationOnce(h.fetch))
    const user = userEvent.setup()
    const view = chat()
    await waitFor(() => expect(box()).not.toBeDisabled())
    blinkDropsFocusWhenDisabled()
    await user.type(box(), 'q{Enter}')
    await waitFor(() => expect(h.release).toBeTypeOf('function'))
    expect(document.activeElement).toBe(document.body)
    view.rerender(<ChatInterface conversationId="conv-2" currentUser={{}} />)
    await turnEnded()
    expect(document.activeElement).toBe(document.body)
    await act(async () => history.conv2({ messages: [] }))
    await waitFor(() => expect(box()).toHaveFocus())
    h.release(answerBody(1))
  })
})

// The turn timeout ends a turn through the same path: its Try again has focus.
describe.each([
  ['chat', chat],
  ['pane', pane],
])('%s, N47 timeout', (_surface, mount) => {
  beforeEach(() => vi.useFakeTimers({ shouldAdvanceTime: true }))
  afterEach(() => vi.useRealTimers())

  it('6 a turn stopped by the limit: its Try again has focus, described by the timeout text', async () => {
    const enc = new TextEncoder()
    let ctl
    const body = new ReadableStream({ start: (c) => (ctl = c) })
    vi.stubGlobal('fetch', vi.fn().mockImplementationOnce(async () => new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })))
    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
    mount()
    await waitFor(() => expect(box()).not.toBeDisabled())
    blinkDropsFocusWhenDisabled()
    await user.type(box(), 'q{Enter}')
    ctl.enqueue(enc.encode(started('run-1')))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(241_000)
    })
    await waitFor(() => expect(box()).not.toBeDisabled())
    await act(async () => {
      await vi.advanceTimersByTimeAsync(50)
    })
    const retry = tryAgainOf(lastBubble())
    expect(retry).toHaveFocus()
    expect(document.getElementById(retry.getAttribute('aria-describedby')).textContent.trim()).toBe(TIMEOUT_TEXT)
  })
})
