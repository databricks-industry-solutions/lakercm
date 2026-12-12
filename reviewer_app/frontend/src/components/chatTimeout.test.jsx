import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ChatInterface from './ChatInterface/ChatInterface'
import ReviewerAssistantPane from './ReviewerAssistant/ReviewerAssistantPane'

// A chat turn that sends nothing for 4 minutes is stopped, on /chat
// (ChatInterface) and in the in-document pane (ReviewerAssistantPane). Each
// surface aborts the stream first, then marks the bubble with the partial-answer rule.
// The real chatApi.js and HttpAgent run; only fetch is stubbed, with fake
// timers. The limit and its texts are literal values here, not imports, so
// both surfaces are pinned to the same 240 s and the same words: changing one
// constant turns cases 1 and 5b (or X, for the exception text) red on that
// surface. Case 7: every AG-UI event resets the limit, including the ones the
// adapter yields nothing for (chatApi.js's onActivity).

const flags = vi.hoisted(() => ({ throwOnDurability: false }))
vi.mock('../api/chatApi', async (importOriginal) => ({
  ...(await importOriginal()),
  getConversation: vi.fn().mockResolvedValue({ messages: [] }),
}))
vi.mock('./ConversationDurabilityNotice/conversationDurabilityStore', async (importOriginal) => {
  const real = await importOriginal()
  return {
    ...real,
    reportConversationDurability: (...args) => {
      if (flags.throwOnDurability) throw new Error('boom')
      return real.reportConversationDurability(...args)
    },
  }
})
vi.mock('../api/lakeRcmApi', () => ({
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

const IDLE_MS = 240_000
const TIMEOUT_TEXT =
  'The chat service sent nothing for 4 minutes, so the answer was stopped. Try again, or see the app logs.'
const EXCEPTION_TEXT = 'This page hit an error, so the answer was stopped. Try again, or reload the page.'

const enc = new TextEncoder()
const frame = (e) => `data: ${JSON.stringify(e)}\n\n`
const started = (run = 'run-1') => frame({ type: 'RUN_STARTED', threadId: 'conv-1', runId: run })
const textStart = (id) => frame({ type: 'TEXT_MESSAGE_START', messageId: id, role: 'assistant' })
const content = (id, delta) => frame({ type: 'TEXT_MESSAGE_CONTENT', messageId: id, delta })
const textEnd = (id) => frame({ type: 'TEXT_MESSAGE_END', messageId: id })
const finished = (run = 'run-1') => frame({ type: 'RUN_FINISHED', threadId: 'conv-1', runId: run })
const TOOL =
  frame({ type: 'TOOL_CALL_START', toolCallId: 'tc1', toolCallName: 'search_documents' }) +
  frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc1', delta: '{}' }) +
  frame({ type: 'TOOL_CALL_END', toolCallId: 'tc1' })
const DURABILITY = frame({ type: 'CUSTOM', name: 'conversation_durability', value: { state: 'durable' } })
// Events the adapter yields nothing for: what opens them (yielded once, at the
// start), one per tick, and what closes them before RUN_FINISHED. The state
// events keep the same trace id, so no 'trace' is yielded after the first.
const SNAPSHOT = (progress) =>
  frame({ type: 'STATE_SNAPSHOT', snapshot: { last_trace_id: 'tr-1', progress } })
const ACTIVITY = {
  TOOL_CALL_ARGS: {
    open: frame({ type: 'TOOL_CALL_START', toolCallId: 'tc1', toolCallName: 'search_documents' }),
    tick: (i) => frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc1', delta: i === 1 ? '{"query":"x' : 'x' }),
    close:
      frame({ type: 'TOOL_CALL_ARGS', toolCallId: 'tc1', delta: '"}' }) +
      frame({ type: 'TOOL_CALL_END', toolCallId: 'tc1' }),
  },
  STATE_SNAPSHOT: { open: SNAPSHOT(0), tick: SNAPSHOT, close: '' },
  STATE_DELTA: {
    open: SNAPSHOT(0),
    tick: (i) => frame({ type: 'STATE_DELTA', delta: [{ op: 'replace', path: '/progress', value: i }] }),
    close: '',
  },
  'STEP_STARTED/STEP_FINISHED': {
    open: '',
    tick: (i) =>
      frame(
        i % 2
          ? { type: 'STEP_STARTED', stepName: `step-${(i + 1) / 2}` }
          : { type: 'STEP_FINISHED', stepName: `step-${i / 2}` }
      ),
    close: '',
  },
}

const openStream = () => {
  const s = { signal: null }
  s.body = new ReadableStream({
    start(c) {
      s.ctl = c
    },
  })
  s.send = (t) => {
    try {
      s.ctl.enqueue(enc.encode(t))
    } catch {
      /* the reader is gone */
    }
  }
  s.close = () => {
    try {
      s.ctl.close()
    } catch {
      /* already closed */
    }
  }
  return s
}
const fetchWith = (...streams) => {
  const f = vi.fn()
  for (const s of streams)
    f.mockImplementationOnce(async (_url, init) => {
      s.signal = init?.signal ?? null
      return new Response(s.body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
    })
  return f
}
const advance = async (ms) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

const sendOnTheChatPage = async () => {
  const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
  const view = render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
  const box = screen.getByRole('textbox')
  await waitFor(() => expect(box).not.toBeDisabled())
  await user.type(box, 'how many documents wait for review?{Enter}')
  return { user, view }
}
const pane = () => (
  <ReviewerAssistantPane
    documentId="doc-1"
    currentUser={{ workspace_host: '', experiment_id: '', transcription_available: false }}
    onClose={() => {}}
    fieldLabelForKey={(k) => k}
  />
)
const sendInThePane = async () => {
  const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime })
  const view = render(pane())
  await user.type(screen.getByRole('textbox'), 'check this')
  await user.click(screen.getByRole('button', { name: 'Send' }))
  return { user, view }
}
// A stop that isn't the limit: /chat switches conversation, the pane closes.
const switchConversation = (view) =>
  view.rerender(<ChatInterface conversationId="conv-2" currentUser={{}} />)
const closeThePane = (view) => view.unmount()

const last = () => {
  const all = document.querySelectorAll('.msg--assistant')
  return all[all.length - 1]
}
const lastText = () => last()?.querySelector('.msg__markdown, .msg__text')?.textContent || ''
const box = () => screen.getByRole('textbox')

beforeAll(() => {
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})
let console_
beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true })
  vi.unstubAllGlobals()
  window.localStorage.clear()
  flags.throwOnDurability = false
  console_ = {
    warn: vi.spyOn(console, 'warn').mockImplementation(() => {}),
    error: vi.spyOn(console, 'error').mockImplementation(() => {}),
  }
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe.each([
  ['chat', sendOnTheChatPage, switchConversation, EXCEPTION_TEXT],
  ['pane', sendInThePane, closeThePane, EXCEPTION_TEXT],
])('%s', (_name, send, stopByTheUser, exceptionText) => {
  it('1 tokens, then no event for the limit: aborted, nothing appended, marked incomplete', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started() + textStart('m1') + content('m1', 'Part one.'))
    await waitFor(() => expect(lastText()).toContain('Part one.'))
    await advance(IDLE_MS + 1_000)
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(s.signal.aborted).toBe(true)
    s.send(content('m1', ' Late.'))
    await advance(50)
    const b = last()
    expect(lastText()).not.toContain('Late.')
    expect(within(b).getByTestId('msg-incomplete-tag')).toBeInTheDocument()
    expect(within(b).getByTestId('msg-error-notice').textContent).toBe(TIMEOUT_TEXT)
    expect(within(b).getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    expect(within(b).queryByRole('button', { name: 'Mark response helpful' })).toBeNull()
    expect(console_.error).not.toHaveBeenCalled()
  })

  it('2 a tool in flight at the limit shows Stopped, not spinning', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started() + TOOL)
    await waitFor(() => expect(document.querySelector('.tool-card')).not.toBeNull())
    await advance(IDLE_MS + 1_000)
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(last().querySelector('.tool-card')).toHaveClass('tool-card--stopped')
    expect(last().querySelector('.tool-card__spinner')).toBeNull()
  })

  it('3 no tokens at the limit: the empty bubble shows the error, and a late answer cannot land', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started())
    await advance(IDLE_MS + 1_000)
    await waitFor(() => expect(box()).not.toBeDisabled())
    const b = last()
    expect(within(b).getByTestId('msg-error-notice').textContent.trim()).toBe(TIMEOUT_TEXT)
    expect(within(b).queryByTestId('msg-incomplete-tag')).toBeNull()
    expect(within(b).getByRole('button', { name: 'Try again' })).toBeInTheDocument()
    s.send(textStart('m1') + content('m1', 'Late answer.') + finished())
    await advance(50)
    expect(lastText()).not.toContain('Late answer.')
  })

  it('4 a stop by the user is silent: no mark, nothing announced, nothing logged', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    const { view } = await send()
    s.send(started() + textStart('m1') + content('m1', 'Part one.'))
    await waitFor(() => expect(lastText()).toContain('Part one.'))
    stopByTheUser(view)
    await advance(IDLE_MS + 10_000)
    expect(s.signal.aborted).toBe(true)
    expect(document.querySelector('.msg--error')).toBeNull()
    expect(document.querySelector('[data-testid="msg-incomplete-tag"]')).toBeNull()
    expect(screen.queryByTestId('chat-error-live')?.textContent ?? '').toBe('')
    expect(console_.error).not.toHaveBeenCalled()
  })

  it('5 a long turn that keeps sending past the old 120 s is never cut', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started() + textStart('m1') + content('m1', 'Start.'))
    await waitFor(() => expect(lastText()).toContain('Start.'))
    for (let i = 1; i <= 10; i++) {
      await advance(30_000)
      s.send(content('m1', ` t${i}.`))
    }
    await advance(50)
    expect(box()).toBeDisabled()
    expect(last()).not.toHaveClass('msg--error')
    s.send(textEnd('m1') + finished())
    s.close()
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(lastText()).toContain('t10.')
    expect(last()).not.toHaveClass('msg--error')
    expect(s.signal.aborted).toBe(false)
  })

  it('5b a gap just under the limit is not cut', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started() + textStart('m1') + content('m1', 'Before.'))
    await waitFor(() => expect(lastText()).toContain('Before.'))
    await advance(IDLE_MS - 1_000)
    s.send(content('m1', ' After.') + textEnd('m1') + finished())
    s.close()
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(lastText()).toContain('After.')
    expect(last()).not.toHaveClass('msg--error')
  })

  it('6 after the limit, Try again sends a new turn and the old bubble loses its button', async () => {
    const first = openStream()
    const second = openStream()
    vi.stubGlobal('fetch', fetchWith(first, second))
    const { user } = await send()
    first.send(started() + textStart('m1') + content('m1', 'Part one.'))
    await waitFor(() => expect(lastText()).toContain('Part one.'))
    await advance(IDLE_MS + 1_000)
    await waitFor(() => expect(box()).not.toBeDisabled())
    const old = last()
    await user.click(within(old).getByRole('button', { name: 'Try again' }))
    second.send(started('run-2') + textStart('m2') + content('m2', 'Second answer.') + textEnd('m2') + finished('run-2'))
    second.close()
    await waitFor(() => expect(lastText()).toContain('Second answer.'))
    await waitFor(() => expect(box()).not.toBeDisabled())
    expect(within(old).queryByRole('button', { name: 'Try again' })).toBeNull()
    expect(last()).not.toHaveClass('msg--error')
    expect(document.activeElement).toBe(box())
  })

  it.each(Object.keys(ACTIVITY))(
    '7 a turn that sends only %s every 30 s past the limit is never cut',
    async (kind) => {
      const { open, tick, close } = ACTIVITY[kind]
      const s = openStream()
      vi.stubGlobal('fetch', fetchWith(s))
      await send()
      s.send(started() + textStart('m1') + content('m1', 'Working.') + textEnd('m1') + open)
      await waitFor(() => expect(lastText()).toContain('Working.'))
      for (let i = 1; i <= 10; i++) {
        await advance(30_000)
        s.send(tick(i))
      }
      await advance(50)
      expect(s.signal.aborted).toBe(false)
      expect(box()).toBeDisabled()
      s.send(close + finished())
      s.close()
      await waitFor(() => expect(box()).not.toBeDisabled())
      expect(lastText()).toContain('Working.')
      expect(last()).not.toHaveClass('msg--error')
      expect(s.signal.aborted).toBe(false)
    }
  )

  it('X an error on the page mid-turn: the stream is stopped, then the bubble marked', async () => {
    const s = openStream()
    vi.stubGlobal('fetch', fetchWith(s))
    await send()
    s.send(started() + textStart('m1') + content('m1', 'Part one.') + TOOL)
    await waitFor(() => expect(document.querySelector('.tool-card')).not.toBeNull())
    flags.throwOnDurability = true
    s.send(DURABILITY)
    await waitFor(() => expect(box()).not.toBeDisabled())
    const b = last()
    expect(s.signal.aborted).toBe(true)
    expect(within(b).getByTestId('msg-incomplete-tag')).toBeInTheDocument()
    expect(within(b).getByTestId('msg-error-notice').textContent).toBe(exceptionText)
    expect(b.querySelector('.tool-card')).toHaveClass('tool-card--stopped')
  })
})
