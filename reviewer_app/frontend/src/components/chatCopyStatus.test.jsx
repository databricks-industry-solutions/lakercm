import { StrictMode } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import RELAY_CUT from '../api/fixtures/relay_stream_cut.json'
import ChatInterface from './ChatInterface/ChatInterface'
import ReviewerAssistantPane from './ReviewerAssistant/ReviewerAssistantPane'
import MessageBubble from './MessageBubble/MessageBubble'

// Copy says what happened. Each bubble's actions row has a visually
// hidden polite status span: "Response copied", or the failure text, for
// 1.5 s, restarted by each click. A failure also shows on the button (warning
// icon + title) until the next Copy. chat-error-live is never touched. The
// empty status is committed on its own at each click, and a write that
// settles after the unmount starts nothing.

vi.mock('../api/chatApi', async (importOriginal) => ({
  ...(await importOriginal()),
  getConversation: vi.fn(async () => ({ messages: [] })),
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
    start: () => {},
    stop: async () => '',
    committedPhrases: [],
    interimText: '',
    error: null,
    supported: false,
  }),
}))

const DONE = 'Response copied'
const FAILED = "Couldn't copy the response. Select the text and copy it instead."
const STOPPED = 'The assistant stopped before finishing. See the app logs.'
const UNREACHABLE = 'The assistant could not be reached. See the app logs.'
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
const sse = (bytes) => new Response(bytes, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })
const answering = (...bodies) => {
  const f = vi.fn()
  for (const b of bodies) f.mockImplementationOnce(async () => sse(b))
  return f
}

beforeAll(() => {
  if (!Element.prototype.scrollTo) Element.prototype.scrollTo = () => {}
})
beforeEach(() => {
  vi.unstubAllGlobals()
  window.localStorage.clear()
})
afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

const chat = () => render(<ChatInterface conversationId="conv-1" currentUser={{}} />)
const pane = () =>
  render(
    <ReviewerAssistantPane
      documentId="doc-1"
      currentUser={{ workspace_host: '', experiment_id: '', transcription_available: false }}
      onClose={() => {}}
      fieldLabelForKey={(k) => k}
    />
  )
const box = () => screen.getByRole('textbox')
const turnEnded = async () => {
  await waitFor(() => expect(box()).not.toBeDisabled())
  await act(async () => new Promise((r) => setTimeout(r, 20)))
}
const bubbles = () => [...document.querySelectorAll('.msg--assistant')]
const copyOf = (bubble) => within(bubble).getByRole('button', { name: 'Copy response' })
// Not a data-testid: the reading-order check collects every [data-testid].
const statusOf = (bubble) => {
  const s = bubble.querySelector('[data-copy-status]')
  expect(s).not.toBeNull()
  return s
}
const statuses = () => [...document.querySelectorAll('[data-copy-status]')]
const onlyStatus = () => {
  expect(statuses()).toHaveLength(1)
  return statuses()[0]
}
const liveRegion = () => screen.getByTestId('chat-error-live')

describe.each([
  ['chat', chat],
  ['pane', pane],
])('%s', (_surface, mount) => {
  it('1 success: the bubble\'s status reads exactly "Response copied"', async () => {
    vi.stubGlobal('fetch', answering(answerBody(1)))
    const user = userEvent.setup()
    mount()
    await user.type(box(), 'q{Enter}')
    await turnEnded()
    const [b] = bubbles()
    expect(statusOf(b).textContent).toBe('')
    await user.click(copyOf(b))
    expect(statusOf(b).textContent).toBe(DONE)
    expect(copyOf(b)).toHaveAttribute('title', 'Copied')
  })

  it.each([
    ['writeText rejects', () => vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValue(new DOMException('denied', 'NotAllowedError'))],
    ['navigator.clipboard is missing', () => Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true })],
  ])('2 failure (%s): the status reads the failure text, and the button shows it', async (_how, breakIt) => {
    vi.stubGlobal('fetch', answering(answerBody(1)))
    const user = userEvent.setup()
    mount()
    await user.type(box(), 'q{Enter}')
    await turnEnded()
    const [b] = bubbles()
    breakIt()
    await user.click(copyOf(b))
    expect(statusOf(b).textContent).toBe(FAILED)
    expect(copyOf(b)).toHaveAttribute('title', FAILED)
    expect(copyOf(b)).not.toHaveClass('msg__action-btn--success')
    expect(copyOf(b).querySelector('svg rect')).toBeNull()
    // The warning icon (the only aria-hidden svg), not the check mark, at the
    // row's 16 px.
    const warning = copyOf(b).querySelector('svg[aria-hidden="true"]')
    expect(warning).not.toBeNull()
    expect(warning).toHaveAttribute('width', '16')
    expect(copyOf(b).querySelector('svg polyline')).toBeNull()
  })

  it('4 chat-error-live keeps its text through a Copy on an earlier bubble', async () => {
    vi.stubGlobal('fetch', answering(answerBody(1), emptyErrorBody(2)))
    const user = userEvent.setup()
    mount()
    await user.type(box(), 'first{Enter}')
    await turnEnded()
    await user.type(box(), 'second{Enter}')
    await turnEnded()
    expect(liveRegion().textContent).toBe(UNREACHABLE)
    const [first, errored] = bubbles()
    await user.click(copyOf(first))
    expect(statusOf(first).textContent).toBe(DONE)
    expect(liveRegion().textContent).toBe(UNREACHABLE)
    // The error bubble's own Copy (its content is the error text) is the same.
    await user.click(copyOf(errored))
    expect(statusOf(errored).textContent).toBe(DONE)
    expect(liveRegion().textContent).toBe(UNREACHABLE)
  })

  it('5 an incomplete bubble: the same status, and Copy writes what N49 wrote', async () => {
    vi.stubGlobal('fetch', answering(RELAY_CUT.browser))
    const user = userEvent.setup()
    mount()
    await user.type(box(), 'how many documents wait?{Enter}')
    await turnEnded()
    const [b] = bubbles()
    await user.click(copyOf(b))
    expect(statusOf(b).textContent).toBe(DONE)
    expect(await navigator.clipboard.readText()).toBe(`Incomplete answer:\n\n${PARTIAL}\n\n${STOPPED}`)
  })

  it('8 the status takes no focus, has no id, and is in no aria-describedby', async () => {
    vi.stubGlobal('fetch', answering(RELAY_CUT.browser))
    const user = userEvent.setup()
    mount()
    await user.type(box(), 'how many documents wait?{Enter}')
    await turnEnded()
    const [b] = bubbles()
    const retry = within(b).getByRole('button', { name: 'Try again' })
    const before = retry.getAttribute('aria-describedby')
    await user.click(copyOf(b))
    const s = statusOf(b)
    expect(s.id).toBe('')
    expect(s.hasAttribute('tabindex')).toBe(false)
    expect(retry.getAttribute('aria-describedby')).toBe(before)
    expect(before.split(' ')).toHaveLength(2)
  })
})

// The timing, on the bubble itself (shared by both surfaces): fake
// setTimeout/clearTimeout only, a clipboard the test controls.
describe('timing', () => {
  let writes
  const clipboard = (mode = 'ok') => {
    writes = []
    const writeText = vi.fn(
      (text) =>
        new Promise((resolve, reject) => {
          const w = { text, resolve, reject }
          writes.push(w)
          if (mode === 'ok') resolve()
          if (mode === 'fail') reject(new DOMException('denied', 'NotAllowedError'))
        })
    )
    Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true })
  }
  const bubble = (id, content = `Answer ${id}.`) => <MessageBubble key={id} message={{ id, role: 'assistant', content }} />
  const click = async (el) => {
    await act(async () => {
      el.click()
    })
  }
  const advance = (ms) => act(() => vi.advanceTimersByTime(ms))
  beforeEach(() => vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] }))

  it('3a the status exists before the click, polite and atomic, and is empty again after 1.5 s', async () => {
    clipboard()
    render(bubble('a'))
    const s = onlyStatus()
    expect(s.textContent).toBe('')
    expect(s).toHaveAttribute('aria-live', 'polite')
    expect(s).toHaveAttribute('aria-atomic', 'true')
    expect(s).toHaveClass('msg-live-region')
    await click(screen.getByRole('button', { name: 'Copy response' }))
    expect(s.textContent).toBe(DONE)
    advance(1499)
    expect(s.textContent).toBe(DONE)
    advance(1)
    expect(s.textContent).toBe('')
    expect(screen.getByRole('button', { name: 'Copy response' })).toHaveAttribute('title', 'Copy response')
  })

  it('3b a failure: the status clears after 1.5 s, the button keeps the failure until the next Copy', async () => {
    clipboard('fail')
    render(bubble('a'))
    const s = onlyStatus()
    const btn = screen.getByRole('button', { name: 'Copy response' })
    await click(btn)
    expect(s.textContent).toBe(FAILED)
    advance(1500)
    expect(s.textContent).toBe('')
    expect(btn).toHaveAttribute('title', FAILED)
    clipboard('ok')
    await click(btn)
    expect(s.textContent).toBe(DONE)
    expect(btn).toHaveAttribute('title', 'Copied')
  })

  it('6 two bubbles copied 500 ms apart: each shows and clears its own status', async () => {
    clipboard()
    render(
      <>
        {bubble('a')}
        {bubble('b')}
      </>
    )
    expect(statuses()).toHaveLength(2)
    const [sa, sb] = statuses()
    const [ca, cb] = screen.getAllByRole('button', { name: 'Copy response' })
    await click(ca)
    advance(500)
    await click(cb)
    expect([sa.textContent, sb.textContent]).toEqual([DONE, DONE])
    advance(1000)
    expect([sa.textContent, sb.textContent]).toEqual(['', DONE])
    advance(500)
    expect([sa.textContent, sb.textContent]).toEqual(['', ''])
  })

  it('7a a second click 1 s later restarts the 1.5 s', async () => {
    clipboard()
    render(bubble('a'))
    const s = onlyStatus()
    const btn = screen.getByRole('button', { name: 'Copy response' })
    await click(btn)
    advance(1000)
    await click(btn)
    expect(s.textContent).toBe(DONE)
    advance(1499)
    expect(s.textContent).toBe(DONE)
    advance(1)
    expect(s.textContent).toBe('')
  })

  it('7b a double click whose writes overlap: the 1.5 s counts from the second write', async () => {
    clipboard('hold')
    render(bubble('a'))
    const s = onlyStatus()
    const btn = screen.getByRole('button', { name: 'Copy response' })
    await click(btn)
    await click(btn)
    expect(writes).toHaveLength(2)
    await act(async () => writes[0].resolve())
    advance(1000)
    await act(async () => writes[1].resolve())
    expect(s.textContent).toBe(DONE)
    advance(1000)
    expect(s.textContent).toBe(DONE)
    advance(500)
    expect(s.textContent).toBe('')
  })

  it('7c the same words twice are emptied first, so the second is a change', async () => {
    clipboard('hold')
    render(bubble('a'))
    const s = onlyStatus()
    const btn = screen.getByRole('button', { name: 'Copy response' })
    await click(btn)
    await act(async () => writes[0].resolve())
    expect(s.textContent).toBe(DONE)
    await click(btn)
    expect(s.textContent).toBe('')
    await act(async () => writes[1].resolve())
    expect(s.textContent).toBe(DONE)
  })

  // Every path commits the empty status on its own before the outcome. With no
  // clipboard API the handler never awaits, so without that React batches the
  // empty status and the same failure text into no DOM change at all.
  it.each([
    ['navigator.clipboard is missing', () => Object.defineProperty(navigator, 'clipboard', { value: undefined, configurable: true }), FAILED],
    ['writeText rejects', () => clipboard('fail'), FAILED],
    ['writeText resolves', () => clipboard(), DONE],
  ])('7d a second click inside 1.5 s (%s) changes the status in the DOM', async (_how, setUp, text) => {
    setUp()
    render(bubble('a'))
    const s = onlyStatus()
    const btn = screen.getByRole('button', { name: 'Copy response' })
    await click(btn)
    expect(s.textContent).toBe(text)
    advance(500)
    // Records are kept in the callback: once delivered, takeRecords() no
    // longer returns them.
    const mutations = []
    const observer = new MutationObserver((records) => mutations.push(...records))
    observer.observe(s, { childList: true, characterData: true, subtree: true })
    await click(btn)
    mutations.push(...observer.takeRecords())
    observer.disconnect()
    // The text was taken out of the span, then put back.
    const removed = mutations.flatMap((m) => [...m.removedNodes].map((n) => n.textContent))
    expect(removed).toContain(text)
    expect(s.textContent).toBe(text)
  })

  it('9 unmounting clears the pending timer', async () => {
    clipboard()
    const view = render(bubble('a'))
    await click(screen.getByRole('button', { name: 'Copy response' }))
    expect(vi.getTimerCount()).toBe(1)
    view.unmount()
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each([
    ['resolves', (w) => w.resolve()],
    ['rejects', (w) => w.reject(new DOMException('denied', 'NotAllowedError'))],
  ])('9b a write that %s after the unmount starts no timer', async (_how, settle) => {
    clipboard('hold')
    const view = render(bubble('a'))
    await click(screen.getByRole('button', { name: 'Copy response' }))
    expect(writes).toHaveLength(1)
    view.unmount()
    await act(async () => settle(writes[0]))
    expect(vi.getTimerCount()).toBe(0)
  })

  it('9c under StrictMode (as main.jsx renders the app), Copy still reports and clears', async () => {
    clipboard()
    render(<StrictMode>{bubble('a')}</StrictMode>)
    const s = onlyStatus()
    await click(screen.getByRole('button', { name: 'Copy response' }))
    expect(s.textContent).toBe(DONE)
    advance(1500)
    expect(s.textContent).toBe('')
  })
})
