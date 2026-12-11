import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { HttpAgent } from '@ag-ui/client'
import RELAY_CUT from './fixtures/relay_stream_cut.json'

// Chat failures with NO HTTP status on the hop from the browser to
// /api/copilotkit. fetch rejects before any response, the body read fails
// mid-reply, or the body ends before the run does. The bubble shows a fixed text,
// not the browser's own words ("Failed to fetch", "network error", "terminated", a
// JSON SyntaxError), and nothing reaches the console. A cut after
// RUN_FINISHED replaced the finished answer, and a body that ended cleanly
// before the run ended showed the partial answer as if it were complete.
//
// relayFetch now turns a rejected fetch into one RUN_ERROR relay_unreachable
// (an abort still rejects unchanged), and passes every 2xx body on through
// guardRunStream: complete SSE events byte for byte, then, if the read fails
// or the body ends before the run's RUN_FINISHED or RUN_ERROR, one RUN_ERROR
// relay_stream_cut or relay_stream_ended. Nothing is added once the run ended.
//
// The REAL chatApi.js and the real @ag-ui/client HttpAgent; only fetch is
// stubbed. The wordings of A2/A3 and B2/B3 (Firefox, Safari) are the engines'
// known messages: the fix maps every rejection that isn't an abort the same way.

const UNREACHABLE =
  'The chat service could not be reached. Check your connection, or reload the page and sign in again.'
const CUT =
  'The connection to the chat service dropped before the answer finished. Try again in a moment.'
const ENDED = 'The chat service ended the answer before it finished. Try again, or see the app logs.'
const STOPPED = 'The assistant stopped before finishing. See the app logs.'

const enc = new TextEncoder()
const PARTIAL = RELAY_CUT.partial_text
// What the relay sends for a turn before its cut: RUN_STARTED, the durability
// frame, TEXT_MESSAGE_START and one TEXT_MESSAGE_CONTENT (the relay's bytes).
const PARTIAL_FRAMES = RELAY_CUT.browser.slice(
  0,
  RELAY_CUT.browser.lastIndexOf('data: {"type": "RUN_ERROR"')
)
// The next event, cut halfway (no closing quote, brace or blank line).
const HALF_FRAME =
  'data: {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": " waiting for rev'
const END_FRAMES =
  'data: {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": " waiting for review."}\n\n' +
  'data: {"type": "TEXT_MESSAGE_END", "messageId": "m1"}\n\n' +
  'data: {"type": "RUN_FINISHED", "threadId": "conv-1", "runId": "run-1"}\n\n'

const PARTIAL_EVENTS = [
  { type: 'durability', state: 'durable', reason: null },
  { type: 'message_start', message_id: 'm1' },
  { type: 'token', content: PARTIAL },
]
const FULL_EVENTS = [...PARTIAL_EVENTS, { type: 'token', content: ' waiting for review.' }]
const DONE = { type: 'done' }
const errorThenDone = (text) => [{ type: 'error', content: text }, DONE]

const typeError = (message, cause) => {
  const error = new TypeError(message)
  if (cause) error.cause = cause
  return error
}
const abortReason = (init) =>
  init?.signal?.reason ?? new DOMException('signal is aborted without reason', 'AbortError')

// A 200 event stream: `bytes`, then `end` ('close', an Error, or 'abort': stay
// open until the request's signal aborts, then error with its reason).
const streamAnswer = (bytes, end, init) =>
  new Response(
    new ReadableStream({
      start(controller) {
        if (bytes) controller.enqueue(enc.encode(bytes))
        if (end === 'close') {
          setTimeout(() => controller.close(), 5)
        } else if (end === 'abort') {
          init?.signal?.addEventListener('abort', () => controller.error(abortReason(init)), {
            once: true,
          })
        } else {
          setTimeout(() => controller.error(end), 5)
        }
      },
    }),
    { status: 200, headers: { 'Content-Type': 'text/event-stream' } }
  )

const rejectWith = (error) => () => {
  throw error
}

// [case, what fetch does, the events both surfaces yield]
const CASES = [
  // (A) fetch rejects before any response.
  ['A1 Failed to fetch (Chrome)', rejectWith(typeError('Failed to fetch')), errorThenDone(UNREACHABLE)],
  [
    'A2 NetworkError (Firefox)',
    rejectWith(typeError('NetworkError when attempting to fetch resource.')),
    errorThenDone(UNREACHABLE),
  ],
  ['A3 Load failed (Safari)', rejectWith(typeError('Load failed')), errorThenDone(UNREACHABLE)],
  [
    'A4 fetch failed (node, with a cause)',
    rejectWith(typeError('fetch failed', new Error('connect ECONNREFUSED 127.0.0.1:8000'))),
    errorThenDone(UNREACHABLE),
  ],
  // (B) a 200 and some frames, then the body read rejects (the network or the
  // Apps proxy cutting the stream, e.g. during a reviewer roll).
  [
    'B1 network error (Chrome)',
    (init) => streamAnswer(PARTIAL_FRAMES, typeError('network error'), init),
    [...PARTIAL_EVENTS, ...errorThenDone(CUT)],
  ],
  [
    'B2 Error in body stream (Firefox)',
    (init) => streamAnswer(PARTIAL_FRAMES, typeError('Error in body stream'), init),
    [...PARTIAL_EVENTS, ...errorThenDone(CUT)],
  ],
  [
    'B3 Load failed (Safari)',
    (init) => streamAnswer(PARTIAL_FRAMES, typeError('Load failed'), init),
    [...PARTIAL_EVENTS, ...errorThenDone(CUT)],
  ],
  [
    'B4 terminated (node, with a cause)',
    (init) => streamAnswer(PARTIAL_FRAMES, typeError('terminated', new Error('other side closed')), init),
    [...PARTIAL_EVENTS, ...errorThenDone(CUT)],
  ],
  [
    'B5 a cut inside an event',
    (init) => streamAnswer(PARTIAL_FRAMES + HALF_FRAME, typeError('network error'), init),
    [...PARTIAL_EVENTS, ...errorThenDone(CUT)],
  ],
  [
    'B6 a cut before any event',
    (init) => streamAnswer('', typeError('network error'), init),
    errorThenDone(CUT),
  ],
  [
    'B7 a cut after RUN_FINISHED keeps the answer',
    (init) => streamAnswer(PARTIAL_FRAMES + END_FRAMES, typeError('network error'), init),
    [...FULL_EVENTS, DONE],
  ],
  // (C) the body ENDS cleanly before the run does (no RUN_FINISHED/RUN_ERROR).
  [
    'C1 a clean end after a partial answer',
    (init) => streamAnswer(PARTIAL_FRAMES, 'close', init),
    [...PARTIAL_EVENTS, ...errorThenDone(ENDED)],
  ],
  [
    'C2 a clean end inside an event',
    (init) => streamAnswer(PARTIAL_FRAMES + HALF_FRAME, 'close', init),
    [...PARTIAL_EVENTS, ...errorThenDone(ENDED)],
  ],
  ['C3 a 200 with an empty body', (init) => streamAnswer('', 'close', init), errorThenDone(ENDED)],
  // Control: the whole turn, unchanged.
  [
    'K the whole turn',
    (init) => streamAnswer(PARTIAL_FRAMES + END_FRAMES, 'close', init),
    [...FULL_EVENTS, DONE],
  ],
]

const SURFACES = [
  ['streamChatAGUI', (api, signal) => api.streamChatAGUI('conv-1', 'hi', signal, 'auto')],
  [
    'streamReviewerAgent',
    (api, signal) => api.streamReviewerAgent('conv-1', 'hi', 'doc-1', signal, 'auto'),
  ],
]

const collect = async (iterable) => {
  const out = []
  for await (const event of iterable) out.push(event)
  return out
}

// A fresh module per test, so each one gets its own HttpAgent singletons.
const loadApi = async () => {
  vi.resetModules()
  return import('./chatApi')
}

let console_
beforeEach(() => {
  vi.unstubAllGlobals()
  console_ = {
    warn: vi.spyOn(console, 'warn').mockImplementation(() => {}),
    error: vi.spyOn(console, 'error').mockImplementation(() => {}),
  }
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

const expectASilentConsole = () => {
  expect(console_.warn).not.toHaveBeenCalled()
  expect(console_.error).not.toHaveBeenCalled()
}

describe('the texts', () => {
  it('are the fixed N45 texts, exported for the tests and the components', async () => {
    const api = await loadApi()
    expect(api.RELAY_UNREACHABLE_TEXT).toBe(UNREACHABLE)
    expect(api.RELAY_STREAM_CUT_TEXT).toBe(CUT)
    expect(api.RELAY_STREAM_ENDED_TEXT).toBe(ENDED)
  })
})

describe.each(SURFACES)('%s: no HTTP status', (_name, run) => {
  it.each(CASES)('%s', async (_case, impl, expected) => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url, init) => impl(init))
    )
    const events = await collect(run(await loadApi()))

    expect(events).toEqual(expected)
    expectASilentConsole()
  })

  // (D) our side stops the turn (/chat switching conversation, the pane
  // unmounting): still silent, with no error.
  it('D1 an abort before the response', async () => {
    const fetch_ = vi.fn(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          if (init?.signal?.aborted) return reject(abortReason(init))
          init?.signal?.addEventListener('abort', () => reject(abortReason(init)), { once: true })
        })
    )
    vi.stubGlobal('fetch', fetch_)
    const controller = new AbortController()
    const events = collect(run(await loadApi(), controller.signal))
    await vi.waitFor(() => expect(fetch_).toHaveBeenCalled())
    controller.abort()

    expect(await events).toEqual([DONE])
    expectASilentConsole()
  })

  it('D2 an abort mid-body, after the first token', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (_url, init) => streamAnswer(PARTIAL_FRAMES, 'abort', init))
    )
    const controller = new AbortController()
    const events = []
    for await (const event of run(await loadApi(), controller.signal)) {
      events.push(event)
      if (event.type === 'token') controller.abort()
    }
    await new Promise((resolve) => setTimeout(resolve, 30))

    expect(events).toEqual([...PARTIAL_EVENTS, DONE])
    expectASilentConsole()
  })
})

// The guard itself. Bodies come in small chunks here: the adapter cases above
// answer in one chunk, and an event split across reads (or a UTF-8 character
// split across chunks) is where a guard can stall or garble.

const UTF8_END_FRAMES =
  'data: {"type": "TEXT_MESSAGE_CONTENT", "messageId": "m1", "delta": " — café ✓"}\n\n' +
  'data: {"type": "TEXT_MESSAGE_END", "messageId": "m1"}\n\n' +
  'data: {"type": "RUN_FINISHED", "threadId": "conv-1", "runId": "run-1"}\n\n'
const FULL = PARTIAL_FRAMES + UTF8_END_FRAMES

// A body handed out in `size`-byte chunks, one per read, then `end` (close or
// an Error). highWaterMark 0: nothing is read ahead of the consumer.
const chunked = (bytes, size, end = 'close', hooks = {}) => {
  const all = enc.encode(bytes)
  let at = 0
  return new ReadableStream(
    {
      pull(controller) {
        if (at < all.length) {
          controller.enqueue(all.slice(at, at + size))
          at += size
          return
        }
        if (end === 'close') controller.close()
        else controller.error(end)
      },
      cancel(reason) {
        hooks.cancelled = reason ?? 'no reason'
      },
    },
    { highWaterMark: 0 }
  )
}
const sse200 = (body, headers = {}) =>
  new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream', ...headers } })

const guarded = async (body) => {
  const { relayFetch } = await loadApi()
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => sse200(body))
  )
  return relayFetch('/api/copilotkit', {})
}

const chatEvents = async (fetchImpl) => {
  const api = await loadApi()
  vi.stubGlobal('fetch', vi.fn(fetchImpl))
  return collect(api.streamChatAGUI('conv-1', 'hi', undefined, 'auto'))
}

const frame = (event) => `data: ${JSON.stringify(event)}\n\n`
const runError = (message, code) => frame({ type: 'RUN_ERROR', message, code })

describe('guardRunStream (through relayFetch)', () => {
  it.each([1, 2, 3, 7, 64, 100000])('passes the same bytes on for %i-byte chunks', async (size) => {
    const response = await guarded(chunked(FULL, size))
    expect(await response.text()).toBe(FULL)
  })

  it.each([1, 3])(
    'gives the same events for %i-byte chunks as for one chunk (UTF-8 split across chunks)',
    async (size) => {
      const one = await chatEvents(async () => sse200(chunked(FULL, 1 << 20)))
      const split = await chatEvents(async () => sse200(chunked(FULL, size)))

      expect(split).toEqual(one)
      expect(
        one
          .filter((e) => e.type === 'token')
          .map((e) => e.content)
          .join('')
      ).toBe(`${PARTIAL} — café ✓`)
      expect(one.some((e) => e.type === 'error')).toBe(false)
    }
  )

  it('still passes on a last event that lacks its blank line, as the library dispatches it', async () => {
    const events = await chatEvents(async () => sse200(chunked(FULL.slice(0, -2), 5)))
    expect(events.some((e) => e.type === 'error')).toBe(false)
    expect(events[events.length - 1]).toEqual(DONE)
  })

  it("adds nothing after the relay's own RUN_ERROR when the body then fails", async () => {
    const events = await chatEvents(async () =>
      sse200(chunked(RELAY_CUT.browser, 9, new TypeError('network error')))
    )
    expect(events.filter((e) => e.type === 'error')).toEqual([{ type: 'error', content: STOPPED }])
  })

  it('reopens on a second RUN_STARTED: a cut after it still gets the frame', async () => {
    const started = { type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-1' }
    const finished = { type: 'RUN_FINISHED', threadId: 'conv-1', runId: 'run-1' }
    const second = { type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-2' }
    const bytes = frame(started) + frame(finished) + frame(second)
    const response = await guarded(chunked(bytes, 13, new TypeError('network error')))

    expect(await response.text()).toBe(bytes + runError(CUT, 'relay_stream_cut'))
  })

  it("passes SSE comments and keepalives on, and they don't end the run", async () => {
    const keepalive = ': keepalive\n\n'
    const cut = keepalive + PARTIAL_FRAMES + keepalive
    const response = await guarded(chunked(cut, 6, new TypeError('network error')))
    expect(await response.text()).toBe(cut + runError(CUT, 'relay_stream_cut'))

    const whole = keepalive + FULL + keepalive
    const finished = await guarded(chunked(whole, 6))
    expect(await finished.text()).toBe(whole)
  })

  it('errors with the same AbortError when the body read aborts', async () => {
    const abort = new DOMException('signal is aborted without reason', 'AbortError')
    const response = await guarded(chunked(PARTIAL_FRAMES, 50, abort))
    await expect(response.text()).rejects.toBe(abort)
  })

  it('rejects with the same AbortError when fetch aborts', async () => {
    const { relayFetch } = await loadApi()
    const abort = new DOMException('The operation was aborted.', 'AbortError')
    vi.stubGlobal('fetch', vi.fn(rejectWith(abort)))
    await expect(relayFetch('/api/copilotkit', {})).rejects.toBe(abort)
  })

  it('passes a cancel on to the real body', async () => {
    const hooks = {}
    const response = await guarded(chunked(FULL, 4, 'close', hooks))
    const reader = response.body.getReader()
    await reader.read()
    await reader.cancel('stop')
    expect(hooks.cancelled).toBe('stop')
  })

  it("keeps a 204, a protobuf answer, and a 200's status and headers", async () => {
    const { relayFetch } = await loadApi()
    const noBody = new Response(null, { status: 204 })
    vi.stubGlobal('fetch', vi.fn(async () => noBody))
    expect(await relayFetch('/api/copilotkit', {})).toBe(noBody)

    const protobuf = new Response(new Uint8Array([1, 2, 3]), {
      status: 200,
      headers: { 'Content-Type': 'application/vnd.ag-ui.event+proto' },
    })
    vi.stubGlobal('fetch', vi.fn(async () => protobuf))
    expect(await relayFetch('/api/copilotkit', {})).toBe(protobuf)

    vi.stubGlobal('fetch', vi.fn(async () => sse200(FULL, { 'X-Test': '1' })))
    const response = await relayFetch('/api/copilotkit', {})
    expect([
      response.status,
      response.headers.get('content-type'),
      response.headers.get('x-test'),
    ]).toEqual([200, 'text/event-stream', '1'])
  })

  it('hands an unfinished event over the library cap on as it is', async () => {
    const huge = 'data: ' + 'x'.repeat(10 * 1024 * 1024 + 10)
    const response = await guarded(chunked(huge, 1 << 20))
    expect(await response.text()).toBe(huge)
  })
})

describe('the library on a guarded body (a real HttpAgent)', () => {
  it('a body error mid-reply is a RUN_ERROR, not a failed run, and logs nothing', async () => {
    const { relayFetch } = await loadApi()
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => sse200(chunked(PARTIAL_FRAMES, 11, new TypeError('terminated'))))
    )
    const agent = new HttpAgent({ url: '/api/copilotkit', fetch: relayFetch })
    agent.threadId = 'conv-1'
    let error = null
    let failed = null
    await agent.runAgent(
      {},
      {
        onRunErrorEvent: ({ event }) => {
          error = event
        },
        onRunFailed: ({ error: e }) => {
          failed = e
        },
      }
    )

    expect(failed).toBeNull()
    expect(error).toMatchObject({ type: 'RUN_ERROR', message: CUT, code: 'relay_stream_cut' })
    expectASilentConsole()
  })
})
