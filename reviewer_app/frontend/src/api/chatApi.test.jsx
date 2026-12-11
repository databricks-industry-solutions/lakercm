import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen } from '@testing-library/react'
import { HttpAgent } from '@ag-ui/client'
import RELAY_503 from './fixtures/relay_run_error_503.json'
import ConversationDurabilityNotice, {
  CONVERSATION_DURABILITY_COPY,
} from '../components/ConversationDurabilityNotice/ConversationDurabilityNotice'
import {
  reportConversationDurability,
  resetConversationDurabilityForTests,
  seedConversationDurability,
} from '../components/ConversationDurabilityNotice/conversationDurabilityStore'

// The chat adapter against a REAL @ag-ui/client HttpAgent. Only fetch is
// stubbed: it answers with the SSE bytes the reviewer app's /api/copilotkit
// proxy sends, so the library's own parsing and event verification run as they
// do in the browser.
//
// Pinned here:
//   * the CUSTOM conversation_durability event the reviewer app adds becomes a
//     {type: 'durability'} event, on both chat surfaces' streams;
//   * a stream without it (an older reviewer app) yields none;
//   * the event has to come AFTER RUN_STARTED. The library fails a run whose
//     first event is anything else, which is why the contract places it right
//     after RUN_STARTED rather than in front of the upstream stream;
//   * each TEXT_MESSAGE_START becomes a {type: 'message_start'} event ahead of
//     its tokens, so the consumers can keep a turn's two model messages apart;
//   * the RUN_ERROR frame the proxy sends when the agent answers an error
//     status becomes one {type: 'error'} event with the proxy's fixed text,
//     with nothing logged to the console;
//   * when /api/copilotkit itself answers a non-2xx status, the error event
//     carries a fixed text for the status class, never the body, and nothing
//     is logged (relayFetch);
//   * a 2xx answer keeps its status, headers and bytes, and a fetch that
//     rejects without a status gives one relay_unreachable frame (relayFetch;
//     its stream cases are in chatApi.noStatus.test.jsx).

const sse = (events) => events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join('')

const answerWith = (events) =>
  vi.fn(
    async () =>
      new Response(sse(events), {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
  )

const RUN_STARTED = { type: 'RUN_STARTED', threadId: 'conv-1', runId: 'run-1' }
const RUN_FINISHED = { type: 'RUN_FINISHED', threadId: 'conv-1', runId: 'run-1' }
const ANSWER = [
  { type: 'TEXT_MESSAGE_START', messageId: 'm1', role: 'assistant' },
  { type: 'TEXT_MESSAGE_CONTENT', messageId: 'm1', delta: 'Hello' },
  { type: 'TEXT_MESSAGE_END', messageId: 'm1' },
]
const durability = (value) => ({ type: 'CUSTOM', name: 'conversation_durability', value })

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

const SURFACES = [
  ['streamChatAGUI', (api) => api.streamChatAGUI('conv-1', 'hi', undefined, 'auto')],
  [
    'streamReviewerAgent',
    (api) => api.streamReviewerAgent('conv-1', 'hi', 'doc-1', undefined, 'auto'),
  ],
]

beforeEach(() => {
  vi.unstubAllGlobals()
  act(() => resetConversationDurabilityForTests())
})

// Feed a turn's durability events into the notice store, as the surfaces' event
// loops do, and report whether the notice is up afterwards.
const noticeShown = () => screen.queryByText(CONVERSATION_DURABILITY_COPY) !== null

const noticeAfter = async (iterable) => {
  render(<ConversationDurabilityNotice />)
  for await (const event of iterable) {
    if (event.type === 'durability') act(() => reportConversationDurability(event))
  }
  return noticeShown()
}

afterEach(() => {
  vi.unstubAllGlobals()
})

describe.each(SURFACES)('%s: conversation durability', (_name, run) => {
  it('yields the durability event sent right after RUN_STARTED', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([
        RUN_STARTED,
        durability({ state: 'ephemeral', reason: 'checkpointer_init_failed' }),
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    const events = await collect(run(await loadApi()))

    expect(events).toContainEqual({
      type: 'durability',
      state: 'ephemeral',
      reason: 'checkpointer_init_failed',
    })
    // The rest of the turn is untouched.
    expect(events).toContainEqual({ type: 'token', content: 'Hello' })
    expect(events.filter((e) => e.type === 'error')).toEqual([])
    expect(events[events.length - 1]).toEqual({ type: 'done' })
    // It arrives before the answer, so the notice is up as the reply streams.
    const at = (type) => events.findIndex((e) => e.type === type)
    expect(at('durability')).toBeLessThan(at('token'))
  })

  it('passes durable through with a null reason', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([RUN_STARTED, durability({ state: 'durable', reason: null }), ...ANSWER, RUN_FINISHED])
    )
    const events = await collect(run(await loadApi()))
    expect(events).toContainEqual({ type: 'durability', state: 'durable', reason: null })
  })

  it('yields nothing new when the reviewer app sends no such event', async () => {
    // An older reviewer app. The notice must stay as it is, so no event at all.
    vi.stubGlobal('fetch', answerWith([RUN_STARTED, ...ANSWER, RUN_FINISHED]))
    const events = await collect(run(await loadApi()))
    expect(events.filter((e) => e.type === 'durability')).toEqual([])
    expect(events).toContainEqual({ type: 'token', content: 'Hello' })
  })

  it('ignores other CUSTOM events and passes malformed values through uncoerced', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([
        RUN_STARTED,
        { type: 'CUSTOM', name: 'something_else', value: { state: 'ephemeral' } },
        durability('ephemeral'),
        durability({ state: 'durable', reason: 'graph_memory' }),
        durability({ state: 7, reason: { code: 'x' } }),
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    const events = await collect(run(await loadApi()))
    // Passed on as received, so the store can see that each one is malformed
    // (and that the second is a durable it must not let clear a warning).
    const got = events.filter((e) => e.type === 'durability')
    expect(got).toHaveLength(3)
    expect(got[0].state).toBeUndefined()
    expect(got[0].reason).toBeUndefined()
    expect(got[1]).toEqual({ type: 'durability', state: 'durable', reason: 'graph_memory' })
    expect(got[2]).toEqual({ type: 'durability', state: 7, reason: { code: 'x' } })
  })

  it('never lets a malformed durable off the wire clear the notice', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([
        RUN_STARTED,
        durability({ state: 'ephemeral', reason: 'graph_memory' }),
        durability({ state: 'durable', reason: 42 }),
        durability({ state: 'durable', reason: { code: 'x' } }),
        durability({ state: 'durable', reason: 'graph_memory' }),
        durability({ state: 'durable' }),
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    expect(await noticeAfter(run(await loadApi()))).toBe(true)
  })

  it('still lets a valid /api/me seed apply after malformed events off the wire', async () => {
    // Malformed events change nothing, so they are not a newer stream value
    // that would outrank /api/me.
    vi.stubGlobal(
      'fetch',
      answerWith([
        RUN_STARTED,
        durability({ state: 'durable', reason: 42 }),
        durability({ state: 'ephemeral', reason: 42 }),
        durability('ephemeral'),
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    expect(await noticeAfter(run(await loadApi()))).toBe(false)
    act(() => seedConversationDurability({ state: 'ephemeral', reason: 'checkpointer_init_failed' }))
    expect(noticeShown()).toBe(true)
  })

  it('clears the notice on a well-formed durable off the wire', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([
        RUN_STARTED,
        durability({ state: 'ephemeral', reason: 'graph_memory' }),
        durability({ state: 'durable', reason: null }),
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    expect(await noticeAfter(run(await loadApi()))).toBe(false)
  })

  it('fails the turn if the event comes before RUN_STARTED (why it must not)', async () => {
    vi.stubGlobal(
      'fetch',
      answerWith([
        durability({ state: 'ephemeral', reason: 'graph_memory' }),
        RUN_STARTED,
        ...ANSWER,
        RUN_FINISHED,
      ])
    )
    const events = await collect(run(await loadApi()))
    expect(events.filter((e) => e.type === 'token')).toEqual([])
    expect(events.filter((e) => e.type === 'durability')).toEqual([])
    const errors = events.filter((e) => e.type === 'error')
    expect(errors).toHaveLength(1)
    expect(errors[0].content).toMatch(/RUN_STARTED/)
  })
})

// One turn as ag_ui_langgraph sends it when the model calls a tool: the first
// model message, the tool call and its result, then the second model message,
// each message in its own START/END pair with its own id.
const TWO_MESSAGES = [
  { type: 'TEXT_MESSAGE_START', messageId: 'm1', role: 'assistant' },
  { type: 'TEXT_MESSAGE_CONTENT', messageId: 'm1', delta: "I'll check the review queue." },
  { type: 'TEXT_MESSAGE_END', messageId: 'm1' },
  { type: 'TOOL_CALL_START', toolCallId: 't1', toolCallName: 'get_review_queue', parentMessageId: 'm1' },
  { type: 'TOOL_CALL_ARGS', toolCallId: 't1', delta: '{}' },
  { type: 'TOOL_CALL_END', toolCallId: 't1' },
  { type: 'TOOL_CALL_RESULT', messageId: 'r1', toolCallId: 't1', content: '[]', role: 'tool' },
  { type: 'TEXT_MESSAGE_START', messageId: 'm2', role: 'assistant' },
  { type: 'TEXT_MESSAGE_CONTENT', messageId: 'm2', delta: '## Review Queue' },
  { type: 'TEXT_MESSAGE_END', messageId: 'm2' },
]

const textEvents = (events) =>
  events.filter((e) => e.type === 'message_start' || e.type === 'token')

describe.each(SURFACES)('%s: model message boundaries', (_name, run) => {
  it('yields a message_start ahead of each model message, with its id', async () => {
    vi.stubGlobal('fetch', answerWith([RUN_STARTED, ...TWO_MESSAGES, RUN_FINISHED]))
    const events = await collect(run(await loadApi()))

    expect(events.filter((e) => e.type === 'error')).toEqual([])
    expect(textEvents(events)).toEqual([
      { type: 'message_start', message_id: 'm1' },
      { type: 'token', content: "I'll check the review queue." },
      { type: 'message_start', message_id: 'm2' },
      { type: 'token', content: '## Review Queue' },
    ])
    // The tool call still sits between the two messages.
    const at = (pred) => events.findIndex(pred)
    const toolCall = at((e) => e.type === 'tool_call')
    expect(toolCall).toBeGreaterThan(at((e) => e.message_id === 'm1'))
    expect(toolCall).toBeLessThan(at((e) => e.message_id === 'm2'))
    expect(events[events.length - 1]).toEqual({ type: 'done' })
  })

  it('yields one message_start for a one-message reply, its tokens unchanged', async () => {
    vi.stubGlobal('fetch', answerWith([RUN_STARTED, ...ANSWER, RUN_FINISHED]))
    const events = await collect(run(await loadApi()))
    expect(textEvents(events)).toEqual([
      { type: 'message_start', message_id: 'm1' },
      { type: 'token', content: 'Hello' },
    ])
  })
})

// When the agent, or the Apps proxy in front of it, answers a run with a status
// of 300 or more, the reviewer app's /api/copilotkit proxy sends one AG-UI
// RUN_ERROR frame instead (routes/chat.py _relay_error_frame). RELAY_503 holds
// its exact bytes for a 503, and reviewer_app/tests/test_agent_relay_error_text.py
// checks that the proxy sends those bytes.
const RELAY_ERROR_TEXT = 'The assistant could not be reached. See the app logs.'

// The frame the proxy sent before this change: `event: error` plus
// {status, code, detail}, with no `type`.
const OLD_RELAY_503 =
  'event: error\ndata: {"status": 503, "code": "agent_http_503", ' +
  `"detail": "${RELAY_ERROR_TEXT}"}\n\n`

const answerWithBytes = (body) =>
  vi.fn(
    async () =>
      new Response(body, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
  )

// Spy on both console channels, quietly. The library warns for each key it
// strips from a known event and logs an error when a run fails.
const spyOnConsole = () => ({
  warn: vi.spyOn(console, 'warn').mockImplementation(() => {}),
  error: vi.spyOn(console, 'error').mockImplementation(() => {}),
})

describe.each(SURFACES)('%s: the proxy relay error frame', (_name, run) => {
  it('is the RUN_ERROR the reviewer app sends, with the fixed text', () => {
    expect(RELAY_503.status).toBe(503)
    expect(RELAY_503.frame.startsWith('data: ')).toBe(true)
    expect(RELAY_503.frame.endsWith('\n\n')).toBe(true)
    expect(JSON.parse(RELAY_503.frame.slice('data: '.length))).toEqual({
      type: 'RUN_ERROR',
      message: RELAY_ERROR_TEXT,
      code: 'agent_http_503',
    })
  })

  it('yields one error with the fixed text, then done, and logs nothing', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(RELAY_503.frame))
    const events = await collect(run(await loadApi()))

    expect(events).toEqual([{ type: 'error', content: RELAY_ERROR_TEXT }, { type: 'done' }])
    expect(console_.warn).not.toHaveBeenCalled()
    expect(console_.error).not.toHaveBeenCalled()
  })

  it('showed the library error for the old frame (why the shape changed)', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(OLD_RELAY_503))
    const events = await collect(run(await loadApi()))

    // The frame has no `type`, so the library fails the run in its transport
    // check, and the bubble showed this text instead of the proxy's.
    expect(events).toEqual([
      { type: 'error', content: 'Invalid event: the frame carries no event type.' },
      { type: 'done' },
    ])
    expect(console_.error).toHaveBeenCalled()
  })

  it('loses the fixed text to a second error if any event follows (why nothing may)', async () => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithBytes(RELAY_503.frame + sse([RUN_FINISHED])))
    const events = await collect(run(await loadApi()))

    // The library rejects every event after a RUN_ERROR except a new
    // RUN_STARTED. The chat surfaces show the LAST error's text, so the
    // fixed text would be replaced by this one.
    const errors = events.filter((e) => e.type === 'error')
    expect(errors).toHaveLength(2)
    expect(errors[0].content).toBe(RELAY_ERROR_TEXT)
    expect(errors[1].content).toMatch(/already errored with 'RUN_ERROR'/)
    expect(events[events.length - 1]).toEqual({ type: 'done' })
    expect(console_.error).toHaveBeenCalled()
  })
})

// /api/copilotkit itself answers a non-2xx status (the reviewer app's own
// error, or the Databricks Apps proxy in front of it). @ag-ui/client fails the
// run with "HTTP <status>: <the whole body>", and the bubble showed that text.
// Both HttpAgents now fetch through relayFetch, which turns such an answer into
// one RUN_ERROR frame with a fixed text for the status class.

// The Apps proxy's 502 page. The head is verbatim: the first 300 characters the
// relay logged for the proxy's page in front of the agent on a preview slot
// (2026-12-10). The tail is made up, since the log keeps only 300 characters.
const APPS_502_PAGE =
  '\n<!DOCTYPE html>\n<html lang="en">\n\n<head>\n    <meta charset="UTF-8">\n' +
  '    <meta name="viewport" content="width=device-width, initial-scale=1.0">\n' +
  '    <title>Databricks App - 502 Bad Gateway</title>\n    <style>\n        body {\n' +
  '            font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto,' +
  ' sans-serif;\n        }\n    </style>\n</head>\n\n<body>\n    <h1>502 Bad Gateway</h1>\n' +
  '    <p>The app is not available right now.</p>\n</body>\n\n</html>\n'

const JSON_CT = 'application/json'
// FastAPI's error body (Starlette's JSONResponse: compact separators).
const detail = (text) => JSON.stringify({ detail: text })

// The five texts, one per status class.
const UNAVAILABLE = (n) =>
  `The chat service is unavailable right now (HTTP ${n}). Try again in a moment.`
const REFUSED = (n) =>
  `The chat service refused this request (HTTP ${n}). Reload the page and sign in again.`
const SERVER_ERROR = (n) => `The chat service hit an error (HTTP ${n}). See the app logs.`
const NOT_ACCEPTED = (n) =>
  `The chat service could not accept this request (HTTP ${n}). Reload the page and try again.`
const UNEXPECTED = (n) =>
  `The chat service gave an unexpected answer (HTTP ${n}). See the app logs.`

// [case, status, content type, body, extra headers, the text the bubble shows]
const RELAY_STATUS_CASES = [
  // The reviewer app, reachable from the stock UI.
  ['owner lookup failed', 503, JSON_CT, detail("could not check the conversation's owner"), {}, UNAVAILABLE(503)],
  ['server busy', 503, JSON_CT, detail('The server is busy; please retry in a few seconds.'), { 'Retry-After': '5' }, UNAVAILABLE(503)],
  ['agent_app_url unset', 503, JSON_CT, detail('agent_app_url not configured'), {}, UNAVAILABLE(503)],
  ['uncaught exception', 500, 'text/plain; charset=utf-8', 'Internal Server Error', {}, SERVER_ERROR(500)],
  // The reviewer app, not reachable from the stock UI.
  ['body not a run input', 400, JSON_CT, detail('expected an AG-UI run input'), {}, NOT_ACCEPTED(400)],
  ['bad threadId', 400, JSON_CT, detail('threadId must be a string of 1 to 64 characters'), {}, NOT_ACCEPTED(400)],
  ["another user's thread", 403, JSON_CT, detail('this conversation belongs to another user'), {}, REFUSED(403)],
  ['sub-path', 404, 'text/html; charset=utf-8', '<h1>404 Not Found</h1><p>The requested resource was not found.</p>', {}, NOT_ACCEPTED(404)],
  ['method not allowed', 405, JSON_CT, detail('Method Not Allowed'), {}, NOT_ACCEPTED(405)],
  // The Apps proxy.
  ['proxy 502 page', 502, 'text/html; charset=utf-8', APPS_502_PAGE, {}, UNAVAILABLE(502)],
  ['proxy 502 page, no content type', 502, '', APPS_502_PAGE, {}, UNAVAILABLE(502)],
  // Never seen from the proxy, so these bodies are guesses. Only the status counts.
  ['proxy 504', 504, 'text/html; charset=utf-8', '<html><body><h1>504 Gateway Timeout</h1></body></html>', {}, UNAVAILABLE(504)],
  ['proxy 401', 401, 'text/plain', 'Unauthorized', {}, REFUSED(401)],
  ['proxy 403', 403, 'text/html', '<html><body><h1>403 Forbidden</h1><p>You do not have access to this app.</p></body></html>', {}, REFUSED(403)],
  ['proxy 429', 429, JSON_CT, JSON.stringify({ error_code: 'REQUEST_LIMIT_EXCEEDED', message: 'Too many requests' }), {}, UNAVAILABLE(429)],
]

const enc = new TextEncoder()

// Bytes, not a string, so a case without a content type really has none.
const answerWithStatus = (status, contentType, body, extra = {}) =>
  vi.fn(
    async () =>
      new Response(enc.encode(body), {
        status,
        headers: { ...(contentType ? { 'Content-Type': contentType } : {}), ...extra },
      })
  )

const BODY_MARKS = ['detail', '<', '{', 'DOCTYPE', 'Bad Gateway']

describe.each(SURFACES)('%s: /api/copilotkit answers a non-2xx status', (_name, run) => {
  it.each(RELAY_STATUS_CASES)(
    '%s (%i): one error with the class text, never the body, and nothing logged',
    async (_case, status, contentType, body, extra, text) => {
      const console_ = spyOnConsole()
      vi.stubGlobal('fetch', answerWithStatus(status, contentType, body, extra))
      const events = await collect(run(await loadApi()))

      expect(events).toEqual([{ type: 'error', content: text }, { type: 'done' }])
      const { content } = events[0]
      expect(content).toContain(`(HTTP ${status})`)
      expect(content).not.toContain(body)
      for (const mark of BODY_MARKS) expect(content).not.toContain(mark)
      expect(console_.warn).not.toHaveBeenCalled()
      expect(console_.error).not.toHaveBeenCalled()
    }
  )
})

describe('relayStatusText', () => {
  it.each([
    [408, UNAVAILABLE(408)],
    [429, UNAVAILABLE(429)],
    [502, UNAVAILABLE(502)],
    [503, UNAVAILABLE(503)],
    [504, UNAVAILABLE(504)],
    [401, REFUSED(401)],
    [403, REFUSED(403)],
    [500, SERVER_ERROR(500)],
    [501, SERVER_ERROR(501)],
    [507, SERVER_ERROR(507)],
    [400, NOT_ACCEPTED(400)],
    [404, NOT_ACCEPTED(404)],
    [409, NOT_ACCEPTED(409)],
    [413, NOT_ACCEPTED(413)],
    [422, NOT_ACCEPTED(422)],
    // Defensive only: fetch follows redirects, so a 3xx doesn't reach it.
    [302, UNEXPECTED(302)],
    [304, UNEXPECTED(304)],
  ])('HTTP %i: %s', async (status, text) => {
    const { relayStatusText } = await loadApi()
    expect(relayStatusText(status)).toBe(text)
  })

  it('has the exact wording for the proxy 502', async () => {
    const { relayStatusText } = await loadApi()
    expect(relayStatusText(502)).toBe(
      'The chat service is unavailable right now (HTTP 502). Try again in a moment.'
    )
  })
})

describe('relayFetch', () => {
  it('returns a 204 answer as it is, from one fetch with the same arguments', async () => {
    const answer = new Response(null, {
      status: 204,
      headers: { 'Content-Type': 'text/event-stream' },
    })
    const fetch_ = vi.fn(async () => answer)
    vi.stubGlobal('fetch', fetch_)
    const { relayFetch } = await loadApi()
    const init = { method: 'POST', body: '{}' }

    expect(await relayFetch('/api/copilotkit', init)).toBe(answer)
    expect(fetch_).toHaveBeenCalledTimes(1)
    expect(fetch_).toHaveBeenCalledWith('/api/copilotkit', init)
  })

  // A 2xx body goes through relayFetch's guard (chatApi.noStatus.test.jsx),
  // so a 200 is a new Response with the same status, headers and bytes.
  it('passes a 200 on with the same status, headers and bytes, from one fetch with the same arguments', async () => {
    const bytes = sse([RUN_STARTED, ...ANSWER, RUN_FINISHED])
    const answer = new Response(bytes, {
      status: 200,
      statusText: 'OK',
      headers: { 'Content-Type': 'text/event-stream', 'X-Request-Id': 'req-1' },
    })
    const fetch_ = vi.fn(async () => answer)
    vi.stubGlobal('fetch', fetch_)
    const { relayFetch } = await loadApi()
    const init = { method: 'POST', body: '{}' }
    const response = await relayFetch('/api/copilotkit', init)

    expect(response.status).toBe(200)
    expect(response.statusText).toBe('OK')
    expect(response.headers.get('content-type')).toBe('text/event-stream')
    expect(response.headers.get('x-request-id')).toBe('req-1')
    expect(await response.text()).toBe(bytes)
    expect(fetch_).toHaveBeenCalledTimes(1)
    expect(fetch_).toHaveBeenCalledWith('/api/copilotkit', init)
  })

  it.each(RELAY_STATUS_CASES)(
    '%s (%i): a 200 event stream holding one RUN_ERROR frame {type, message, code}',
    async (_case, status, contentType, body, extra, text) => {
      vi.stubGlobal('fetch', answerWithStatus(status, contentType, body, extra))
      const { relayFetch } = await loadApi()
      const response = await relayFetch('/api/copilotkit', {})

      expect(response.status).toBe(200)
      expect(response.headers.get('content-type')).toBe('text/event-stream')
      const bytes = await response.text()
      expect(bytes.startsWith('data: ')).toBe(true)
      expect(bytes.endsWith('\n\n')).toBe(true)
      expect(bytes.split('\n\n').filter(Boolean)).toHaveLength(1)
      const frame = JSON.parse(bytes.slice('data: '.length))
      expect(Object.keys(frame).sort()).toEqual(['code', 'message', 'type'])
      expect(Object.values(frame).every((v) => typeof v === 'string')).toBe(true)
      expect(frame).toEqual({ type: 'RUN_ERROR', message: text, code: `relay_http_${status}` })
    }
  )

  it('cancels the body without reading it', async () => {
    let pulls = 0
    let cancels = 0
    // highWaterMark 0: the stream asks for nothing until someone reads.
    const body = new ReadableStream(
      {
        pull(controller) {
          pulls += 1
          controller.enqueue(enc.encode(APPS_502_PAGE))
          controller.close()
        },
        cancel() {
          cancels += 1
        },
      },
      { highWaterMark: 0 }
    )
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(body, { status: 502, headers: { 'Content-Type': 'text/html' } }))
    )
    const { relayFetch } = await loadApi()
    const response = await relayFetch('/api/copilotkit', {})
    await new Promise((resolve) => setTimeout(resolve, 0))

    expect(cancels).toBe(1)
    expect(pulls).toBe(0)
    expect(JSON.parse((await response.text()).slice('data: '.length)).code).toBe('relay_http_502')
  })

  it('gives the frame for an answer with no body, or a body that fails to cancel', async () => {
    const failingBody = new ReadableStream(
      {
        cancel() {
          throw new Error('cancel failed')
        },
      },
      { highWaterMark: 0 }
    )
    const fetch_ = vi
      .fn()
      .mockResolvedValueOnce(new Response(null, { status: 503 }))
      .mockResolvedValueOnce(new Response(failingBody, { status: 500 }))
    vi.stubGlobal('fetch', fetch_)
    const { relayFetch } = await loadApi()

    const first = await (await relayFetch('/api/copilotkit', {})).text()
    const second = await (await relayFetch('/api/copilotkit', {})).text()
    expect(JSON.parse(first.slice('data: '.length)).code).toBe('relay_http_503')
    expect(JSON.parse(second.slice('data: '.length)).code).toBe('relay_http_500')
  })

  it('rejects unchanged when fetch rejects with an abort', async () => {
    const error = new DOMException('The operation was aborted.', 'AbortError')
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw error
      })
    )
    const { relayFetch } = await loadApi()
    await expect(relayFetch('/api/copilotkit', {})).rejects.toBe(error)
  })

  // A fetch that rejects without a status is no longer passed on. The
  // browser's own text ("Failed to fetch") and the library's console.error for
  // it are covered on both surfaces in chatApi.noStatus.test.jsx.
  it('gives a 200 event stream holding one relay_unreachable frame when fetch rejects otherwise', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => {
        throw new TypeError('Failed to fetch')
      })
    )
    const { relayFetch, RELAY_UNREACHABLE_TEXT } = await loadApi()
    const response = await relayFetch('/api/copilotkit', {})

    expect(response.status).toBe(200)
    expect(response.headers.get('content-type')).toBe('text/event-stream')
    const bytes = await response.text()
    expect(bytes.split('\n\n').filter(Boolean)).toHaveLength(1)
    expect(JSON.parse(bytes.slice('data: '.length))).toEqual({
      type: 'RUN_ERROR',
      message: RELAY_UNREACHABLE_TEXT,
      code: 'relay_unreachable',
    })
  })
})

const SURFACES_WITH_A_SIGNAL = [
  ['streamChatAGUI', (api, signal) => api.streamChatAGUI('conv-1', 'hi', signal, 'auto')],
  [
    'streamReviewerAgent',
    (api, signal) => api.streamReviewerAgent('conv-1', 'hi', 'doc-1', signal, 'auto'),
  ],
]

describe.each(SURFACES_WITH_A_SIGNAL)('%s: an abort', (_name, run) => {
  it('still ends with done and no error', async () => {
    spyOnConsole()
    // Like the browser's fetch: pending until the request's signal aborts.
    const fetch_ = vi.fn(
      (_url, init) =>
        new Promise((_resolve, reject) => {
          init.signal.addEventListener('abort', () =>
            reject(new DOMException('The operation was aborted.', 'AbortError'))
          )
        })
    )
    vi.stubGlobal('fetch', fetch_)
    const controller = new AbortController()
    const events = collect(run(await loadApi(), controller.signal))
    await vi.waitFor(() => expect(fetch_).toHaveBeenCalled())
    controller.abort()

    expect(await events).toEqual([{ type: 'done' }])
  })
})

describe('a plain HttpAgent, without relayFetch (why N37 passes its own fetch)', () => {
  it.each([
    ['the proxy 502 page', 502, 'text/html; charset=utf-8', APPS_502_PAGE],
    ['the owner lookup 503', 503, JSON_CT, detail("could not check the conversation's owner")],
  ])('fails the run with %s whole in the message, and logs it', async (_case, status, contentType, body) => {
    const console_ = spyOnConsole()
    vi.stubGlobal('fetch', answerWithStatus(status, contentType, body))
    const agent = new HttpAgent({ url: '/api/copilotkit' })
    agent.threadId = 'conv-1'
    let failure = null
    await agent
      .runAgent(
        {},
        {
          onRunFailed: ({ error }) => {
            failure = error
          },
        }
      )
      .catch(() => {})

    // The adapters yielded this message, unsliced, as the bubble's text.
    expect(failure.message).toBe(`HTTP ${status}: ${body}`)
    expect(console_.error).toHaveBeenCalled()
  })
})
