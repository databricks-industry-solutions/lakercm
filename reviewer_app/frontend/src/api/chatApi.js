/**
 * AG-UI chat adapter.
 *
 * Bridges between the legacy ChatInterface's expected SSE event shape
 *   ({type: 'token'|'tool_call'|'tool_result'|'trace'|'error'|'done', ...})
 * and AG-UI's typed callback subscriber from @ag-ui/client.HttpAgent.
 *
 * The legacy ChatInterface remains the source of truth for chat UX — this
 * adapter lets us keep that UX while switching the transport to AG-UI
 * end-to-end (no custom Python event format, no CopilotKit Python runtime
 * with its broken LangGraphAGUIAgent wrapper).
 *
 * Conversation CRUD endpoints are reviewer-app backed and unchanged from
 * the legacy chat — we re-export the same axios wrappers so callers don't
 * need to know which transport is live.
 */

import axios from 'axios'
import { HttpAgent } from '@ag-ui/client'

// The bubble's text when /api/copilotkit itself answers a non-2xx status: fixed
// by status class, with only the number shown. The body (the reviewer
// app's {"detail": ...}, the Databricks Apps proxy's HTML error page) is never
// shown. "The chat service" names the hop that failed: the reviewer app or the
// proxy in front of it. The relay's own texts for a failed agent say "The
// assistant ...".
export const relayStatusText = (status) => {
  if (status === 401 || status === 403) {
    return `The chat service refused this request (HTTP ${status}). Reload the page and sign in again.`
  }
  if ([408, 429, 502, 503, 504].includes(status)) {
    return `The chat service is unavailable right now (HTTP ${status}). Try again in a moment.`
  }
  if (status >= 500) return `The chat service hit an error (HTTP ${status}). See the app logs.`
  if (status >= 400) {
    return `The chat service could not accept this request (HTTP ${status}). Reload the page and try again.`
  }
  return `The chat service gave an unexpected answer (HTTP ${status}). See the app logs.`
}

// The bubble's texts when the browser gets no status from /api/copilotkit, or
// loses the answer before the run ends. Fixed, like relayStatusText: the
// browser's own wording ("Failed to fetch", "network error", "terminated") is
// never shown. "The chat service" is the same hop: the reviewer app or the
// proxy in front of it.
export const RELAY_UNREACHABLE_TEXT =
  'The chat service could not be reached. Check your connection, or reload the page and sign in again.'
export const RELAY_STREAM_CUT_TEXT =
  'The connection to the chat service dropped before the answer finished. Try again in a moment.'
export const RELAY_STREAM_ENDED_TEXT =
  'The chat service ended the answer before it finished. Try again, or see the app logs.'

const runErrorFrame = (message, code) =>
  `data: ${JSON.stringify({ type: 'RUN_ERROR', message, code })}\n\n`

const eventStream = (body) =>
  new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } })

// A stop on our side (/chat switching conversation, the pane unmounting) is not
// a failure: it stays an AbortError, which @ag-ui/client keeps silent.
const isAbort = (error, init) => init?.signal?.aborted === true || error?.name === 'AbortError'

// @ag-ui/client's own cap on an unfinished event (transform/sse.ts).
const MAX_HELD = 10 * 1024 * 1024
// The one content type @ag-ui/client doesn't read as SSE.
const AGUI_PROTO = 'application/vnd.ag-ui.event+proto'

// An SSE event's type, read the way @ag-ui/client reads it (its data: lines,
// joined). undefined: no data line, so nothing is dispatched; null: data that
// isn't an event, which the library fails the run on.
const sseEventType = (text) => {
  const data = text
    .split('\n')
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).replace(/^ /, ''))
  if (!data.length) return undefined
  try {
    const event = JSON.parse(data.join('\n'))
    return typeof event?.type === 'string' ? event.type : null
  } catch {
    return null
  }
}

// A 2xx body, passed on one complete SSE event at a time (the library acts on
// nothing before an event's blank line, so holding the rest delays nothing).
// If the read fails, or the body ends, before the run's RUN_FINISHED or
// RUN_ERROR went through, the unfinished bytes are dropped and one RUN_ERROR
// with a fixed text ends the stream. Once the run has ended, nothing is added.
const guardRunStream = (body, init) => {
  const reader = body.getReader()
  const decoder = new TextDecoder()
  const encoder = new TextEncoder()
  let held = ''
  let ended = false
  let passthrough = false

  // True when something was enqueued.
  const pass = (controller, events) => {
    let out = ''
    for (const text of events) {
      out += `${text}\n\n`
      const type = sseEventType(text)
      if (type === 'RUN_STARTED') ended = false
      else if (type === 'RUN_FINISHED' || type === 'RUN_ERROR') ended = true
    }
    if (out) controller.enqueue(encoder.encode(out))
    return out !== ''
  }
  const endWith = (controller, message, code) => {
    if (!ended) controller.enqueue(encoder.encode(runErrorFrame(message, code)))
    controller.close()
  }

  return new ReadableStream({
    // Reads until it can enqueue, close or error: a pull that does none of
    // them is never called again, and the reply would hang (a chunk can hold
    // part of one event only).
    async pull(controller) {
      for (;;) {
        let chunk
        try {
          chunk = await reader.read()
        } catch (error) {
          if (passthrough || isAbort(error, init)) controller.error(error)
          else endWith(controller, RELAY_STREAM_CUT_TEXT, 'relay_stream_cut')
          return
        }
        if (passthrough) {
          if (chunk.done) controller.close()
          else controller.enqueue(chunk.value)
          return
        }
        if (chunk.done) {
          held += decoder.decode()
          // The library still dispatches a last event that lacks its blank
          // line; one cut off mid-event is dropped.
          if (sseEventType(held)) pass(controller, [held])
          endWith(controller, RELAY_STREAM_ENDED_TEXT, 'relay_stream_ended')
          return
        }
        held += decoder.decode(chunk.value, { stream: true })
        const events = held.split(/\n\n/)
        held = events.pop()
        const sent = pass(controller, events)
        if (held.length > MAX_HELD) {
          // Past the library's cap: handed over as it is, and the library
          // fails the run on it as before.
          passthrough = true
          controller.enqueue(encoder.encode(held))
          held = ''
          return
        }
        if (sent) return
      }
    },
    cancel(reason) {
      return reader.cancel(reason).catch(() => {})
    },
  })
}

// The fetch both HttpAgents use. @ag-ui/client 1.0.4 fails a run on a non-2xx
// answer with "HTTP <status>: <the whole body>" as the error's message
// (run/http-request.ts), which the bubble showed. Instead, such an answer
// becomes the one-event stream the relay itself sends for an agent error (a
// RUN_ERROR with a fixed message): the library takes its RUN_ERROR path,
// the bubble shows the fixed text, and nothing is logged. The body is
// cancelled unread. The code is relay_http_<status> (the relay's own is
// agent_http_<status>). A fetch that rejects without a status (the network,
// a sign-in redirect the browser blocks) becomes the same kind of stream,
// relay_unreachable; an abort rejects unchanged. A 2xx answer's body is
// guarded (guardRunStream): relay_stream_cut, relay_stream_ended.
export const relayFetch = async (url, init) => {
  let response
  try {
    response = await fetch(url, init)
  } catch (error) {
    if (isAbort(error, init)) throw error
    return eventStream(runErrorFrame(RELAY_UNREACHABLE_TEXT, 'relay_unreachable'))
  }
  if (response.ok) {
    if (!response.body || response.headers.get('content-type') === AGUI_PROTO) return response
    return new Response(guardRunStream(response.body, init), {
      status: response.status,
      statusText: response.statusText,
      headers: response.headers,
    })
  }
  response.body?.cancel().catch(() => {})
  const frame = {
    type: 'RUN_ERROR',
    message: relayStatusText(response.status),
    code: `relay_http_${response.status}`,
  }
  return new Response(`data: ${JSON.stringify(frame)}\n\n`, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  })
}

// One HttpAgent per page session is plenty — it owns an AbortController
// for the in-flight run and serves as our connection to /api/copilotkit.
// Constructed lazily so SSR / static analysis don't trip on `crypto`.
let _agent = null

function getAgent() {
  if (_agent) return _agent
  _agent = new HttpAgent({ url: '/api/copilotkit', fetch: relayFetch })
  return _agent
}

const api = axios.create({
  baseURL: '/api',
  headers: { 'Content-Type': 'application/json' },
  withCredentials: true,
})

// -- Conversation CRUD (re-exported from /api, unchanged) -------------------

export async function getConversations() {
  const { data } = await api.get('/conversations')
  return data
}

export async function getConversation(conversationId) {
  const { data } = await api.get(`/conversations/${conversationId}`)
  return data
}

export async function deleteConversation(conversationId) {
  const { data } = await api.delete(`/conversations/${conversationId}`)
  return data
}

// -- Feedback (unchanged — still goes through reviewer_app proxy to
//    agent_app's /feedback, which writes an MLflow Assessment.)
export async function postFeedback(traceId, value, rationale) {
  const { data } = await api.post('/chat/feedback', {
    trace_id: traceId,
    value,
    rationale,
    name: 'user_satisfaction',
  })
  return data
}

// -- Streaming chat ---------------------------------------------------------

// The post_model_hook custom events, as ag_ui_langgraph wraps them:
//
//   { type: 'RAW', event: { event: 'on_custom_event', name: '<name>', data: {...} } }
//
// The outer key is `event`, NOT `rawEvent` — the same trap documented on the
// reviewer proxy's _looks_like_trace_marker, which an earlier draft got wrong.
//
// Read over RAW first. ag_ui_langgraph 0.0.35 builds STATE_SNAPSHOT from the
// graph's output-schema keys, which include last_trace_id and summary (a library
// probe shows both arrive; the deployed app isn't checked). The state
// subscribers below read only last_trace_id from it, as a fallback, and nothing
// renders the rest. An older note here said the snapshot is filtered down to
// {messages, tools}; it isn't for the agent's state schema.
const customEventData = (event, name) => {
  const raw = event?.event
  if (!raw || raw.event !== 'on_custom_event' || raw.name !== name) return null
  return raw.data && typeof raw.data === 'object' ? raw.data : null
}

// Whether the agent is saving conversations durably. The reviewer app adds this
// AG-UI CUSTOM event to every chat stream it proxies, once, right after
// RUN_STARTED (not before it: @ag-ui/client rejects a run whose first event is
// anything else):
//
//   { type: 'CUSTOM', name: 'conversation_durability',
//     value: { state: 'durable'|'ephemeral'|'unknown', reason: <code>|null } }
//
// Only state and reason are passed on, exactly as received (undefined when
// absent): deciding what a value means, malformed ones included, is the notice
// store's job (conversationDurabilityStore.js), and coercing here would hide a
// malformed value from it. An older reviewer app sends no such event, so
// nothing is yielded.
const CONVERSATION_DURABILITY_EVENT = 'conversation_durability'

const durabilityEvent = (event) => {
  if (event?.name !== CONVERSATION_DURABILITY_EVENT) return null
  const value = event.value
  return { type: 'durability', state: value?.state, reason: value?.reason }
}

/**
 * Stream a chat turn over AG-UI, yielding legacy-shape events the existing
 * ChatInterface consumes verbatim.
 *
 * Events yielded:
 *   { type: 'message_start', message_id }   a model message opens (one per model call)
 *   { type: 'token', content }
 *   { type: 'tool_call', tool, input, status: 'running', run_id }
 *   { type: 'tool_args', tool, input, run_id }   the call's arguments, still running
 *   { type: 'tool_result', tool, output_preview, status: 'completed', run_id }
 *   { type: 'trace', trace_id }
 *   { type: 'routing', tier, source }
 *   { type: 'durability', state, reason }   from the CUSTOM event above
 *   { type: 'error', content }
 *   { type: 'done' }
 *
 * The backend's PostgresSaver checkpointer (or in-memory fallback) is
 * threadId-scoped, so we send only the new user message — history is
 * reconstructed server-side from the checkpoint.
 *
 * onActivity (optional) is called once per AG-UI event as it arrives, before
 * the callbacks below choose what to yield: TOOL_CALL_ARGS, STEP_*,
 * TEXT_MESSAGE_END and most STATE_* yield nothing, and the caller's idle limit
 * must still count them. It is called with no arguments.
 */
export async function* streamChatAGUI(conversationId, message, signal, agentTier, onActivity) {
  const agent = getAgent()

  // Per-call queue + signaling — converts AG-UI's callback-based subscriber
  // into an async iterator the consumer can `for await` over.
  const queue = []
  let resolveNext = null
  let done = false
  let runError = null

  const push = (evt) => {
    queue.push(evt)
    if (resolveNext) {
      const r = resolveNext
      resolveNext = null
      r()
    }
  }

  const finish = (err) => {
    if (done) return
    done = true
    if (err) runError = err
    if (resolveNext) {
      const r = resolveNext
      resolveNext = null
      r()
    }
  }

  // Track {toolCallId → name} so tool_result events (which only carry id)
  // can be matched back to the tool_call we emitted earlier.
  const toolNameById = new Map()
  // Track which trace_id we've already emitted to avoid duplicate 'trace'
  // events when state updates several times in one turn.
  let emittedTraceId = ''

  const subscriber = {
    // Every event, before the typed callbacks (see onActivity above). Returns
    // nothing, so the library applies the event as before.
    onEvent: () => {
      onActivity?.()
    },
    // A turn with a tool call has two model messages ("I'll check the review
    // queue." then "## Review Queue ..."), each its own START/END pair. The
    // consumer shows the turn as one bubble, so it needs the boundary to start
    // a new paragraph; without it the two ran together as "queue.## Review".
    onTextMessageStartEvent: ({ event }) => {
      push({ type: 'message_start', message_id: event.messageId ?? event.message_id })
    },
    onTextMessageContentEvent: ({ event }) => {
      // AG-UI naming uses snake_case in some events and camelCase in others
      // depending on the encoder; defend against both.
      const delta = event.delta ?? event.content ?? ''
      if (delta) push({ type: 'token', content: delta })
    },
    onToolCallStartEvent: ({ event }) => {
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const toolCallName = event.toolCallName ?? event.tool_call_name ?? 'tool'
      if (toolCallId) toolNameById.set(toolCallId, toolCallName)
      push({
        type: 'tool_call',
        tool: toolCallName,
        input: {},
        status: 'running',
        run_id: toolCallId,
      })
    },
    onToolCallEndEvent: ({ event, toolCallName, toolCallArgs }) => {
      // The call's arguments are complete; the tool hasn't run yet. This used
      // to send a tool_result carrying the arguments as its output, so every
      // card read "completed" while its tool was still running.
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const name = toolCallName ?? toolNameById.get(toolCallId) ?? 'tool'
      push({ type: 'tool_args', tool: name, input: toolCallArgs ?? {}, run_id: toolCallId })
    },
    onToolCallResultEvent: ({ event }) => {
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const name = toolNameById.get(toolCallId) ?? 'tool'
      const out = event.content ?? event.result ?? ''
      const preview = typeof out === 'string' ? out.slice(0, 500) : JSON.stringify(out).slice(0, 500)
      push({
        type: 'tool_result',
        tool: name,
        output_preview: preview,
        status: 'completed',
        run_id: toolCallId,
      })
    },
    // Which tier ACTUALLY served this turn. Needed because a high-risk cue
    // outranks an explicit tier selection, so the selector has to be able to say
    // it was overridden rather than show a choice that did not take effect.
    onRawEvent: ({ event }) => {
      const trace = customEventData(event, 'trace_marker')
      if (trace?.trace_id && trace.trace_id !== emittedTraceId) {
        emittedTraceId = trace.trace_id
        push({ type: 'trace', trace_id: trace.trace_id })
      }
      const routing = customEventData(event, 'routing_marker')
      if (routing?.tier) {
        push({ type: 'routing', tier: routing.tier, source: routing.source || '' })
      }
    },
    onStateSnapshotEvent: ({ state }) => {
      const tid = state?.last_trace_id
      if (tid && tid !== emittedTraceId) {
        emittedTraceId = tid
        push({ type: 'trace', trace_id: tid })
      }
    },
    onStateDeltaEvent: ({ state }) => {
      const tid = state?.last_trace_id
      if (tid && tid !== emittedTraceId) {
        emittedTraceId = tid
        push({ type: 'trace', trace_id: tid })
      }
    },
    onCustomEvent: ({ event }) => {
      const durability = durabilityEvent(event)
      if (durability) push(durability)
    },
    onRunErrorEvent: ({ event }) => {
      push({
        type: 'error',
        content: event.message || event.error || 'The assistant failed to respond.',
      })
    },
    onRunFinalized: () => finish(),
    onRunFailed: ({ error }) => finish(error),
  }

  // Set the conversation context. The agent's checkpointer keys off threadId,
  // so history reconstruction happens server-side; we only send the new turn.
  agent.threadId = conversationId
  agent.messages = [
    {
      id: typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID()
        : `u_${Date.now()}`,
      role: 'user',
      content: message,
    },
  ]
  agent.state = {}

  // Abort plumbing: tie the caller's signal to the agent's abort.
  if (signal) {
    if (signal.aborted) {
      yield { type: 'done' }
      return
    }
    signal.addEventListener(
      'abort',
      () => {
        try { agent.abortRun() } catch { /* ignore */ }
        finish()
      },
      { once: true },
    )
  }

  // Kick the run. Don't await — we want to consume events as they stream in.
  // forwardedProps, not an instance assignment — AbstractAgent builds the request
  // body in prepareRunAgentInput() from the CALL parameters, so an assignment on
  // the agent is silently dropped. Same trap documented on the reviewer stream.
  const forwardedProps =
    agentTier && agentTier !== 'auto' ? { agent_tier: agentTier } : {}
  agent.runAgent({ forwardedProps }, subscriber).catch((err) => finish(err))

  while (!done || queue.length) {
    if (signal?.aborted) {
      try { agent.abortRun() } catch { /* ignore */ }
      break
    }
    if (queue.length) {
      yield queue.shift()
      continue
    }
    if (done) break
    // Park until the next event arrives or the run finishes.
    await new Promise((r) => {
      resolveNext = r
    })
  }

  if (runError) {
    yield {
      type: 'error',
      content: runError.message || String(runError).slice(0, 200),
    }
  }
  yield { type: 'done' }
}

// A dedicated HttpAgent for the in-document reviewer assistant, kept separate
// from the general-chat singleton so document scoping (forwardedProps) can't
// leak between the two surfaces.
let _reviewerAgent = null

function getReviewerAgent() {
  if (_reviewerAgent) return _reviewerAgent
  _reviewerAgent = new HttpAgent({ url: '/api/copilotkit', fetch: relayFetch })
  return _reviewerAgent
}

/**
 * Stream a turn for the in-document reviewer assistant.
 *
 * Same transport as streamChatAGUI, plus two things the pane needs:
 *  1. `documentId` is sent in AG-UI forwardedProps.document_id so the agent's
 *     reviewer-action tools scope to the open document (the reviewer-app proxy
 *     preserves it and the agent parks it in a contextvar).
 *  2. Staged UI actions ride back on the tool RESULT as a compact
 *     `_frontend_action` object (see agent_app/agent/tools.py). We parse the
 *     FULL tool-result content (not the truncated preview) and surface it as a
 *     `{ type: 'frontend_action', action }` event the pane renders as a card.
 *
 * Yields the same events as streamChatAGUI (durability included), plus:
 *   { type: 'frontend_action', action: { type, ... } }
 * onActivity (optional): as on streamChatAGUI, once per AG-UI event.
 */
export async function* streamReviewerAgent(
  conversationId,
  message,
  documentId,
  signal,
  agentTier,
  onActivity
) {
  const agent = getReviewerAgent()

  const queue = []
  let resolveNext = null
  let done = false
  let runError = null

  const push = (evt) => {
    queue.push(evt)
    if (resolveNext) {
      const r = resolveNext
      resolveNext = null
      r()
    }
  }
  const finish = (err) => {
    if (done) return
    done = true
    if (err) runError = err
    if (resolveNext) {
      const r = resolveNext
      resolveNext = null
      r()
    }
  }

  const toolNameById = new Map()
  let emittedTraceId = ''

  // Parse a tool result's full content for a staged _frontend_action and, if
  // present, emit it. Defensive: tolerate non-JSON / plain-string results.
  const maybeEmitAction = (raw) => {
    if (typeof raw !== 'string' || raw.indexOf('_frontend_action') === -1) return
    try {
      const parsed = JSON.parse(raw)
      const action = parsed && parsed._frontend_action
      if (action && typeof action === 'object' && action.type) {
        push({ type: 'frontend_action', action })
      }
    } catch {
      /* not JSON — nothing to stage */
    }
  }

  const subscriber = {
    // Every event, before the typed callbacks (see streamChatAGUI).
    onEvent: () => {
      onActivity?.()
    },
    // The message boundary, for the paragraph break (see streamChatAGUI).
    onTextMessageStartEvent: ({ event }) => {
      push({ type: 'message_start', message_id: event.messageId ?? event.message_id })
    },
    onTextMessageContentEvent: ({ event }) => {
      const delta = event.delta ?? event.content ?? ''
      if (delta) push({ type: 'token', content: delta })
    },
    onToolCallStartEvent: ({ event }) => {
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const toolCallName = event.toolCallName ?? event.tool_call_name ?? 'tool'
      if (toolCallId) toolNameById.set(toolCallId, toolCallName)
      push({
        type: 'tool_call',
        tool: toolCallName,
        input: {},
        status: 'running',
        run_id: toolCallId,
      })
    },
    onToolCallEndEvent: ({ event, toolCallName, toolCallArgs }) => {
      // Arguments only; the result completes the card (see streamChatAGUI).
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const name = toolCallName ?? toolNameById.get(toolCallId) ?? 'tool'
      push({ type: 'tool_args', tool: name, input: toolCallArgs ?? {}, run_id: toolCallId })
    },
    onToolCallResultEvent: ({ event }) => {
      const toolCallId = event.toolCallId ?? event.tool_call_id
      const name = toolNameById.get(toolCallId) ?? 'tool'
      const out = event.content ?? event.result ?? ''
      const rawStr = typeof out === 'string' ? out : JSON.stringify(out)
      // Stage any UI action BEFORE truncating for the display preview.
      maybeEmitAction(rawStr)
      push({
        type: 'tool_result',
        tool: name,
        output_preview: rawStr.slice(0, 500),
        status: 'completed',
        run_id: toolCallId,
      })
    },
    // Which tier ACTUALLY served this turn. Needed because a high-risk cue
    // outranks an explicit tier selection, so the selector has to be able to say
    // it was overridden rather than show a choice that did not take effect.
    onRawEvent: ({ event }) => {
      const trace = customEventData(event, 'trace_marker')
      if (trace?.trace_id && trace.trace_id !== emittedTraceId) {
        emittedTraceId = trace.trace_id
        push({ type: 'trace', trace_id: trace.trace_id })
      }
      const routing = customEventData(event, 'routing_marker')
      if (routing?.tier) {
        push({ type: 'routing', tier: routing.tier, source: routing.source || '' })
      }
    },
    onStateSnapshotEvent: ({ state }) => {
      const tid = state?.last_trace_id
      if (tid && tid !== emittedTraceId) {
        emittedTraceId = tid
        push({ type: 'trace', trace_id: tid })
      }
    },
    onStateDeltaEvent: ({ state }) => {
      const tid = state?.last_trace_id
      if (tid && tid !== emittedTraceId) {
        emittedTraceId = tid
        push({ type: 'trace', trace_id: tid })
      }
    },
    onCustomEvent: ({ event }) => {
      const durability = durabilityEvent(event)
      if (durability) push(durability)
    },
    onRunErrorEvent: ({ event }) => {
      push({
        type: 'error',
        content: event.message || event.error || 'The assistant failed to respond.',
      })
    },
    onRunFinalized: () => finish(),
    onRunFailed: ({ error }) => finish(error),
  }

  agent.threadId = conversationId
  agent.messages = [
    {
      id:
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `u_${Date.now()}`,
      role: 'user',
      content: message,
    },
  ]
  agent.state = {}
  // Document scoping for the agent's reviewer-action tools. This MUST be passed
  // to runAgent() below, not assigned to the agent: AbstractAgent builds the
  // request body in prepareRunAgentInput(), which takes `forwardedProps` (and
  // tools/context) from the CALL parameters and only `state`/`messages` from the
  // instance — so an assignment here is silently dropped and the agent receives
  // `forwardedProps: {}`. That is what left get_active_review_context with no
  // open document, disabling every reviewer-action tool in the pane.
  // agent_tier rides the same channel as document_id, for the same reason: it is
  // the part of the AG-UI body a client controls end to end. 'auto' is omitted so
  // the agent sees no request at all and behaves exactly as it did before there
  // was a selector.
  const forwardedProps = {
    ...(documentId ? { document_id: documentId } : {}),
    ...(agentTier && agentTier !== 'auto' ? { agent_tier: agentTier } : {}),
  }

  if (signal) {
    if (signal.aborted) {
      yield { type: 'done' }
      return
    }
    signal.addEventListener(
      'abort',
      () => {
        try { agent.abortRun() } catch { /* ignore */ }
        finish()
      },
      { once: true },
    )
  }

  agent.runAgent({ forwardedProps }, subscriber).catch((err) => finish(err))

  while (!done || queue.length) {
    if (signal?.aborted) {
      try { agent.abortRun() } catch { /* ignore */ }
      break
    }
    if (queue.length) {
      yield queue.shift()
      continue
    }
    if (done) break
    await new Promise((r) => {
      resolveNext = r
    })
  }

  if (runError) {
    yield {
      type: 'error',
      content: runError.message || String(runError).slice(0, 200),
    }
  }
  yield { type: 'done' }
}
