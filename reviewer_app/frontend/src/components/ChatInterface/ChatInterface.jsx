import { useState, useRef, useEffect, useCallback, useMemo } from 'react'
import MessageBubble, {
  ChatErrorLiveRegion,
  chatErrorAnnouncement,
  focusAfterTurn,
  hasPartialAnswer,
  retryButtonOf,
  withChatError,
} from '../MessageBubble/MessageBubble'
import SuggestedPrompts from '../SuggestedPrompts/SuggestedPrompts'
import MicButton from '../MicButton/MicButton'
import { useLiveTranscription } from '../../hooks/useLiveTranscription'
// Transport is AG-UI end-to-end: the adapter yields a uniform event shape
// (`token`/`tool_call`/`tool_result`/`trace`/`error`/`done`) over AG-UI.
// `getConversation` history is served by reviewer_app from Lakebase.
import { streamChatAGUI as streamChat, getConversation } from '../../api/chatApi'
import AgentTierSelector, {
  readStoredTier,
  storeTier,
  tierToWire,
} from '../AgentTierSelector/AgentTierSelector'
import ConversationDurabilityNotice from '../ConversationDurabilityNotice/ConversationDurabilityNotice'
import { reportConversationDurability } from '../ConversationDurabilityNotice/conversationDurabilityStore'
import './ChatInterface.css'

// A turn that sends nothing for this long is stopped. Longer than the
// relay's own limit on a silent agent (reviewer_app/config.py
// agent_stream_read_timeout_s, 210 s by default), so the relay reports a
// silent agent first. Reset on every AG-UI event, including the ones the
// adapter yields nothing for: a long turn that keeps sending is never cut.
// CHAT_EXCEPTION_TEXT: something on this page threw mid-turn (a network
// failure is a coded RUN_ERROR and never lands there). The
// in-document pane (ReviewerAssistantPane.jsx) has the same limit and texts;
// chatTimeout.test.jsx pins both, so keep them equal.
const CHAT_IDLE_MS = 240_000
const CHAT_TIMEOUT_TEXT =
  'The chat service sent nothing for 4 minutes, so the answer was stopped. Try again, or see the app logs.'
const CHAT_EXCEPTION_TEXT =
  'This page hit an error, so the answer was stopped. Try again, or reload the page.'

let _counter = 0
const nextId = () => `msg_${++_counter}_${Date.now()}`

function ChatInterface({ conversationId, currentUser, onStreamingChange }) {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [streamingId, setStreamingId] = useState(null)
  // Tracks the GET /conversations/{id} round-trip so we don't flash
  // SuggestedPrompts ("What can I help you with?") for ~200ms when
  // switching to an existing conversation that's about to render messages.
  const [loadingHistory, setLoadingHistory] = useState(false)
  // The live region's text: set when a turn's error arrives, cleared when the
  // next turn starts, so the same error is read again on a later turn.
  const [errorAnnouncement, setErrorAnnouncement] = useState('')
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)
  // The turn in flight: its bubble and how it ended, read when it ends (see
  // the effect after handleRetry).
  const turnFocusRef = useRef(null)
  const rootRef = useRef(null)
  const abortRef = useRef(null)

  // -- Live speech-to-text: the mic dictates into this same composer --
  const {
    isRecording,
    start: startMic,
    stop: stopMic,
    committedPhrases,
    interimText,
    error: micError,
    supported: micSupported,
  } = useLiveTranscription()
  const preMicTextRef = useRef('')
  const micUnavailable = currentUser?.transcription_available === false

  // Reasoning tier. Shared component and shared localStorage key with the
  // in-document pane, so a reviewer's choice follows them between the two
  // surfaces instead of being a per-screen setting they have to discover twice.
  const [tier, setTier] = useState(readStoredTier)
  const [effectiveRouting, setEffectiveRouting] = useState(null)
  const handleTierChange = (next) => {
    setTier(next)
    storeTier(next)
    setEffectiveRouting(null)
  }

  // While recording, the textarea shows a derived value (pre-mic text +
  // committed phrases + live interim). Memoized to blunt re-render thrash from
  // the ~2s interim setState.
  const micValue = useMemo(
    () =>
      [preMicTextRef.current, committedPhrases.join(' '), interimText]
        .filter(Boolean)
        .join(' '),
    [committedPhrases, interimText],
  )

  // Keep the composer scrolled to the newest transcribed text while recording.
  useEffect(() => {
    if (isRecording && inputRef.current) {
      inputRef.current.scrollTop = inputRef.current.scrollHeight
    }
  }, [micValue, isRecording])

  const handleMicToggle = async () => {
    if (isRecording) {
      const finalText = await stopMic()
      const merged = [preMicTextRef.current, finalText].filter(Boolean).join(' ')
      setInput(merged)
      inputRef.current?.focus()
    } else {
      preMicTextRef.current = input
      startMic()
    }
  }

  const scrollToBottom = useCallback(() => {
    const container = messagesEndRef.current?.closest('.chat-interface__messages')
    if (container) {
      container.scrollTo({ top: container.scrollHeight, behavior: 'smooth' })
    }
  }, [])

  // Track total content length across all messages so auto-scroll fires
  // as text streams in, not just when a new message is appended.
  const totalContentLength = messages.reduce(
    (acc, m) => acc + (m.content?.length || 0),
    0,
  )

  useEffect(() => {
    const timer = setTimeout(scrollToBottom, 80)
    return () => clearTimeout(timer)
  }, [messages.length, totalContentLength, scrollToBottom])

  // Reset state and load history when conversation changes
  useEffect(() => {
    abortRef.current?.abort()
    abortRef.current = null
    turnFocusRef.current = null
    setIsLoading(false)
    setStreamingId(null)
    setInput('')
    setErrorAnnouncement('')

    const loadHistory = async () => {
      if (!conversationId) {
        setMessages([])
        return
      }
      setLoadingHistory(true)
      try {
        const conv = await getConversation(conversationId)
        if (conv?.messages?.length) {
          setMessages(
            conv.messages.map((m, i) => ({
              id: `hist_${i}_${Date.now()}`,
              role: m.role,
              content: m.content,
              trace_id: m.trace_id || null,
              feedback: typeof m.feedback === 'boolean' ? m.feedback : null,
              tool_calls: m.tool_calls
                ? typeof m.tool_calls === 'string'
                  ? JSON.parse(m.tool_calls)
                  : m.tool_calls
                : [],
            }))
          )
        } else {
          setMessages([])
        }
      } catch {
        setMessages([])
      } finally {
        setLoadingHistory(false)
      }
      inputRef.current?.focus()
    }

    loadHistory()
  }, [conversationId])

  const handleSend = async (text) => {
    if (isRecording) return // block send while dictating (B.5)
    const messageText = text || input.trim()
    if (!messageText || isLoading) return

    const userId = nextId()
    const agentId = nextId()
    const userMsg = { id: userId, role: 'user', content: messageText }
    const agentMsg = { id: agentId, role: 'assistant', content: '', tool_calls: [] }

    // Stash the prompt text on the user message so a "Try again" button can
    // re-send it if the agent errors.
    userMsg.text = messageText

    setMessages((prev) => [...prev, userMsg, agentMsg])
    setInput('')
    setIsLoading(true)
    setStreamingId(agentId)
    turnFocusRef.current = { id: agentId, errored: false }
    setErrorAnnouncement('')
    onStreamingChange?.(conversationId)

    const controller = new AbortController()
    abortRef.current = controller

    const updateAgent = (updater) => {
      setMessages((prev) => prev.map((m) => (m.id === agentId ? updater(m) : m)))
    }

    let fullContent = ''
    const toolCalls = []
    // Whether the turn ended on an error: a call still in flight then shows
    // Stopped rather than done.
    let errored = false
    const endTool = (t) =>
      t.status === 'running' ? { ...t, status: errored ? 'stopped' : 'completed' } : t
    // The limit's own flag: its abort is told apart from a conversation change.
    // Abort first, then mark, once the stream loop has stopped. armIdle
    // is also the stream's activity callback, so every AG-UI event resets the
    // limit; once the turn is over, a late event can't start it again.
    let timedOut = false
    let turnOver = false
    let idleTimer
    const armIdle = () => {
      if (turnOver) return
      clearTimeout(idleTimer)
      idleTimer = setTimeout(() => {
        timedOut = true
        controller.abort()
      }, CHAT_IDLE_MS)
    }
    const markStopped = (text) => {
      errored = true
      setErrorAnnouncement(chatErrorAnnouncement(text, hasPartialAnswer(fullContent, toolCalls)))
      updateAgent((m) => withChatError({ ...m, tool_calls: toolCalls.map(endTool) }, text, messageText))
    }
    try {
      armIdle()
      await (async () => {
        setEffectiveRouting(null)
        for await (const event of streamChat(
          conversationId,
          messageText,
          controller.signal,
          tierToWire(tier),
          armIdle
        )) {
          if (controller.signal.aborted) break
          armIdle()

          if (event.type === 'message_start') {
            // The turn's next model message (text, a tool call, more text). The
            // turn is one bubble, so start a new paragraph instead of running
            // on. The break shows with the next token; history keeps one row
            // per message.
            if (fullContent && !fullContent.endsWith('\n')) fullContent += '\n\n'
          } else if (event.type === 'token') {
            fullContent += event.content
            updateAgent((m) => ({ ...m, content: fullContent }))
          } else if (event.type === 'tool_call') {
            toolCalls.push({
              ...event,
              status: event.status || 'running',
              // Local startedAt feeds the live ticker until the server-
              // measured duration_ms arrives in tool_result.
              startedAt: Date.now(),
            })
            updateAgent((m) => ({ ...m, tool_calls: [...toolCalls] }))
          } else if (event.type === 'tool_args') {
            // The call's arguments, for the card's Input. It is still running.
            const idx = toolCalls.findIndex((t) => t.run_id === event.run_id)
            if (idx !== -1) {
              toolCalls[idx] = { ...toolCalls[idx], input: event.input }
              updateAgent((m) => ({ ...m, tool_calls: [...toolCalls] }))
            }
          } else if (event.type === 'tool_result') {
            // Match on run_id (unique per tool invocation) so two calls of
            // the same tool in one turn don't race. Fall back to (tool,
            // running) for older agent builds without run_id.
            let idx = -1
            if (event.run_id) {
              idx = toolCalls.findIndex((t) => t.run_id === event.run_id)
            }
            if (idx === -1) {
              idx = toolCalls.findIndex(
                (t) => t.tool === event.tool && t.status === 'running'
              )
            }
            if (idx !== -1) {
              toolCalls[idx] = {
                ...toolCalls[idx],
                status: 'completed',
                output_preview: event.output_preview || null,
                // Prefer server-measured duration; fall back to SSE-arrival
                // diff for backward compat.
                duration_ms:
                  typeof event.duration_ms === 'number'
                    ? event.duration_ms
                    : Date.now() - toolCalls[idx].startedAt,
              }
            }
            updateAgent((m) => ({ ...m, tool_calls: [...toolCalls] }))
          } else if (event.type === 'trace') {
            updateAgent((m) => ({
              ...m,
              trace_id: event.trace_id,
              workspace_host: event.workspace_host || m.workspace_host || null,
              experiment_id: event.experiment_id || m.experiment_id || null,
            }))
          } else if (event.type === 'routing') {
            // Which tier actually ran. Only consequential when it differs from
            // the selection: a high-risk cue escalates regardless of the choice.
            setEffectiveRouting({ tier: event.tier, source: event.source })
          } else if (event.type === 'durability') {
            // Whether conversations are being saved; drives the notice above.
            reportConversationDurability(event)
          } else if (event.type === 'error') {
            // Text or tool cards already shown stay, marked incomplete, with
            // the error under them; an empty bubble shows the error.
            const text = event.content || 'Sorry, something went wrong. Try again.'
            errored = true
            setErrorAnnouncement(
              chatErrorAnnouncement(text, hasPartialAnswer(fullContent, toolCalls))
            )
            updateAgent((m) => withChatError(m, text, messageText))
          } else if (event.type === 'done') {
            // A call whose result never arrived must not spin after the turn.
            if (toolCalls.some((t) => t.status === 'running')) {
              toolCalls.forEach((t, i) => {
                toolCalls[i] = endTool(t)
              })
              updateAgent((m) => ({ ...m, tool_calls: [...toolCalls] }))
            }
            break
          }
        }
      })()

      // Stopped by the limit: the loop has ended, so nothing lands after this.
      if (timedOut) {
        markStopped(CHAT_TIMEOUT_TEXT)
        return
      }

      // End the calls still marked running (Stopped after an error).
      const finalTools = toolCalls.map(endTool)
      updateAgent((m) => ({ ...m, tool_calls: finalTools }))

      // Ensure non-empty response
      updateAgent((m) => {
        if (!m.content?.trim() && (!m.tool_calls || m.tool_calls.length === 0)) {
          return { ...m, content: 'The assistant is processing your request. Please try again if no response appears.' }
        }
        return m
      })
    } catch {
      // A conversation change: silent, as before.
      if (controller.signal.aborted && !timedOut) return
      // Something threw while the turn was shown: stop the stream first, then
      // mark the bubble like any error.
      controller.abort()
      markStopped(timedOut ? CHAT_TIMEOUT_TEXT : CHAT_EXCEPTION_TEXT)
    } finally {
      turnOver = true
      clearTimeout(idleTimer)
      if (turnFocusRef.current?.id === agentId) turnFocusRef.current.errored = errored
      setIsLoading(false)
      setStreamingId(null)
      onStreamingChange?.(null)
      abortRef.current = null
    }
  }

  // Try again resends the question as a new turn. The old bubble keeps what it
  // shows but loses its button, so one failed turn can't be sent twice.
  const handleRetry = (msg) => {
    if (isRecording || isLoading) return
    setMessages((prev) => prev.map((m) => (m.id === msg.id ? { ...m, retry_text: null } : m)))
    handleSend(msg.retry_text)
  }

  // Every turn disables the composer, and a pressed Try again or suggestion is
  // gone, so the turn can leave focus nowhere. When it ends: the new
  // bubble's Try again if it ended in error, else the composer, and only if
  // the turn lost focus (focusWasLost, MessageBubble.jsx). Never on mount and
  // never after a conversation change: the ref is empty then, and loadHistory
  // focuses the composer itself.
  useEffect(() => {
    const turn = turnFocusRef.current
    if (isLoading || !turn) return
    turnFocusRef.current = null
    focusAfterTurn(inputRef.current, turn.errored ? retryButtonOf(rootRef.current, turn.id) : null)
  }, [isLoading])

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const isEmpty = messages.length === 0

  return (
    <div className="chat-interface" ref={rootRef}>
      <ChatErrorLiveRegion text={errorAnnouncement} />
      {/* Outside the message scroll, so it stays in view while typing. */}
      <ConversationDurabilityNotice variant="chat" />
      <div className="chat-interface__messages">
        {isEmpty && loadingHistory ? (
          // Existing conversation is about to load — render nothing rather
          // than flash SuggestedPrompts during the GET round-trip.
          <div className="chat-interface__loading" aria-hidden="true" />
        ) : isEmpty ? (
          <SuggestedPrompts onSelect={handleSend} currentUser={currentUser} />
        ) : (
          <div className="chat-interface__messages-list">
            {messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                // Workspace-stable trace-link context from /api/me. Passed at
                // render rather than stamped onto each message: the AG-UI stream
                // carries only the trace id, and a replayed conversation out of
                // Lakebase stores only the trace id too — so both paths get
                // working links from one source.
                workspaceHost={currentUser?.workspace_host}
                experimentId={currentUser?.experiment_id}
                isStreaming={streamingId === msg.id}
                onRetry={msg.error && msg.retry_text ? () => handleRetry(msg) : undefined}
              />
            ))}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      <div className="chat-interface__input-area">
        <div className="chat-interface__input-wrap">
          <div className={`chat-interface__input-container ${isRecording ? 'chat-interface__input-container--recording' : ''}`}>
            <textarea
              ref={inputRef}
              className="chat-interface__input"
              value={isRecording ? micValue : input}
              onChange={(e) => { if (!isRecording) setInput(e.target.value) }}
              onKeyDown={handleKeyDown}
              placeholder={isRecording ? 'Listening…' : 'Message LakeRCM...'}
              rows={1}
              disabled={isLoading}
              readOnly={isRecording}
            />
            {micSupported && (
              <MicButton
                isRecording={isRecording}
                onToggle={handleMicToggle}
                disabled={isLoading || micUnavailable}
                title={
                  micUnavailable
                    ? 'Speech-to-text is unavailable'
                    : micError || (isRecording ? 'Stop dictation' : 'Start dictation')
                }
              />
            )}
            <button
              className={`chat-interface__send ${input.trim() && !isLoading && !isRecording ? 'active' : ''}`}
              onClick={() => handleSend()}
              disabled={!input.trim() || isLoading || isRecording}
              aria-label="Send"
            >
              {isLoading ? (
                <div className="chat-interface__send-spinner" />
              ) : (
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                  <line x1="12" y1="19" x2="12" y2="5" />
                  <polyline points="5 12 12 5 19 12" />
                </svg>
              )}
            </button>
          </div>
          <div className="chat-interface__footer">
            <AgentTierSelector
              value={tier}
              onChange={handleTierChange}
              effective={effectiveRouting}
              disabled={isLoading}
            />
            <p className="chat-interface__disclaimer">
              LakeRCM may produce inaccurate information. Verify extraction data.
            </p>
          </div>
        </div>
      </div>
    </div>
  )
}

export default ChatInterface
