import { useState, useRef, useEffect, useId } from 'react'
import { flushSync } from 'react-dom'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import ToolCallCard from '../ToolCallCard/ToolCallCard'
import { postFeedback } from '../../api/chatApi'
import './MessageBubble.css'

// A reply cut after part of the answer. The rule depends on the bubble's
// state, not on the error's code: a bubble that already has text or tool cards
// keeps them and gets the error as `error_text`, shown in a notice under them
// and marked "Incomplete answer" at the top. An empty bubble shows the error
// as its content, as before. Both are `error: true` with `retry_text`, so Try
// again resends the question. No assistant row is saved for a turn without
// RUN_FINISHED, so the partial answer is gone after a reload.
export const INCOMPLETE_ANSWER_LABEL = 'Incomplete answer'

export const hasPartialAnswer = (content, toolCalls) =>
  !!content?.trim() || (toolCalls?.length ?? 0) > 0

export function withChatError(message, text, retryText) {
  if (!hasPartialAnswer(message.content, message.tool_calls)) {
    return { ...message, content: text, error: true, retry_text: retryText }
  }
  return { ...message, error: true, error_text: text, retry_text: retryText }
}

// What the surface's live region says when the error arrives.
export const chatErrorAnnouncement = (text, kept) =>
  kept ? `${INCOMPLETE_ANSWER_LABEL}. ${text}` : text

// What Copy writes. A bubble kept after a cut starts with the tag's
// words and ends with its notice, each its own paragraph, so a pasted partial
// can't read as complete and a table or list in it stays one. Every other
// bubble (a complete answer, an empty error bubble) copies its content as is.
export const copyText = (message) =>
  message.error && message.error_text
    ? `${INCOMPLETE_ANSWER_LABEL}:\n\n${message.content}\n\n${message.error_text}`
    : message.content || ''

// What Copy's status says, one string per outcome on every bubble.
// The status is read, never seen; a failure also shows on the button.
export const COPY_DONE_TEXT = 'Response copied'
export const COPY_FAILED_TEXT = "Couldn't copy the response. Select the text and copy it instead."
export const COPY_STATUS_MS = 1500

// Where focus goes when a chat turn ends, on both surfaces. Only if the
// turn lost it: focus is on the body (a pressed Try again or suggestion is
// gone, and Chrome drops focus from a control that gets disabled), on a
// control that is still disabled (Send, with the composer now empty), or
// still on the composer (where a browser that keeps focus on a disabled
// control leaves it). Anywhere else, the user put it there during the turn.
// Focusing a text field would take the page's selection away.
export function focusWasLost(composer) {
  const a = document.activeElement
  // A selection made during the turn means the user is reading or copying.
  if (!a || a === document.body) return document.getSelection()?.isCollapsed !== false
  return a === composer || a.disabled === true
}

// A turn that ended in error: its bubble's Try again, which is described by
// the error, so focus and message land together. Otherwise, or
// if that button isn't there, the composer.
export function focusAfterTurn(composer, retryButton) {
  if (!focusWasLost(composer)) return
  ;(retryButton || composer)?.focus()
}

export const retryButtonOf = (root, messageId) =>
  root?.querySelector(`[data-message-id="${messageId}"] .msg__retry-btn`) ?? null

// One per chat surface: visually hidden, polite, read once per error. No
// role="alert" in the bubbles (it repeats on re-renders) and no focus move.
// aria-live + aria-atomic are what role="status" implies; the role itself is
// left off because each surface already has one role="status" region, the
// durability notice, and its tests find it by that role.
export function ChatErrorLiveRegion({ text }) {
  return (
    <div
      className="msg-live-region"
      aria-live="polite"
      aria-atomic="true"
      data-testid="chat-error-live"
    >
      {text}
    </div>
  )
}

function WarningIcon({ size = 14 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z" />
      <line x1="12" y1="9" x2="12" y2="13" />
      <line x1="12" y1="17" x2="12.01" y2="17" />
    </svg>
  )
}

function ThumbIcon({ up }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      {up ? (
        <path d="M7 10v12M15 5.88L14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H7V10a5 5 0 0 0 5-5V3a3 3 0 0 1 3 2.88z" />
      ) : (
        <path d="M17 14V2M9 18.12L10 14H4.17a2 2 0 0 1-1.92-2.56l2.33-8A2 2 0 0 1 6.5 2H17v12a5 5 0 0 0-5 5v2a3 3 0 0 1-3-2.88z" />
      )}
    </svg>
  )
}

function CopyIcon({ copied, failed }) {
  // 16 px like the other action icons, so a failure doesn't shift the thumbs.
  if (failed) return <WarningIcon size={16} />
  if (copied) {
    return (
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
        <polyline points="20 6 9 17 4 12" />
      </svg>
    )
  }
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="9" width="13" height="13" rx="2" ry="2" />
      <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1" />
    </svg>
  )
}

const RATIONALE_PROMPTS = [
  { value: 'inaccurate', label: 'Inaccurate' },
  { value: 'unhelpful', label: 'Unhelpful' },
  { value: 'unsafe', label: 'Unsafe / inappropriate' },
  { value: 'wrong_tool', label: 'Wrong tool / data' },
  { value: 'other', label: 'Other' },
]

function MessageBubble({
  message,
  isStreaming,
  onRetry,
  workspaceHost,
  experimentId,
}) {
  const isUser = message.role === 'user'
  const toolCalls = message.tool_calls || []
  // Initialize from server-hydrated feedback so reload preserves selection.
  // The reviewer GET /conversations/{id} batch-fetches this from the agent
  // app's /feedback endpoint, which in turn reads MLflow trace assessments.
  const initialFeedback =
    typeof message.feedback === 'boolean' ? message.feedback : null
  const [feedback, setFeedback] = useState(initialFeedback)
  const [sending, setSending] = useState(false)
  const [showRationale, setShowRationale] = useState(false)
  const [rationaleTags, setRationaleTags] = useState([])
  const [rationaleText, setRationaleText] = useState('')
  const [rationaleSubmitted, setRationaleSubmitted] = useState(false)
  // 'copied' for 1.5 s; 'failed' until the next Copy, so its title can be read.
  const [copyResult, setCopyResult] = useState(null)
  const [copyStatus, setCopyStatus] = useState('')
  const copyTimerRef = useRef(null)
  const mountedRef = useRef(true)
  const copied = copyResult === 'copied'
  const copyFailed = copyResult === 'failed'
  const rationaleTextareaRef = useRef(null)

  const submitBinary = async (value) => {
    if (!message.trace_id || sending) return
    if (feedback === value) return  // already at this value — no redundant POST
    const previous = feedback
    setSending(true)
    setFeedback(value)  // Optimistic; rolled back on error.
    // Switching FROM down TO up means the user changed their mind — collapse
    // the rationale form. The earlier rationale assessment (if submitted) is
    // preserved on the trace as audit history; the latest assessment value
    // wins for `feedback.user_satisfaction` filters.
    if (value === true) {
      setShowRationale(false)
      setRationaleSubmitted(false)
    }
    try {
      await postFeedback(message.trace_id, value)
    } catch {
      setFeedback(previous)
    } finally {
      setSending(false)
    }
  }

  const handleThumbDown = () => {
    if (feedback === false) {
      // Already thumbs-downed; treat the click as "let me leave a comment".
      setShowRationale(true)
      return
    }
    submitBinary(false)
    setShowRationale(true)
  }

  const submitRationale = async () => {
    if (!message.trace_id || rationaleSubmitted) return
    const tags = rationaleTags.length ? `[${rationaleTags.join(', ')}] ` : ''
    const rationale = `${tags}${rationaleText.trim()}`.trim()
    if (!rationale) {
      setShowRationale(false)
      return
    }
    setRationaleSubmitted(true)
    try {
      // Second assessment on the same trace; MLflow stacks these so the
      // curator sees both the binary signal and the labeled rationale.
      await postFeedback(message.trace_id, false, rationale)
    } catch {
      setRationaleSubmitted(false)
      return
    }
    setShowRationale(false)
  }

  const dismissRationale = () => setShowRationale(false)

  const toggleTag = (tag) => {
    setRationaleTags((prev) =>
      prev.includes(tag) ? prev.filter((t) => t !== tag) : [...prev, tag]
    )
  }

  // Each click restarts this bubble's 1.5 s. The status is emptied first, so
  // the same words twice are a change a screen reader reads again. The empty
  // status is committed on its own (flushSync): with no clipboard API the
  // handler never awaits, and React would batch '' and the same text into no
  // DOM change at all.
  const copyContent = async () => {
    flushSync(() => setCopyStatus(''))
    let ok = true
    try {
      await navigator.clipboard.writeText(copyText(message))
    } catch {
      // No clipboard API (an insecure context), or the browser refused.
      ok = false
    }
    // The bubble went away while the write was pending: start no timer.
    if (!mountedRef.current) return
    // Cleared after the write, so a second click that starts before the
    // first one's write ends still gets its own 1.5 s.
    clearTimeout(copyTimerRef.current)
    setCopyResult(ok ? 'copied' : 'failed')
    setCopyStatus(ok ? COPY_DONE_TEXT : COPY_FAILED_TEXT)
    copyTimerRef.current = setTimeout(() => {
      setCopyStatus('')
      if (ok) setCopyResult(null)
    }, COPY_STATUS_MS)
  }

  useEffect(() => {
    // Set here too, so StrictMode's second mount (main.jsx) sets it again.
    mountedRef.current = true
    return () => {
      mountedRef.current = false
      clearTimeout(copyTimerRef.current)
    }
  }, [])

  useEffect(() => {
    if (showRationale) {
      // Focus the textarea after the form opens so the user can type immediately.
      const t = setTimeout(() => rationaleTextareaRef.current?.focus(), 50)
      return () => clearTimeout(t)
    }
  }, [showRationale])

  const showActions =
    !isUser && !isStreaming && message.content?.trim()
  // No thumbs on any error bubble: a rating on a failed turn would land on
  // its trace's user_satisfaction. Copy stays.
  const showThumbs = showActions && !!message.trace_id && !message.error
  const isError = !isUser && !!message.error
  const incomplete = isError && !!message.error_text
  // What Try again is described by: the notice, or the bubble's own error
  // text when there was no partial answer. On a kept partial, the tag comes
  // first, so focus reads what the live region says.
  const errorTextId = useId()
  const tagId = useId()

  return (
    <div className={`msg ${isUser ? 'msg--user' : 'msg--assistant'}${isError ? ' msg--error' : ''}`} data-message-id={message.id}>
      <div className="msg__avatar">
        {isUser ? (
          <div className="msg__avatar-circle msg__avatar-circle--user">Y</div>
        ) : (
          <div className="msg__avatar-circle msg__avatar-circle--assistant">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              <path d="M9 12h6M9 16h6M9 8h6M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z" />
            </svg>
          </div>
        )}
      </div>
      <div className="msg__body">
        <span className="msg__name">{isUser ? 'You' : 'LakeRCM'}</span>
        {/* At the top: on a long partial answer, a note at the bottom comes
            too late. A sibling of the markdown, never part of its string. */}
        {incomplete && (
          <div className="msg__incomplete-tag" id={tagId} data-testid="msg-incomplete-tag">
            <WarningIcon />
            <span>{INCOMPLETE_ANSWER_LABEL}</span>
          </div>
        )}
        {!isUser && toolCalls.length > 0 && (
          <div className="msg__tools">
            {toolCalls.map((tc, i) => (
              <ToolCallCard
                key={tc.run_id || `${tc.tool}-${i}`}
                toolCall={tc}
                traceId={message.trace_id}
                // Per-message value wins when the stream supplied one; otherwise
                // fall back to the workspace-stable values from /api/me.
                workspaceHost={message.workspace_host || workspaceHost}
                experimentId={message.experiment_id || experimentId}
              />
            ))}
          </div>
        )}
        <div className="msg__content">
          {isUser ? (
            <p className="msg__text">{message.content}</p>
          ) : (
            <div
              className="msg__markdown"
              // An empty bubble's error is its content: the same hook as the
              // notice under a partial answer, for tests and readers.
              id={isError && !incomplete ? errorTextId : undefined}
              data-testid={isError && !incomplete ? 'msg-error-notice' : undefined}
            >
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {message.content || ''}
              </ReactMarkdown>
              {isStreaming && !message.content && toolCalls.length === 0 && (
                <div className="msg__thinking">
                  <span className="msg__dot" />
                  <span className="msg__dot" />
                  <span className="msg__dot" />
                </div>
              )}
              {isStreaming && message.content && (
                <span className="msg__cursor" />
              )}
            </div>
          )}
        </div>
        {/* Outside the markdown container, so an open table, list or code
            fence in the partial text can't swallow it. */}
        {incomplete && (
          <p className="msg__error-notice" id={errorTextId} data-testid="msg-error-notice">
            {message.error_text}
          </p>
        )}
        {message.error && onRetry && (
          <div className="msg__retry">
            <button
              className="msg__retry-btn"
              onClick={onRetry}
              aria-describedby={incomplete ? `${tagId} ${errorTextId}` : isError ? errorTextId : undefined}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
                <polyline points="3 3 3 8 8 8" />
              </svg>
              Try again
            </button>
          </div>
        )}
        {showActions && (
          <div className="msg__actions">
            <button
              className={`msg__action-btn ${copied ? 'msg__action-btn--success' : ''}`}
              onClick={copyContent}
              title={copied ? 'Copied' : copyFailed ? COPY_FAILED_TEXT : 'Copy response'}
              aria-label="Copy response"
            >
              <CopyIcon copied={copied} failed={copyFailed} />
            </button>
            {showThumbs && (
              <>
                <button
                  className={`msg__action-btn ${feedback === true ? 'msg__action-btn--up' : ''}`}
                  onClick={() => submitBinary(true)}
                  disabled={sending}
                  title="Helpful"
                  aria-label="Mark response helpful"
                >
                  <ThumbIcon up />
                </button>
                <button
                  className={`msg__action-btn ${feedback === false ? 'msg__action-btn--down' : ''}`}
                  onClick={handleThumbDown}
                  disabled={sending}
                  title="Not helpful"
                  aria-label="Mark response not helpful"
                >
                  <ThumbIcon />
                </button>
              </>
            )}
            {/* Read, never seen; rendered with the row so it exists before
                its text changes. Not chat-error-live. */}
            <span className="msg-live-region" aria-live="polite" aria-atomic="true" data-copy-status="">
              {copyStatus}
            </span>
          </div>
        )}
        {showRationale && (
          <div className="msg__rationale">
            <div className="msg__rationale-header">
              <span className="msg__rationale-title">What went wrong?</span>
              <button
                className="msg__rationale-close"
                onClick={dismissRationale}
                aria-label="Dismiss feedback form"
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
                  <line x1="18" y1="6" x2="6" y2="18" />
                  <line x1="6" y1="6" x2="18" y2="18" />
                </svg>
              </button>
            </div>
            <div className="msg__rationale-tags">
              {RATIONALE_PROMPTS.map((p) => (
                <button
                  key={p.value}
                  type="button"
                  className={`msg__rationale-tag ${rationaleTags.includes(p.value) ? 'msg__rationale-tag--active' : ''}`}
                  onClick={() => toggleTag(p.value)}
                  disabled={rationaleSubmitted}
                >
                  {p.label}
                </button>
              ))}
            </div>
            <textarea
              ref={rationaleTextareaRef}
              className="msg__rationale-textarea"
              value={rationaleText}
              onChange={(e) => setRationaleText(e.target.value)}
              placeholder="Optional: tell us more so we can improve the prompt."
              rows={2}
              disabled={rationaleSubmitted}
            />
            <div className="msg__rationale-footer">
              <button
                className="msg__rationale-submit"
                onClick={submitRationale}
                disabled={rationaleSubmitted}
              >
                {rationaleSubmitted ? 'Sent' : 'Send feedback'}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

export default MessageBubble
