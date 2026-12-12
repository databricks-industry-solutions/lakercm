import { useConversationDurability } from './conversationDurabilityStore'
import './ConversationDurabilityNotice.css'

// The exact copy agreed for the run (contract.md, UI section). "May" is
// accurate: earlier messages are forgotten only if the agent restarts while
// it is on in-memory state.
export const CONVERSATION_DURABILITY_COPY =
  "Chat memory isn't being saved right now, so the assistant may forget earlier messages in this conversation."

// Shown at the top of each chat surface, outside the message scroll, while the
// agent is keeping conversations only in memory. See conversationDurabilityStore
// for when it shows and clears.
//
// The live region is always mounted and only its contents change, so the text
// is announced once, politely, when it appears, and never cuts into a streaming
// answer. Focus never moves. There is no title, Retry or dismiss: a reviewer
// can't fix this, and the risk applies to every turn while it lasts.
//
// A sibling of StatusSyncNotice (pages/StatusSyncNotice), not a reuse: same
// tokens and icon-plus-text layout, but no Retry and no sync time.
export default function ConversationDurabilityNotice({ variant }) {
  const state = useConversationDurability()
  const className = variant
    ? `conversation-durability conversation-durability--${variant}`
    : 'conversation-durability'

  return (
    <div className={className} role="status" aria-live="polite" aria-atomic="true">
      {state === 'ephemeral' ? (
        <div className="conversation-durability__notice">
          <span className="conversation-durability__icon" aria-hidden="true">
            !
          </span>
          <p className="conversation-durability__text">{CONVERSATION_DURABILITY_COPY}</p>
        </div>
      ) : null}
    </div>
  )
}
