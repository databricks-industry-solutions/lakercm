import { useSyncExternalStore } from 'react'

// Whether the agent is saving conversations durably, as the reviewer app last
// reported it. One module store for the whole tab, shared by both chat surfaces
// (ChatInterface and ReviewerAssistantPane), because the state belongs to the
// agent process, not to a conversation or a page.
//
// Two sources feed it, both carrying {state, reason}
// (contract, 2026-11-20 run "state durability"):
//   * the stream: the reviewer app sends one AG-UI CUSTOM
//     `conversation_durability` event per chat request, right after RUN_STARTED.
//     chatApi.js turns it into a {type: 'durability'} event and the surfaces'
//     event loops call reportConversationDurability().
//   * /api/me: App.jsx seeds the store once, on load, with
//     seedConversationDurability().
//
// Rules (PM decision, bus seq 64 and 68):
//   * "ephemeral" shows the notice with any string reason or null. The code
//     itself isn't checked: it's never displayed, and hiding a real loss over a
//     code the UI doesn't know is the worse error.
//   * "durable" clears it, but only with reason exactly null (the contract
//     pairs durable with reason null). A durable with any other reason, or with
//     no reason field, is malformed, and a malformed value must not clear a
//     warning.
//   * Anything else ("unknown", a missing field from an older reviewer app,
//     a malformed value, a failed /api/me) changes nothing. At first that means
//     no notice. An older agent and every slow health probe report "unknown", so
//     warning on it would be a false alarm that teaches people to ignore the
//     real one.
//   * Values are judged as received: chatApi.js passes state and reason through
//     without coercing them.
//   * The /api/me seed applies at most once, and never after a stream has
//     reported a known state: a stream value is always newer than the /api/me
//     reply requested at load, so a late reply must not overwrite it.
//   * The reason code is kept out of the UI; it belongs in /health.

let lastKnown = null // 'durable' | 'ephemeral' | null (nothing known yet)
let streamReported = false
let seeded = false
const listeners = new Set()

const knownState = (value) => {
  if (!value || typeof value !== 'object') return null
  const { state, reason } = value
  if (state === 'durable') return reason === null ? 'durable' : null
  if (state === 'ephemeral') {
    return reason === null || typeof reason === 'string' ? 'ephemeral' : null
  }
  return null
}

const apply = (state) => {
  // Same value, no notification: a repeat of the per-request event must not
  // re-render the notice, or a screen reader could announce it again.
  if (state === lastKnown) return
  lastKnown = state
  listeners.forEach((listener) => listener())
}

/** Report a {state, reason} from the chat stream. */
export function reportConversationDurability(value) {
  const state = knownState(value)
  if (!state) return
  streamReported = true
  apply(state)
}

/** Seed from /api/me's conversation_durability. Applies at most once. */
export function seedConversationDurability(value) {
  if (seeded) return
  seeded = true
  if (streamReported) return
  const state = knownState(value)
  if (state) apply(state)
}

const subscribe = (listener) => {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

const getSnapshot = () => lastKnown

/** The last known state: 'durable', 'ephemeral', or null. */
export const useConversationDurability = () =>
  useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

/** Tests only: forget everything, as a fresh page load would. */
export function resetConversationDurabilityForTests() {
  lastKnown = null
  streamReported = false
  seeded = false
  listeners.forEach((listener) => listener())
}
