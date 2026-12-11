import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import App from './App'
import ConversationDurabilityNotice, {
  CONVERSATION_DURABILITY_COPY,
} from './components/ConversationDurabilityNotice/ConversationDurabilityNotice'
import {
  reportConversationDurability,
  resetConversationDurabilityForTests,
} from './components/ConversationDurabilityNotice/conversationDurabilityStore'

// App fetches /api/me once on load and seeds the chat surfaces' durability
// notice from its conversation_durability field. The pages are stubbed: this
// file is about that one wire, and the notice is rendered beside App the way
// either chat surface would render it.

vi.mock('./api/lakeRcmApi', () => ({
  checkHealth: vi.fn(),
  getCurrentUser: vi.fn(),
}))
vi.mock('./components/Header', () => ({ default: () => null }))
vi.mock('./pages/DocumentsPage', () => ({ default: () => null }))
vi.mock('./pages/DocumentDetailPage', () => ({ default: () => null }))
vi.mock('./pages/PhysicianDashboard', () => ({ default: () => null }))
vi.mock('./pages/ChatPage', () => ({ default: () => null }))
vi.mock('./pages/SettingsPage', () => ({ default: () => null }))
vi.mock('./pages/AdminPage', () => ({ default: () => null }))

const api = await import('./api/lakeRcmApi')

const ME = { email: 'reviewer@example.com', workspace_host: 'https://dbc-1.cloud.databricks.com' }

const renderApp = () =>
  render(
    <MemoryRouter initialEntries={['/overview']}>
      <App />
      <ConversationDurabilityNotice />
    </MemoryRouter>
  )

const noticeShown = () => screen.queryByText(CONVERSATION_DURABILITY_COPY) !== null

beforeEach(() => {
  act(() => resetConversationDurabilityForTests())
  api.checkHealth.mockResolvedValue({ status: 'healthy' })
})

describe('App — /api/me seeds the durability notice', () => {
  it('shows the notice when /api/me reports ephemeral', async () => {
    api.getCurrentUser.mockResolvedValue({
      ...ME,
      conversation_durability: { state: 'ephemeral', reason: 'checkpointer_init_failed' },
    })
    renderApp()
    await waitFor(() => expect(noticeShown()).toBe(true))
  })

  it('shows nothing when /api/me reports durable', async () => {
    api.getCurrentUser.mockResolvedValue({
      ...ME,
      conversation_durability: { state: 'durable', reason: null },
    })
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
  })

  it('shows nothing when /api/me has no such field (an older reviewer app)', async () => {
    api.getCurrentUser.mockResolvedValue(ME)
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
  })

  it('shows nothing when /api/me fails', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {})
    api.getCurrentUser.mockRejectedValue(new Error('HTTP 502'))
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
  })

  it.each([
    ['ephemeral with a numeric reason', { state: 'ephemeral', reason: 42 }],
    ['ephemeral with no reason field', { state: 'ephemeral' }],
    ['unknown', { state: 'unknown', reason: 'agent_unreachable' }],
    ['a bare string', 'ephemeral'],
  ])('shows nothing when /api/me reports %s', async (_label, value) => {
    api.getCurrentUser.mockResolvedValue({ ...ME, conversation_durability: value })
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())
    await act(async () => {})
    expect(screen.getByRole('status')).toBeEmptyDOMElement()
  })

  it('still applies the /api/me reply after malformed stream events', async () => {
    // Malformed events change nothing, so they don't outrank /api/me.
    let reply
    api.getCurrentUser.mockReturnValue(
      new Promise((resolve) => {
        reply = resolve
      })
    )
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())

    act(() => reportConversationDurability({ state: 'durable', reason: 42 }))
    act(() => reportConversationDurability({ state: 'durable', reason: 'graph_memory' }))
    await act(async () => {
      reply({ ...ME, conversation_durability: { state: 'ephemeral', reason: 'graph_memory' } })
    })
    expect(noticeShown()).toBe(true)
  })

  it('does not overwrite a stream value that arrived before the /api/me reply', async () => {
    let reply
    api.getCurrentUser.mockReturnValue(
      new Promise((resolve) => {
        reply = resolve
      })
    )
    renderApp()
    await waitFor(() => expect(api.getCurrentUser).toHaveBeenCalled())

    // A chat turn reports durable while /api/me is still in flight ...
    act(() => reportConversationDurability({ state: 'durable', reason: null }))
    // ... and then the older /api/me reply lands, saying ephemeral.
    await act(async () => {
      reply({ ...ME, conversation_durability: { state: 'ephemeral', reason: 'graph_memory' } })
    })
    expect(noticeShown()).toBe(false)
  })
})
