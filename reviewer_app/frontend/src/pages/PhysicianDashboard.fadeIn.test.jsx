import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import PhysicianDashboard from './PhysicianDashboard'

// The accuracy cards fade in 50 ms after they load (a setTimeout in
// fetchAccuracy). That timer used to outlive the page: a test file ending
// inside those 50 ms left it to fire after jsdom's teardown, and React then
// threw "ReferenceError: window is not defined" from it. Vitest counts that as
// an unhandled error and exits 1, even with every test green, so the Frontend
// job flaked red.
//
// setTimeout and clearTimeout are faked, so the timer only fires when a test
// says. Nothing else is: testing-library's async queries wait on a real
// setTimeout(0), so the page's data is settled with act() instead.

vi.mock('../api/lakeRcmApi', () => ({
  syncDocumentStatus: vi.fn(),
  getAnalyticsSummary: vi.fn(),
  getProcessingMetrics: vi.fn(),
  getDocumentStatusCounts: vi.fn(),
  getRecentReviews: vi.fn(),
  getReviewerList: vi.fn(),
}))

const api = await import('../api/lakeRcmApi')

const FADE_IN_MS = 50

beforeEach(() => {
  window.sessionStorage.clear()
  window.localStorage.clear()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  api.syncDocumentStatus.mockResolvedValue({})
  api.getAnalyticsSummary.mockResolvedValue({
    human_documents_reviewed: 4,
    human_accuracy_pct: 75,
    human_correct_count: 3,
    human_partially_correct_count: 1,
    human_incorrect_count: 0,
  })
  api.getProcessingMetrics.mockResolvedValue({ pipeline: { total: 0 }, review: { total: 0 } })
  api.getDocumentStatusCounts.mockResolvedValue({
    processing: 0, pending: 1, reviewed: 3, auto_verified: 0, total: 4,
  })
  api.getRecentReviews.mockResolvedValue({ reviews: [], total_count: 0, offset: 0 })
  api.getReviewerList.mockResolvedValue({ reviewers: [] })
})

afterEach(() => {
  vi.useRealTimers()
})

// Let the mocked API calls resolve and the page re-render, without moving the
// fake clock.
const settle = async () => {
  for (let i = 0; i < 10; i += 1) {
    await act(async () => {})
  }
}

const renderDashboard = async () => {
  const view = render(
    <MemoryRouter>
      <PhysicianDashboard />
    </MemoryRouter>
  )
  await settle()
  // The summary is on screen: fetchAccuracy has scheduled its fade-in.
  expect(screen.getByText('Human Review Accuracy')).toBeInTheDocument()
  return view
}

const accuracyContent = () => document.querySelector('.accuracy-content')

describe('the dashboard accuracy fade-in timer', () => {
  it('still fades the accuracy cards in 50 ms after they load', async () => {
    await renderDashboard()
    expect(accuracyContent()).not.toHaveClass('accuracy-visible')

    act(() => {
      vi.advanceTimersByTime(FADE_IN_MS - 1)
    })
    expect(accuracyContent()).not.toHaveClass('accuracy-visible')

    act(() => {
      vi.advanceTimersByTime(1)
    })
    expect(accuracyContent()).toHaveClass('accuracy-visible')
  })

  it('leaves no timer pending once the page unmounts', async () => {
    const { unmount } = await renderDashboard()
    // Run what is due now: jsdom queues a storage event with setTimeout(0)
    // when the sync's success time is saved (StatusSyncNotice.jsx). That
    // leaves the fade-in as the only timer.
    act(() => {
      vi.advanceTimersByTime(0)
    })
    expect(vi.getTimerCount()).toBe(1)

    unmount()
    expect(vi.getTimerCount()).toBe(0)
  })
})
