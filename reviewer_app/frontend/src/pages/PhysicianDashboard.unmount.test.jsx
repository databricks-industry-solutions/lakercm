import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import PhysicianDashboard from './PhysicianDashboard'

// A dashboard request can settle after the reviewer has left the page.
// The page must then drop the result or the error: no fade-in timer, no
// follow-up reads, no "Failed to load ..." log. The requests aren't aborted
// (the status sync is one shared POST that must finish), so the page checks
// that it is still mounted after each await.
//
// React 18 no longer warns about a state update on an unmounted component, so
// a stale setState can't be seen from here. These cases pin what can: the
// timer, the requests and the page's own failure logs.
//
// Each request gets its own deferred promise, so the test decides when it
// settles. setTimeout and clearTimeout are faked, as in
// PhysicianDashboard.fadeIn.test.jsx, and the page is settled with act().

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

const SUMMARY = {
  human_documents_reviewed: 4,
  human_accuracy_pct: 75,
  human_correct_count: 3,
  human_partially_correct_count: 1,
  human_incorrect_count: 0,
}

const deferred = () => {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

let errorSpy

beforeEach(() => {
  window.sessionStorage.clear()
  window.localStorage.clear()
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
  errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  api.syncDocumentStatus.mockResolvedValue({})
  api.getAnalyticsSummary.mockResolvedValue(SUMMARY)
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

const renderDashboard = ({ strict = false } = {}) => {
  const page = (
    <MemoryRouter>
      <PhysicianDashboard />
    </MemoryRouter>
  )
  return render(strict ? <StrictMode>{page}</StrictMode> : page)
}

// jsdom queues a storage event with setTimeout(0) when the sync's success time
// is saved (StatusSyncNotice.jsx). Run what is due now, so only the page's own
// timers are left to count.
const flushDue = () => act(() => {
  vi.advanceTimersByTime(0)
})

// How many times the page itself logged this failure. The API client's own
// log (lakeRcmApi.js) is mocked out here.
const pageLogs = (text) => errorSpy.mock.calls.filter((call) => call[0] === text).length

const accuracyContent = () => document.querySelector('.accuracy-content')

describe('dashboard requests that settle after unmount', () => {
  it('P1: the summary resolves after unmount -> no fade-in timer', async () => {
    const summary = deferred()
    api.getAnalyticsSummary.mockReturnValue(summary.promise)
    const { unmount } = renderDashboard()
    await settle()
    flushDue()
    expect(api.getAnalyticsSummary).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)

    unmount()
    await act(async () => {
      summary.resolve(SUMMARY)
    })
    await settle()

    expect(vi.getTimerCount()).toBe(0)
  })

  it('P2: the status sync resolves after unmount -> no reads sent, no timer', async () => {
    const sync = deferred()
    api.syncDocumentStatus.mockReturnValue(sync.promise)
    const { unmount } = renderDashboard()
    await settle()
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(1)
    expect(api.getAnalyticsSummary).not.toHaveBeenCalled()

    unmount()
    await act(async () => {
      sync.resolve({})
    })
    await settle()
    flushDue()

    expect({
      summary: api.getAnalyticsSummary.mock.calls.length,
      metrics: api.getProcessingMetrics.mock.calls.length,
      counts: api.getDocumentStatusCounts.mock.calls.length,
      timers: vi.getTimerCount(),
    }).toEqual({ summary: 0, metrics: 0, counts: 0, timers: 0 })
  })

  it('P3: the summary rejects after unmount -> no "Failed to load accuracy:" log', async () => {
    const summary = deferred()
    api.getAnalyticsSummary.mockReturnValue(summary.promise)
    const { unmount } = renderDashboard()
    await settle()
    expect(api.getAnalyticsSummary).toHaveBeenCalledTimes(1)

    unmount()
    await act(async () => {
      summary.reject(new Error('warehouse down'))
    })
    await settle()

    expect(pageLogs('Failed to load accuracy:')).toBe(0)
  })

  it('P4: the recent reviews reject after unmount -> no "Failed to load reviews:" log', async () => {
    const reviews = deferred()
    api.getRecentReviews.mockReturnValue(reviews.promise)
    const { unmount } = renderDashboard()
    await settle()
    expect(api.getRecentReviews).toHaveBeenCalledTimes(1)

    unmount()
    await act(async () => {
      reviews.reject(new Error('lakebase down'))
    })
    await settle()

    expect(pageLogs('Failed to load reviews:')).toBe(0)
  })

  it('P5: the reviewer list rejects after unmount -> no "Failed to load reviewers:" log', async () => {
    const reviewers = deferred()
    api.getReviewerList.mockReturnValue(reviewers.promise)
    const { unmount } = renderDashboard()
    await settle()
    expect(api.getReviewerList).toHaveBeenCalledTimes(1)

    unmount()
    await act(async () => {
      reviewers.reject(new Error('lakebase down'))
    })
    await settle()

    expect(pageLogs('Failed to load reviewers:')).toBe(0)
  })

  it('P6: the show-auto-verified reload rejects after unmount -> no "Failed to load reviews:" log', async () => {
    const reload = deferred()
    api.getRecentReviews
      .mockResolvedValueOnce({ reviews: [], total_count: 0, offset: 0 })
      .mockReturnValueOnce(reload.promise)
    const { unmount } = renderDashboard()
    await settle()
    fireEvent.click(screen.getByLabelText('Show auto-verified'))
    expect(api.getRecentReviews).toHaveBeenCalledTimes(2)

    unmount()
    await act(async () => {
      reload.reject(new Error('lakebase down'))
    })
    await settle()

    expect(pageLogs('Failed to load reviews:')).toBe(0)
  })

  it('P7: the status-sync retry resolves after unmount -> no re-read, no timer', async () => {
    const retry = deferred()
    api.syncDocumentStatus
      .mockRejectedValueOnce(new Error('sync down'))
      .mockReturnValueOnce(retry.promise)
    const { unmount } = renderDashboard()
    await settle()
    // The failed sync doesn't stop the first read; it raises the notice.
    expect(api.getAnalyticsSummary).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2)
    // The first read's fade-in is due at 50 ms; let it run so only timers
    // started after the unmount are counted.
    act(() => {
      vi.advanceTimersByTime(FADE_IN_MS)
    })
    expect(vi.getTimerCount()).toBe(0)

    unmount()
    await act(async () => {
      retry.resolve({})
    })
    await settle()
    flushDue()

    expect({
      summary: api.getAnalyticsSummary.mock.calls.length,
      timers: vi.getTimerCount(),
    }).toEqual({ summary: 1, timers: 0 })
  })

  it('C1 control: under StrictMode a mounted page still loads and fades in at 50 ms', async () => {
    renderDashboard({ strict: true })
    await settle()
    expect(screen.getByText('Human Review Accuracy')).toBeInTheDocument()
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

  it('C2 control: a mounted page still shows a real failure and logs it once', async () => {
    api.getAnalyticsSummary.mockRejectedValue(new Error('warehouse down'))
    renderDashboard()
    await settle()

    expect(screen.getByText('warehouse down')).toBeInTheDocument()
    expect(pageLogs('Failed to load accuracy:')).toBe(1)
  })
})
