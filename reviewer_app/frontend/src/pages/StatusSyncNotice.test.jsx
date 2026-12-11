import { beforeEach, describe, expect, it, vi } from 'vitest'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import DocumentsPage from './DocumentsPage'
import PhysicianDashboard from './PhysicianDashboard'

// A failed status sync used to be swallowed on both pages, so the statuses on
// screen could be stale with nothing saying so. These render the real pages
// against a mocked API and check the notice, its Retry, and that a failed sync
// never stops the rest of the page from loading.

vi.mock('../api/lakeRcmApi', () => ({
  syncDocumentStatus: vi.fn(),
  // DocumentsPage
  listDocuments: vi.fn(),
  getReviewDraftIds: vi.fn(),
  uploadDocument: vi.fn(),
  deleteDocument: vi.fn(),
  // PhysicianDashboard
  getAnalyticsSummary: vi.fn(),
  getProcessingMetrics: vi.fn(),
  getDocumentStatusCounts: vi.fn(),
  getRecentReviews: vi.fn(),
  getReviewerList: vi.fn(),
}))

const api = await import('../api/lakeRcmApi')

const LAST_SUCCESS_KEY = 'statusSync.lastSuccessAt'
const SYNC_DOWN = new Error('Request failed with status code 503')

const deferred = () => {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

// Each page with the call that proves its own data loaded and a visible
// marker of that data. "Re-read" below means this call ran again.
const PAGES = [
  {
    name: 'DocumentsPage',
    element: <DocumentsPage />,
    dataCall: () => api.listDocuments,
    loaded: () => screen.findByText('claim-001.pdf'),
  },
  {
    name: 'PhysicianDashboard',
    element: <PhysicianDashboard />,
    dataCall: () => api.getAnalyticsSummary,
    loaded: () => screen.findByText('Human Review Accuracy'),
  },
]

const renderPage = (element) => render(<MemoryRouter>{element}</MemoryRouter>)

beforeEach(() => {
  window.sessionStorage.clear()
  // The hook logs each failure; keep the expected ones out of the test output.
  vi.spyOn(console, 'warn').mockImplementation(() => {})

  api.listDocuments.mockResolvedValue({
    // 'pending', not 'processing', so the page does not start its poll.
    documents: [{ id: 'doc-1', document_name: 'claim-001.pdf', processing_status: 'pending' }],
    total_count: 1,
  })
  api.getReviewDraftIds.mockResolvedValue([])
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

describe.each(PAGES)('$name status-sync notice', ({ element, dataCall, loaded }) => {
  it('says no successful sync is recorded yet, and the page still loads, when the first sync fails', async () => {
    api.syncDocumentStatus.mockRejectedValue(SYNC_DOWN)
    renderPage(element)

    const notice = await screen.findByRole('alert')
    expect(notice).toHaveTextContent(/could not be refreshed and may be out of date/i)
    expect(notice).toHaveTextContent(/No successful sync recorded yet in this session/i)
    expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled()
    // The failure did not block the page's own data.
    await loaded()
  })

  it('shows the time of the last successful sync this session', async () => {
    const lastSuccess = new Date(2026, 10, 19, 9, 41).getTime()
    window.sessionStorage.setItem(LAST_SUCCESS_KEY, String(lastSuccess))
    api.syncDocumentStatus.mockRejectedValue(SYNC_DOWN)
    renderPage(element)

    const notice = await screen.findByRole('alert')
    expect(notice).toHaveTextContent(/Last recorded successful sync:/)
    expect(notice).not.toHaveTextContent(/No successful sync recorded/i)
    expect(notice.querySelector('time')).toHaveAttribute(
      'dateTime',
      new Date(lastSuccess).toISOString(),
    )
    await loaded()
  })

  it('shows no notice when the sync succeeds, and records the time', async () => {
    api.syncDocumentStatus.mockResolvedValue({ updated: 0 })
    renderPage(element)

    await loaded()
    expect(screen.queryByRole('alert')).toBeNull()
    expect(Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))).toBeGreaterThan(0)
  })

  it('Retry re-runs the sync, clears the notice on success, and re-reads the data', async () => {
    api.syncDocumentStatus
      .mockRejectedValueOnce(SYNC_DOWN)
      .mockResolvedValueOnce({ updated: 2 })
    renderPage(element)
    await screen.findByRole('alert')
    await loaded()
    expect(dataCall()).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2)
    await waitFor(() => expect(dataCall()).toHaveBeenCalledTimes(2))
    expect(Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))).toBeGreaterThan(0)
  })

  it('keeps the notice, and does not re-read, when Retry fails too', async () => {
    api.syncDocumentStatus.mockRejectedValue(SYNC_DOWN)
    renderPage(element)
    await screen.findByRole('alert')
    await loaded()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))

    await waitFor(() => expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(screen.getByRole('button', { name: 'Retry' })).toBeEnabled())
    expect(screen.getByRole('alert')).toHaveTextContent(/No successful sync recorded yet/i)
    expect(dataCall()).toHaveBeenCalledTimes(1)
  })

  it('does not send a second sync while a retry is in flight', async () => {
    const retry = deferred()
    api.syncDocumentStatus
      .mockRejectedValueOnce(SYNC_DOWN)
      .mockReturnValueOnce(retry.promise)
    renderPage(element)
    await screen.findByRole('alert')

    const button = screen.getByRole('button', { name: 'Retry' })
    fireEvent.click(button)
    fireEvent.click(button)

    expect(await screen.findByRole('button', { name: 'Retrying…' })).toBeDisabled()
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2)

    retry.resolve({ updated: 1 })
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2)
  })
})

describe('status-sync time shared between pages', () => {
  it('the dashboard shows the last success recorded on the documents page', async () => {
    api.syncDocumentStatus.mockResolvedValueOnce({ updated: 0 })
    const docs = renderPage(<DocumentsPage />)
    await screen.findByText('claim-001.pdf')
    const recorded = Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))
    expect(recorded).toBeGreaterThan(0)
    docs.unmount()

    api.syncDocumentStatus.mockRejectedValueOnce(SYNC_DOWN)
    renderPage(<PhysicianDashboard />)

    const notice = await screen.findByRole('alert')
    expect(notice.querySelector('time')).toHaveAttribute(
      'dateTime',
      new Date(recorded).toISOString(),
    )
  })

  // A sync can outlive its page. Both cases below leave the documents page
  // while its sync is still running, so that sync settles while the dashboard
  // is the page on screen.
  it('a sync that succeeds after its page has gone updates the notice already showing', async () => {
    const docsSync = deferred()
    api.syncDocumentStatus
      .mockReturnValueOnce(docsSync.promise)
      .mockRejectedValueOnce(SYNC_DOWN)
    const docs = renderPage(<DocumentsPage />)
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(1)
    docs.unmount()

    renderPage(<PhysicianDashboard />)
    const notice = await screen.findByRole('alert')
    expect(notice).toHaveTextContent(/No successful sync recorded yet/i)

    docsSync.resolve({ updated: 1 })

    await waitFor(() => expect(notice.querySelector('time')).not.toBeNull())
    const recorded = Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))
    expect(recorded).toBeGreaterThan(0)
    expect(notice.querySelector('time')).toHaveAttribute(
      'dateTime',
      new Date(recorded).toISOString(),
    )
    // The dashboard's own sync still failed, so its warning stays up.
    expect(notice).toHaveTextContent(/could not be refreshed and may be out of date/i)
    expect(notice).not.toHaveTextContent(/No successful sync recorded/i)
  })

  it('a success that lands while the next page is still syncing is the time it shows when its own sync fails', async () => {
    const docsSync = deferred()
    const dashboardSync = deferred()
    api.syncDocumentStatus
      .mockReturnValueOnce(docsSync.promise)
      .mockReturnValueOnce(dashboardSync.promise)
    const docs = renderPage(<DocumentsPage />)
    docs.unmount()
    renderPage(<PhysicianDashboard />)
    expect(api.syncDocumentStatus).toHaveBeenCalledTimes(2)

    docsSync.resolve({ updated: 1 })
    await waitFor(() =>
      expect(Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))).toBeGreaterThan(0),
    )
    const recorded = Number(window.sessionStorage.getItem(LAST_SUCCESS_KEY))
    dashboardSync.reject(SYNC_DOWN)

    const notice = await screen.findByRole('alert')
    expect(notice).not.toHaveTextContent(/No successful sync recorded/i)
    expect(notice.querySelector('time')).toHaveAttribute(
      'dateTime',
      new Date(recorded).toISOString(),
    )
  })
})
