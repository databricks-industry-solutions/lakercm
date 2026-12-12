import { StrictMode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useNavigate } from 'react-router'
import DocumentDetailPage from './DocumentDetailPage'

// The detail page is not remounted between documents (its route has no
// key, App.jsx), so document A's comparisons request can settle after the
// reviewer has moved to document B on the same page instance. B must show only
// its own rows, boxes, error and loading state, and nothing of A's record.
//
// The R cases are the races (and R5 the move with no race at all). The C cases
// are controls: a plain load, B's own failure and Retry, StrictMode, and C4,
// which pins the kept instance the fix relies on (the assistant stays open).
//
// The real page renders with the real ExtractedDataPanel and AgentVerification.
// Each comparisons request gets its own deferred promise, so the test decides
// when, and in which order, they settle.

vi.mock('../api/lakeRcmApi', () => ({
  getDocument: vi.fn(),
  getExtractionComparisons: vi.fn(),
  syncDocumentStatus: vi.fn(),
  listDocuments: vi.fn(),
  submitExtractionReview: vi.fn(),
  getExtractionReview: vi.fn(),
}))

// Children that fetch on their own are stubbed. ReviewPanel reports the
// hasRecord the page hands it; BoundingBoxLayer reports the boxes it was given;
// the knowledge graph stub is a link to doc-B through the page's real
// onOpenDocument (handleOpenSiblingDocument).
vi.mock('../components/ExtractionComparison', async (importOriginal) => {
  const actual = await importOriginal()
  return {
    ...actual,
    ReviewPanel: ({ documentId, hasRecord }) => (
      <div
        data-testid="review-panel"
        data-doc={documentId}
        data-has-record={String(hasRecord)}
      />
    ),
  }
})
vi.mock('../components/BoundingBoxLayer', () => ({
  default: ({ boxes }) => (
    <div data-testid="bbox-layer">{boxes.map((b) => b.text).join('|')}</div>
  ),
}))
vi.mock('../components/ConnectionLine', () => ({ default: () => null }))
vi.mock('../components/ReviewNotes', () => ({ default: () => null }))
vi.mock('../components/ReviewSideTabs', () => ({
  default: ({ tabs }) => (
    <div>
      {tabs.map((t) => (
        <div key={t.id}>{t.node}</div>
      ))}
    </div>
  ),
}))
vi.mock('../components/KnowledgeGraphPanel', () => ({
  default: ({ onOpenDocument }) => (
    <button
      type="button"
      onClick={() => onOpenDocument({ id: 'doc-B', name: 'claim-b.pdf' })}
    >
      kg-open-B
    </button>
  ),
}))
vi.mock('../components/ReviewerAssistant/ReviewerAssistantPane', () => ({
  default: () => null,
}))

const api = await import('../api/lakeRcmApi')

const DOCS = {
  'doc-A': { id: 'doc-A', document_name: 'claim-a.pdf', processing_status: 'processed' },
  'doc-B': { id: 'doc-B', document_name: 'claim-b.pdf', processing_status: 'processed' },
}

const comparison = (tag) => ({
  items: [
    {
      label: `label-${tag}`,
      identifiers: [{ name: 'member_id', value: `MEMBER-${tag}` }],
      elements: [
        {
          page_number: 1,
          element_type: 'text',
          text_content: `box-${tag}`,
          bounding_box: { x: 1, y: 2, width: 3, height: 4 },
        },
      ],
    },
  ],
})

const deferred = () => {
  let resolve
  let reject
  const promise = new Promise((res, rej) => {
    resolve = res
    reject = rej
  })
  return { promise, resolve, reject }
}

// One deferred per comparisons request, in call order.
let calls

beforeEach(() => {
  window.sessionStorage.clear()
  window.localStorage.clear()
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  calls = []
  api.getDocument.mockImplementation((id) => Promise.resolve({ document: DOCS[id] }))
  api.listDocuments.mockResolvedValue({ documents: [DOCS['doc-A'], DOCS['doc-B']] })
  api.syncDocumentStatus.mockResolvedValue({})
  api.getExtractionComparisons.mockImplementation((id) => {
    const d = deferred()
    calls.push({ id, ...d })
    return d.promise
  })
})

const settle = async () => {
  for (let i = 0; i < 10; i += 1) {
    await act(async () => {})
  }
}

const nav = { current: null }
function CaptureNavigate() {
  nav.current = useNavigate()
  return null
}

const renderAt = async (id = 'doc-A', strict = false) => {
  const tree = (
    <MemoryRouter initialEntries={[`/review/documents/${id}`]}>
      <CaptureNavigate />
      <Routes>
        <Route
          path="/review/documents/:documentId"
          element={<DocumentDetailPage currentUser={null} />}
        />
      </Routes>
    </MemoryRouter>
  )
  const view = render(strict ? <StrictMode>{tree}</StrictMode> : tree)
  await settle()
  return view
}

const panelText = () =>
  window.document.querySelector('.detail-data-panel')?.textContent ?? ''
const bboxText = () => screen.queryByTestId('bbox-layer')?.textContent ?? null
const hasRecord = () => screen.queryByTestId('review-panel')?.dataset.hasRecord
const title = () => window.document.querySelector('.detail-title')?.textContent

const resolve = async (i, tag) => {
  await act(async () => calls[i].resolve(comparison(tag)))
  await settle()
}
const reject = async (i, message) => {
  await act(async () => calls[i].reject(new Error(message)))
  await settle()
}

// The ways a reviewer moves from A to B without leaving the page.
const PATHS = {
  'next button': () => fireEvent.click(screen.getByLabelText('Next document')),
  'j key': () => fireEvent.keyDown(window, { key: 'j' }),
  'knowledge graph link': () => fireEvent.click(screen.getByText('kg-open-B')),
}

const go = async (path) => {
  await act(async () => PATHS[path]())
  await settle()
}

describe('DocumentDetailPage: comparisons for a document the reviewer has left', () => {
  it.each(Object.keys(PATHS))(
    'R1 (%s): A resolves after B has loaded; B keeps its own rows',
    async (path) => {
      await renderAt('doc-A')
      expect(calls.map((c) => c.id)).toEqual(['doc-A'])
      await go(path)
      expect(title()).toBe('claim-b.pdf')
      expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-B'])
      await resolve(1, 'B')
      await resolve(0, 'A')
      expect(panelText()).toContain('MEMBER-B')
      expect(panelText()).not.toContain('MEMBER-A')
      expect(bboxText()).toBe('box-B')
    },
  )

  it("R1 (back button): B resolves after Back to A; A keeps its own rows", async () => {
    await renderAt('doc-A')
    await resolve(0, 'A')
    await go('next button')
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-B'])
    await act(async () => nav.current(-1))
    await settle()
    expect(title()).toBe('claim-a.pdf')
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-B', 'doc-A'])
    await resolve(2, 'A')
    await resolve(1, 'B')
    expect(panelText()).toContain('MEMBER-A')
    expect(panelText()).not.toContain('MEMBER-B')
    expect(bboxText()).toBe('box-A')
  })

  it('R2: A resolves while B is still loading; B shows its own loading state', async () => {
    await renderAt('doc-A')
    await go('next button')
    await resolve(0, 'A')
    expect(panelText()).toContain('Loading extraction data')
    expect(panelText()).not.toContain('MEMBER-A')
    expect(bboxText()).toBeNull()
    expect(hasRecord()).toBe('false')
    await resolve(1, 'B')
    expect(panelText()).toContain('MEMBER-B')
  })

  it('R3: A fails after B has loaded; B shows its rows, not the error', async () => {
    await renderAt('doc-A')
    await go('next button')
    await resolve(1, 'B')
    await reject(0, 'A boom')
    expect(panelText()).not.toContain('Unable to load extractions')
    expect(panelText()).not.toContain('A boom')
    expect(panelText()).toContain('MEMBER-B')
  })

  it("R4: A fails while B is still loading; B shows its own loading state", async () => {
    await renderAt('doc-A')
    await go('next button')
    await reject(0, 'A boom')
    expect(panelText()).not.toContain('A boom')
    expect(panelText()).toContain('Loading extraction data')
  })

  it("R5: no race; while B loads, nothing of A's record is on B", async () => {
    await renderAt('doc-A')
    await resolve(0, 'A')
    expect(bboxText()).toBe('box-A')
    expect(hasRecord()).toBe('true')
    await go('next button')
    expect(title()).toBe('claim-b.pdf')
    expect(panelText()).toContain('Loading extraction data')
    expect(bboxText()).toBeNull()
    expect(hasRecord()).toBe('false')
  })

  it("R6: A's Retry resolves after the move to B; B keeps its own rows", async () => {
    await renderAt('doc-A')
    await reject(0, 'A first failure')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await settle()
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-A'])
    await go('next button')
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-A', 'doc-B'])
    await resolve(2, 'B')
    await resolve(1, 'A')
    expect(panelText()).toContain('MEMBER-B')
    expect(panelText()).not.toContain('MEMBER-A')
  })

  it('C1: a plain load shows the document its own rows', async () => {
    await renderAt('doc-A')
    await resolve(0, 'A')
    expect(panelText()).toContain('MEMBER-A')
    expect(bboxText()).toBe('box-A')
    expect(hasRecord()).toBe('true')
  })

  it("C2: B's own failure shows with Retry, and Retry loads B", async () => {
    await renderAt('doc-A')
    await resolve(0, 'A')
    await go('next button')
    await reject(1, 'B boom')
    expect(panelText()).toContain('Unable to load extractions')
    expect(panelText()).toContain('B boom')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await settle()
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-B', 'doc-B'])
    await resolve(2, 'B')
    expect(panelText()).toContain('MEMBER-B')
    expect(panelText()).not.toContain('B boom')
  })

  it('C3: under StrictMode the page still loads its rows', async () => {
    await renderAt('doc-A', true)
    expect(calls.map((c) => c.id)).toEqual(['doc-A', 'doc-A'])
    await resolve(0, 'A')
    await resolve(1, 'A')
    expect(panelText()).toContain('MEMBER-A')
    expect(panelText()).not.toContain('Loading extraction data')
  })

  it.each(Object.keys(PATHS))(
    'C4 (%s): the move keeps the same page instance (the assistant stays open)',
    async (path) => {
      await renderAt('doc-A')
      const assistant = () => screen.getByTitle(/assistant/i)
      fireEvent.click(assistant())
      expect(assistant().getAttribute('aria-pressed')).toBe('true')
      await go(path)
      expect(title()).toBe('claim-b.pdf')
      expect(assistant().getAttribute('aria-pressed')).toBe('true')
    },
  )
})
