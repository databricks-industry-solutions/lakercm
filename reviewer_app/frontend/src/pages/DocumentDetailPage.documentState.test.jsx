import { StrictMode, useLayoutEffect } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'
import DocumentDetailPage from './DocumentDetailPage'

// The detail page is not remounted between documents (its route has no
// key, App.jsx), but every move swaps its children for the loading spinner, so
// they remount while the page's own state stays (F1). Per-document state that
// lives in the page must therefore be reset on the change itself: B must not
// inherit A's image error or image size, A's locked or hovered field and box,
// or the verdict and note the reviewer approved from the assistant on A.
//
// The I, S, H, P and N cases are what B must not inherit, on the four ways to
// move (the Next button, j, a knowledge-graph link, browser Back). The C cases
// are controls: B's own image failure and Retry, B's own lock, a verdict and a
// note approved on B, A's state kept across unrelated re-renders, StrictMode.
// F1 pins the remount that makes ReviewPanel and ReviewNotes re-apply a prop.
// P3 and P4 press keys at the commit that carries B's id, before any passive
// effect has run (KeysAtCommit below): the reset effect alone is too late there.
// L1 navigates natively, outside act(), with React's real scheduler, and has B's
// load applied in a render of its own before B's reset (see the L1 block).
//
// The real page renders with the real ExtractedDataPanel, ReviewPanel (with its
// draft autosave) and ReviewNotes. The API, BoundingBoxLayer, ConnectionLine,
// the knowledge graph and the assistant pane are stubbed.

vi.mock('../api/lakeRcmApi', () => ({
  getDocument: vi.fn(),
  getExtractionComparisons: vi.fn(),
  syncDocumentStatus: vi.fn(),
  listDocuments: vi.fn(),
  submitExtractionReview: vi.fn(),
  getExtractionReview: vi.fn(),
  getDocumentHoldReasons: vi.fn(),
  getDocumentRemediation: vi.fn(),
  getReviewDraft: vi.fn(),
  saveReviewDraft: vi.fn(),
  discardReviewDraft: vi.fn(),
  beaconReviewDraft: vi.fn(),
  getDocumentNotes: vi.fn(),
  saveDocumentNotes: vi.fn(),
}))

// `slow.unmountMs` > 0 makes the box layer's passive cleanup busy-wait that long
// when it unmounts (L1 below): a slow unmount of the document being left.
const slow = vi.hoisted(() => ({ unmountMs: 0 }))
vi.mock('../components/BoundingBoxLayer', async () => {
  const { useEffect } = await import('react')
  return {
    default: function BoundingBoxLayerStub({
      boxes,
      imageWidth,
      imageHeight,
      highlightIndices,
      hoveredBboxIdx,
      selectedBboxIdx,
      onBboxHover,
    }) {
      useEffect(
        () => () => {
          const until = Date.now() + slow.unmountMs
          while (Date.now() < until) {
            // busy-wait: a slow unmount
          }
        },
        [],
      )
      return (
        <div
          data-testid="bbox-layer"
          data-w={String(imageWidth)}
          data-h={String(imageHeight)}
          data-selected={selectedBboxIdx == null ? '' : String(selectedBboxIdx)}
          data-hovered={hoveredBboxIdx == null ? '' : String(hoveredBboxIdx)}
          data-highlight={highlightIndices ? [...highlightIndices].sort().join(',') : ''}
        >
          {boxes.map((b, i) => (
            <span key={i} data-testid={`box-${b.text}`} onMouseEnter={() => onBboxHover(i)}>
              {b.text}
            </span>
          ))}
        </div>
      )
    },
  }
})
vi.mock('../components/ConnectionLine', () => ({
  default: ({ visible, fromKey, imageWidth }) => (
    <div
      data-testid="connection"
      data-visible={String(visible)}
      data-from={fromKey ?? ''}
      data-w={String(imageWidth)}
    />
  ),
}))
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
// The assistant's two approve-first cards, reduced to buttons that call the
// page's real handlers, with text naming the document they were proposed on.
vi.mock('../components/ReviewerAssistant/ReviewerAssistantPane', () => ({
  default: ({ documentId, onApplyVerdict, onNoteAppended }) => (
    <div>
      <button
        type="button"
        onClick={() =>
          onApplyVerdict({
            verdict: 'incorrect',
            reasoning: `Reasoning written for ${documentId}`,
          })
        }
      >
        assistant-verdict
      </button>
      <button type="button" onClick={() => onNoteAppended(`Note written for ${documentId}`)}>
        assistant-note
      </button>
    </div>
  ),
}))

const api = await import('../api/lakeRcmApi')

const DOCS = {
  'doc-A': { id: 'doc-A', document_name: 'claim-a.pdf', processing_status: 'processed' },
  'doc-B': { id: 'doc-B', document_name: 'claim-b.pdf', processing_status: 'processed' },
}
const TAG = { 'doc-A': 'A', 'doc-B': 'B' }
const FIELDS = ['member_id', 'claim_number', 'payer_name']
const VALUES = ['MEMBER', 'CLAIM', 'PAYER']

// Positional keys: id:0 MEMBER-x, id:1 CLAIM-x, id:2 PAYER-x, each attributed
// (by substring) to the element at the same index.
let fieldCount
const comparison = (id) => {
  const tag = TAG[id]
  const n = fieldCount[id]
  return {
    items: [
      {
        label: `label-${tag}`,
        identifiers: FIELDS.slice(0, n).map((name, i) => ({
          name,
          value: `${VALUES[i]}-${tag}`,
        })),
        elements: VALUES.slice(0, n).map((v, i) => ({
          page_number: 1,
          element_type: 'text',
          text_content: `${v}-${tag}`,
          bounding_box: { x: 10, y: 10 + 40 * i, width: 100, height: 20 },
        })),
      },
    ],
  }
}

// Armed with keyboard events, KeysAtCommit dispatches them from a layout effect
// on the next route change: after the DOM holds the commit that carries the new
// id, before the page's passive effects (its reset, its load, its keydown
// re-subscription) have run. A user's Enter queued behind a slow commit lands
// in this window. It records what was on screen when it pressed.
const atCommit = { keys: null, saw: [] }
let scrolled
beforeEach(() => {
  vi.clearAllMocks()
  atCommit.keys = null
  atCommit.saw = []
  slow.unmountMs = 0
  window.sessionStorage.clear()
  window.localStorage.clear()
  vi.spyOn(console, 'error').mockImplementation(() => {})
  vi.spyOn(console, 'warn').mockImplementation(() => {})
  fieldCount = { 'doc-A': 3, 'doc-B': 3 }
  scrolled = []
  window.HTMLElement.prototype.scrollIntoView = function scrollIntoView() {
    scrolled.push(this.textContent)
  }
  api.getDocument.mockImplementation((id) => Promise.resolve({ document: DOCS[id] }))
  api.listDocuments.mockResolvedValue({ documents: [DOCS['doc-A'], DOCS['doc-B']] })
  api.syncDocumentStatus.mockResolvedValue({})
  api.getExtractionComparisons.mockImplementation((id) => Promise.resolve(comparison(id)))
  // Neither document has a submitted review (the GET 404s) or a draft.
  api.getExtractionReview.mockRejectedValue(new Error('404'))
  api.submitExtractionReview.mockResolvedValue({})
  api.getDocumentHoldReasons.mockResolvedValue({ state: 'unknown', reasons: [] })
  api.getDocumentRemediation.mockResolvedValue({ findings: [] })
  api.getReviewDraft.mockResolvedValue({ exists: false })
  api.saveReviewDraft.mockResolvedValue({ exists: true })
  api.discardReviewDraft.mockResolvedValue({ deleted: true })
  api.beaconReviewDraft.mockReturnValue(true)
  api.getDocumentNotes.mockImplementation((id) =>
    Promise.resolve({ note_text: id === 'doc-B' ? 'B existing notes' : '' })
  )
  api.saveDocumentNotes.mockResolvedValue({})
})

const settle = async () => {
  for (let i = 0; i < 10; i += 1) {
    await act(async () => {})
  }
}
const wait = async (ms) => {
  await act(() => new Promise((r) => setTimeout(r, ms)))
  await settle()
}

const nav = { current: null }
function CaptureNavigate() {
  nav.current = useNavigate()
  return null
}

function KeysAtCommit() {
  const { pathname } = useLocation()
  useLayoutEffect(() => {
    if (!atCommit.keys) return
    const keys = atCommit.keys
    atCommit.keys = null
    const btn = window.document.querySelector('.review-submit-btn')
    atCommit.saw.push({
      pathname,
      submitEnabled: btn != null && !btn.disabled,
      verdict:
        window.document.querySelector('input[type="radio"][name="verdict"]:checked')?.value ??
        null,
    })
    for (const init of keys) {
      window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, ...init }))
    }
  }, [pathname])
  return null
}

const renderAt = async (id = 'doc-A', strict = false) => {
  const tree = (
    <MemoryRouter initialEntries={[`/review/documents/${id}`]}>
      <CaptureNavigate />
      <KeysAtCommit />
      <Routes>
        <Route path="/review" element={<div>queue-page</div>} />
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

const q = (sel) => window.document.querySelector(sel)
const qa = (sel) => [...window.document.querySelectorAll(sel)]
const title = () => q('.detail-title')?.textContent
const img = () => q('img.detail-image')
const imageErrorShown = () => q('.detail-image-error') != null
const row = (text) => qa('.ls-field-row').find((r) => r.textContent.includes(text))
const locked = () => qa('.ls-field-row.is-locked').map((r) => r.querySelector('.ls-field-value').textContent)
const hovered = () => qa('.ls-field-row.is-hovered').map((r) => r.querySelector('.ls-field-value').textContent)
const sourceMatch = () => qa('.ls-field-row.is-source-match').map((r) => r.querySelector('.ls-field-value').textContent)
const layer = () => screen.queryByTestId('bbox-layer')
const connection = () => screen.getByTestId('connection')
const checkedVerdict = () => q('input[type="radio"][name="verdict"]:checked')?.value ?? null
const reasoning = () => q('.review-reasoning')?.value ?? null
const submitBtn = () => q('.review-submit-btn')
const notesText = () => q('.rn-textarea')?.value ?? null

const imageFails = async () => {
  await act(async () => fireEvent.error(img()))
  await settle()
}
const imageLoads = async (w, h) => {
  const el = img()
  Object.defineProperty(el, 'naturalWidth', { value: w, configurable: true })
  Object.defineProperty(el, 'naturalHeight', { value: h, configurable: true })
  await act(async () => fireEvent.load(el))
  await settle()
}
const press = async (key) => {
  await act(async () => fireEvent.keyDown(window, { key }))
  await settle()
}
const click = async (el) => {
  await act(async () => fireEvent.click(el))
  await settle()
}
const openAssistant = () => click(screen.getByTitle('Open in-document assistant'))

// The four ways to move on the same page instance. Each forward path starts
// on A and lands on B. Back starts on B (reached from A) and lands on A.
const PATHS = {
  'next button': { to: 'doc-B', go: () => fireEvent.click(screen.getByLabelText('Next document')) },
  'j key': { to: 'doc-B', go: () => fireEvent.keyDown(window, { key: 'j' }) },
  'knowledge graph link': { to: 'doc-B', go: () => fireEvent.click(screen.getByText('kg-open-B')) },
  back: { to: 'doc-A', go: () => nav.current(-1) },
}
const start = async (path, strict = false) => {
  await renderAt('doc-A', strict)
  if (path === 'back') {
    await move('next button')
    expect(title()).toBe('claim-b.pdf')
  }
}
const move = async (path) => {
  await act(async () => PATHS[path].go())
  await settle()
}
const NAME = { 'doc-A': 'claim-a.pdf', 'doc-B': 'claim-b.pdf' }
const tagOf = (id) => TAG[id]
const hereOf = (path) => (PATHS[path].to === 'doc-B' ? 'doc-A' : 'doc-B')

describe('DocumentDetailPage: per-document state on a document change', () => {
  it.each(Object.keys(PATHS))(
    "I1 (%s): after the last document's image failed, this one requests its own",
    async (path) => {
      await start(path)
      await imageFails()
      expect(imageErrorShown()).toBe(true)
      await move(path)
      const to = PATHS[path].to
      expect(title()).toBe(NAME[to])
      expect(imageErrorShown()).toBe(false)
      expect(img()?.getAttribute('src')).toBe(`/api/documents/${to}/image`)
    },
  )

  it("I2: B's boxes are not scaled by A's image size before B's image loads", async () => {
    await renderAt('doc-A')
    await imageLoads(1000, 2000)
    expect(layer().dataset.w).toBe('1000')
    await move('j key')
    expect(title()).toBe('claim-b.pdf')
    expect(layer()).not.toBeNull()
    expect(layer().dataset.w).toBe('0')
    expect(layer().dataset.h).toBe('0')
    expect(connection().dataset.w).toBe('0')
    await imageLoads(500, 700)
    expect(layer().dataset.w).toBe('500')
  })

  it.each(Object.keys(PATHS))(
    "S1 (%s): A's locked field and box are not locked on B",
    async (path) => {
      await start(path)
      const here = hereOf(path)
      await click(row(`CLAIM-${tagOf(here)}`))
      expect(locked()).toEqual([`CLAIM-${tagOf(here)}`])
      expect(layer().dataset.selected).toBe('1')
      await move(path)
      const to = PATHS[path].to
      expect(title()).toBe(NAME[to])
      expect(row(`CLAIM-${tagOf(to)}`)).toBeTruthy()
      expect(locked()).toEqual([])
      expect(q('.ls-inline-detail')).toBeNull()
      expect(layer().dataset.selected).toBe('')
      expect(layer().dataset.highlight).toBe('')
      expect(connection().dataset.visible).toBe('false')
    },
  )

  it("S2: on B, the first ArrowDown starts at B's first field, not after A's lock", async () => {
    await renderAt('doc-A')
    await click(row('CLAIM-A'))
    await move('j key')
    await press('ArrowDown')
    expect(locked()).toEqual(['MEMBER-B'])
  })

  it("S3: on B, the first Esc goes back to the queue (no invisible lock to clear)", async () => {
    fieldCount['doc-B'] = 1
    await renderAt('doc-A')
    await click(row('PAYER-A'))
    await move('j key')
    expect(locked()).toEqual([])
    await press('Escape')
    expect(screen.queryByText('queue-page')).not.toBeNull()
  })

  it("S4: B's row is not scrolled into view for A's lock", async () => {
    await renderAt('doc-A')
    await click(row('CLAIM-A'))
    scrolled = []
    await move('j key')
    expect(scrolled.filter((t) => t.includes('-B'))).toEqual([])
  })

  it("H1: a field hovered on A (pointer still, j pressed) is not hovered on B", async () => {
    await renderAt('doc-A')
    await act(async () => fireEvent.mouseEnter(row('CLAIM-A')))
    await settle()
    expect(hovered()).toEqual(['CLAIM-A'])
    await move('j key')
    expect(row('CLAIM-B')).toBeTruthy()
    expect(hovered()).toEqual([])
    expect(layer().dataset.highlight).toBe('')
  })

  it("H2: a box hovered on A (pointer still, j pressed) is not hovered on B", async () => {
    await renderAt('doc-A')
    await act(async () => fireEvent.mouseEnter(screen.getByTestId('box-CLAIM-A')))
    await settle()
    expect(layer().dataset.hovered).toBe('1')
    expect(sourceMatch()).toEqual(['CLAIM-A'])
    await move('j key')
    expect(row('CLAIM-B')).toBeTruthy()
    expect(layer().dataset.hovered).toBe('')
    expect(sourceMatch()).toEqual([])
  })

  it("P1: the assistant's verdict approved on A does not fill B's form, and Enter submits nothing for B", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await click(screen.getByText('assistant-verdict'))
    expect(checkedVerdict()).toBe('incorrect')
    expect(reasoning()).toBe('Reasoning written for doc-A')
    await move('j key')
    expect(title()).toBe('claim-b.pdf')
    expect(row('CLAIM-B')).toBeTruthy()
    expect(checkedVerdict()).toBeNull()
    // No verdict, so the reasoning box is not rendered at all.
    expect(reasoning()).toBeNull()
    expect(submitBtn().disabled).toBe(true)
    await press('Enter')
    expect(api.submitExtractionReview.mock.calls.filter(([id]) => id === 'doc-B')).toEqual([])
  })

  it("P2: approve the assistant's verdict, submit it on A, move on: B's form starts empty", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await click(screen.getByText('assistant-verdict'))
    await click(submitBtn())
    expect(api.submitExtractionReview).toHaveBeenCalledWith('doc-A', expect.objectContaining({ verdict: 'incorrect' }))
    await move('next button')
    expect(title()).toBe('claim-b.pdf')
    expect(checkedVerdict()).toBeNull()
    expect(reasoning()).toBeNull()
    expect(submitBtn().disabled).toBe(true)
  })

  const SUBMIT_KEYS = [{ key: 'Enter' }, { key: 'Enter', metaKey: true }, { key: 'Enter', ctrlKey: true }]
  const p3 = async (path, strict) => {
    await start(path, strict)
    const here = hereOf(path)
    const to = PATHS[path].to
    await openAssistant()
    await click(screen.getByText('assistant-verdict'))
    expect(reasoning()).toBe(`Reasoning written for ${here}`)
    expect(submitBtn().disabled).toBe(false)
    atCommit.keys = SUBMIT_KEYS
    await move(path)
    expect(atCommit.saw).toHaveLength(1)
    expect(api.submitExtractionReview.mock.calls).toEqual([])
    expect(atCommit.saw[0]).toEqual({
      pathname: `/review/documents/${to}`,
      submitEnabled: false,
      verdict: null,
    })
    expect(title()).toBe(NAME[to])
    expect(checkedVerdict()).toBeNull()
    expect(submitBtn().disabled).toBe(true)
  }

  it.each(Object.keys(PATHS))(
    "P3 (%s): Enter and Cmd/Ctrl+Enter pressed as the new id commits submit nothing",
    (path) => p3(path, false),
  )

  it('P3 (j key, StrictMode): Enter and Cmd/Ctrl+Enter pressed as the new id commits submit nothing', () =>
    p3('j key', true))

  it("P4: a verdict and reasoning typed on A are not submitted for B by an Enter at B's first commit", async () => {
    await renderAt('doc-A')
    await press('3')
    expect(checkedVerdict()).toBe('incorrect')
    await act(async () =>
      fireEvent.change(q('.review-reasoning'), { target: { value: 'Typed on A' } }),
    )
    await settle()
    expect(submitBtn().disabled).toBe(false)
    atCommit.keys = [{ key: 'Enter' }]
    await move('j key')
    expect(atCommit.saw).toHaveLength(1)
    expect(api.submitExtractionReview.mock.calls).toEqual([])
    expect(atCommit.saw[0].submitEnabled).toBe(false)
    expect(title()).toBe('claim-b.pdf')
    expect(reasoning()).toBeNull()
  })

  it("N1: the assistant's note approved on A is not written into B's notes", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await click(screen.getByText('assistant-note'))
    expect(notesText()).toBe('Note written for doc-A')
    await wait(1300)
    expect(api.saveDocumentNotes).toHaveBeenCalledWith('doc-A', 'Note written for doc-A')
    await move('j key')
    expect(title()).toBe('claim-b.pdf')
    await wait(1300)
    expect(api.saveDocumentNotes.mock.calls.filter(([id]) => id === 'doc-B')).toEqual([])
    expect(notesText()).toBe('B existing notes')
  })

  it("C1: B's own image failure shows, and its Retry requests B's image again", async () => {
    await renderAt('doc-A')
    await move('j key')
    await imageFails()
    expect(imageErrorShown()).toBe(true)
    await click(q('.btn-retry-image'))
    expect(imageErrorShown()).toBe(false)
    expect(img().getAttribute('src')).toBe('/api/documents/doc-B/image')
  })

  it("C2: on B, B's own lock works and ArrowDown moves from it", async () => {
    await renderAt('doc-A')
    await move('j key')
    await click(row('CLAIM-B'))
    expect(locked()).toEqual(['CLAIM-B'])
    expect(connection().dataset.visible).toBe('true')
    await press('ArrowDown')
    expect(locked()).toEqual(['PAYER-B'])
  })

  it("C3: on B, the assistant's verdict approved on B fills B's form", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await move('j key')
    await click(screen.getByText('assistant-verdict'))
    expect(checkedVerdict()).toBe('incorrect')
    expect(reasoning()).toBe('Reasoning written for doc-B')
  })

  it("C4: on B, the assistant's note approved on B is appended to B's notes once", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await move('j key')
    expect(notesText()).toBe('B existing notes')
    await click(screen.getByText('assistant-note'))
    await wait(1300)
    expect(api.saveDocumentNotes.mock.calls).toEqual([
      ['doc-B', 'B existing notes\nNote written for doc-B'],
    ])
  })

  it("C5: on A, the lock, the image error and the proposal survive unrelated re-renders", async () => {
    await renderAt('doc-A')
    await openAssistant()
    await click(screen.getByText('assistant-verdict'))
    await click(row('CLAIM-A'))
    await imageFails()
    await press('+')
    await click(screen.getByText('Annotations'))
    await click(screen.getByText('Annotations'))
    expect(locked()).toEqual(['CLAIM-A'])
    expect(imageErrorShown()).toBe(true)
    expect(checkedVerdict()).toBe('incorrect')
  })

  it('C6: under StrictMode, a lock works on A and is gone on B', async () => {
    await renderAt('doc-A', true)
    await click(row('CLAIM-A'))
    expect(locked()).toEqual(['CLAIM-A'])
    await move('j key')
    expect(row('CLAIM-B')).toBeTruthy()
    expect(locked()).toEqual([])
    expect(img().getAttribute('src')).toBe('/api/documents/doc-B/image')
  })

  it('F1 (fact): the review form, the notes and the image remount on a document change', async () => {
    await renderAt('doc-A')
    const form = q('.review-section')
    const notes = q('.rn-panel')
    const image = img()
    expect(form && notes && image).toBeTruthy()
    await move('j key')
    expect(title()).toBe('claim-b.pdf')
    expect(form.isConnected).toBe(false)
    expect(notes.isConnected).toBe(false)
    expect(image.isConnected).toBe(false)
    expect(q('.review-section')).not.toBeNull()
  })

  // B's load and B's reset are separate batches of updates,
  // and React can apply the load's batch in a render of its own. If the id
  // checks pass in that render, B's tree mounts on A's proposal and note, and
  // B's form and notes keep them after the reset lands. Two things set up that
  // order here, without act(), on React's real scheduler:
  // - A slow unmount (the box layer's cleanup busy-waits 15 ms), so the passive
  //   flush that runs the reset outlasts the scheduler's 5 ms slice and it
  //   yields before rendering the reset's batch.
  // - B's fast load answered at a key event's priority. React takes the
  //   priority of an update made outside its own handlers (a promise callback)
  //   from `window.event`. In a browser that names the event being dispatched,
  //   and microtasks run between its listeners, so a load settling there gets
  //   the event's priority, above the reset's (React runs effects at default
  //   priority). jsdom's `window.event` doesn't follow dispatches like that (it
  //   keeps the last click), so the case sets it for B's load itself rather
  //   than lean on that.
  describe("L1: B's load applied before B's reset (native navigation)", () => {
    const NATIVE = {
      'next button': () => screen.getByLabelText('Next document').click(),
      'j key': () => window.dispatchEvent(new KeyboardEvent('keydown', { key: 'j', bubbles: true })),
      'knowledge graph link': () => screen.getByText('kg-open-B').click(),
      back: () => nav.current(-1),
    }
    const key = (k) => window.dispatchEvent(new KeyboardEvent('keydown', { key: k, bubbles: true }))
    const realWait = (ms) => new Promise((r) => setTimeout(r, ms))
    const outsideAct = async (fn) => {
      const prev = globalThis.IS_REACT_ACT_ENVIRONMENT
      globalThis.IS_REACT_ACT_ENVIRONMENT = false
      try {
        await fn()
      } finally {
        globalThis.IS_REACT_ACT_ENVIRONMENT = prev
      }
    }
    const loadAnsweredDuringKeyEvent = (id) => {
      api.getDocument.mockImplementation((asked) => {
        if (asked === id) {
          const ev = new KeyboardEvent('keydown', { key: 'Shift' })
          Object.defineProperty(window, 'event', { configurable: true, get: () => ev })
          setTimeout(() => {
            delete window.event
          }, 0)
        }
        return Promise.resolve({ document: DOCS[asked] })
      })
    }

    it.each(Object.keys(NATIVE))(
      "L1 (%s): B's settled form is empty, Enter submits nothing, B's own verdict submits B's, and A's note is not autosaved to B",
      async (path) => {
        await start(path)
        const here = hereOf(path)
        const to = PATHS[path].to
        await openAssistant()
        await click(screen.getByText('assistant-verdict'))
        await click(screen.getByText('assistant-note'))
        expect(reasoning()).toBe(`Reasoning written for ${here}`)
        loadAnsweredDuringKeyEvent(to)
        slow.unmountMs = 15
        try {
          await outsideAct(async () => {
            NATIVE[path]()
            await realWait(300)
          })
        } finally {
          slow.unmountMs = 0
        }
        expect(title()).toBe(NAME[to])
        expect(checkedVerdict()).toBeNull()
        expect(reasoning()).toBeNull()
        await outsideAct(async () => {
          key('Enter')
          await realWait(50)
        })
        expect(api.submitExtractionReview.mock.calls).toEqual([])
        await outsideAct(async () => {
          key('1')
          await realWait(50)
          key('Enter')
          await realWait(50)
        })
        expect(api.submitExtractionReview.mock.calls).toEqual([
          [to, { verdict: 'correct', reasoning: null, corrections: null }],
        ])
        // B's notes: its own text, and A's approved note never autosaved to B.
        await outsideAct(() => realWait(1400))
        expect(notesText()).toBe(to === 'doc-B' ? 'B existing notes' : '')
        expect(api.saveDocumentNotes.mock.calls.filter(([id]) => id === to)).toEqual([])
      },
      15000,
    )
  })
})
