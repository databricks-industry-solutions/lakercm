import { StrictMode } from 'react'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { act, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import ReviewNotes from './ReviewNotes'

// Autosave is the kind of feature that looks fine and loses work. The status text
// saying "Saved" proves nothing on its own — these assert the REQUEST went out,
// with the right body, and that the paths which can drop keystrokes do not.

vi.mock('../api/lakeRcmApi', () => ({
  getDocumentNotes: vi.fn(),
  saveDocumentNotes: vi.fn(),
}))

const { getDocumentNotes, saveDocumentNotes } = await import('../api/lakeRcmApi')

beforeEach(() => {
  getDocumentNotes.mockResolvedValue({ note_text: '' })
  saveDocumentNotes.mockResolvedValue({ note_text: '' })
})

const lastSaved = () =>
  saveDocumentNotes.mock.calls[saveDocumentNotes.mock.calls.length - 1]

describe('ReviewNotes', () => {
  it('loads the existing note for the document', async () => {
    getDocumentNotes.mockResolvedValue({ note_text: 'Queried M17.11' })
    render(<ReviewNotes documentId="doc-1" />)

    await waitFor(() =>
      expect(screen.getByRole('textbox')).toHaveValue(
        'Queried M17.11'
      )
    )
    expect(getDocumentNotes).toHaveBeenCalledWith('doc-1')
  })

  it('autosaves what was typed, with the text', async () => {
    const user = userEvent.setup()
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'Checked p2')

    await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalled(), {
      timeout: 4000,
    })
    expect(lastSaved()).toEqual(['doc-1', 'Checked p2'])
    expect(await screen.findByText(/^Saved$/)).toBeInTheDocument()
  })

  it('debounces instead of saving on every keystroke', async () => {
    const user = userEvent.setup()
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'abcdefghij')

    await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalled(), {
      timeout: 4000,
    })
    // Ten keystrokes must not be ten writes to Lakebase.
    expect(saveDocumentNotes.mock.calls.length).toBeLessThan(4)
  })

  it('flushes a pending edit when the document changes', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'half a thought')
    // Switch documents while the debounce is still pending: this is the
    // verdict-then-next-document sequence, and it is where an autosaver loses the
    // reviewer's last sentence.
    rerender(<ReviewNotes documentId="doc-2" />)

    await waitFor(() =>
      expect(saveDocumentNotes).toHaveBeenCalledWith('doc-1', 'half a thought')
    )
  })

  it('reports a failed save instead of showing Saved', async () => {
    const user = userEvent.setup()
    saveDocumentNotes.mockRejectedValue(new Error('503'))
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'x')

    expect(await screen.findByText(/not saved/i, {}, { timeout: 4000 })).toBeInTheDocument()
    expect(screen.queryByText(/^Saved$/)).not.toBeInTheDocument()
  })

  it('renders markdown in preview rather than literal syntax', async () => {
    const user = userEvent.setup()
    getDocumentNotes.mockResolvedValue({ note_text: 'Queried **M17.11**' })
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() =>
      expect(screen.getByRole('textbox')).toHaveValue(
        'Queried **M17.11**'
      )
    )

    await user.click(screen.getByRole('button', { name: 'Preview' }))

    // Bold as an element, not asterisks on screen — the whole point of markdown.
    const strong = document.querySelector('.rn-preview strong')
    expect(strong).toHaveTextContent('M17.11')
    expect(document.querySelector('.rn-preview').textContent).not.toContain('**')
  })

  it('disables preview while there is nothing to render', async () => {
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    expect(screen.getByRole('button', { name: 'Preview' })).toBeDisabled()
  })

  it('a reload does not clobber an unsaved edit', async () => {
    const user = userEvent.setup()
    render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'local edit')

    // The focus listener exists because this note record has two editors (this
    // pane and the assistant notepad). Refetching must never overwrite what the
    // reviewer is mid-way through typing, or the mitigation causes the data loss
    // it was added to prevent.
    getDocumentNotes.mockResolvedValue({ note_text: 'text from the assistant' })
    window.dispatchEvent(new Event('focus'))

    await new Promise((r) => setTimeout(r, 50))
    expect(screen.getByRole('textbox')).toHaveValue('local edit')
  })

  it('merges an agent append on top of unsaved local edits', async () => {
    const user = userEvent.setup()
    const { rerender } = render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    await user.type(screen.getByRole('textbox'), 'checked p2')
    // The assistant appends WHILE there is an unsaved local edit. This is the
    // race the old design lost: the pane would GET the (stale) server text,
    // append, and POST — and the reviewer's own pending save would then overwrite
    // it, or vice versa. Applying it here, on the live buffer, has one writer.
    rerender(
      <ReviewNotes documentId="doc-1" appendRequest={{ id: 1, text: 'agent line' }} />
    )

    await waitFor(() =>
      expect(screen.getByRole('textbox')).toHaveValue('checked p2\nagent line')
    )
    await waitFor(() => expect(lastSaved()).toEqual(['doc-1', 'checked p2\nagent line']), {
      timeout: 4000,
    })
  })

  it('applies an append request only once', async () => {
    const { rerender } = render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    const req = { id: 7, text: 'one note' }
    rerender(<ReviewNotes documentId="doc-1" appendRequest={req} />)
    await waitFor(() => expect(screen.getByRole('textbox')).toHaveValue('one note'))
    // A parent state change re-renders with the same request; without the id
    // guard the note would double every time anything else on the page moved.
    rerender(<ReviewNotes documentId="doc-1" appendRequest={req} />)
    await new Promise((r) => setTimeout(r, 30))
    expect(screen.getByRole('textbox')).toHaveValue('one note')
  })

  it('appends to an empty note without a leading blank line', async () => {
    const { rerender } = render(<ReviewNotes documentId="doc-1" />)
    await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())

    rerender(
      <ReviewNotes documentId="doc-1" appendRequest={{ id: 2, text: 'first note' }} />
    )
    await waitFor(() =>
      expect(screen.getByRole('textbox')).toHaveValue('first note')
    )
  })

  it('does not fetch without a document', () => {
    render(<ReviewNotes documentId={null} />)
    expect(getDocumentNotes).not.toHaveBeenCalled()
  })

  // Once the debounce has fired and the edit is saved, nothing is pending: the
  // focus reload must run again, and leaving must not save the same text again.
  describe('once an edit has been saved', () => {
    const typeAndSave = async (user, text) => {
      await user.type(screen.getByRole('textbox'), text)
      await waitFor(() => expect(lastSaved()).toEqual(['doc-1', text]), { timeout: 4000 })
    }

    it('a focus reload shows the server text again', async () => {
      const user = userEvent.setup()
      render(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      await typeAndSave(user, 'checked p2')

      // The assistant notepad edits the same record while this pane is open.
      getDocumentNotes.mockResolvedValue({ note_text: 'checked p2\nfrom the notepad' })
      window.dispatchEvent(new Event('focus'))

      await waitFor(() =>
        expect(screen.getByRole('textbox')).toHaveValue('checked p2\nfrom the notepad')
      )
    })

    it("the next edit after a focus reload keeps the notepad's text", async () => {
      const user = userEvent.setup()
      render(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      await typeAndSave(user, 'checked p2')

      getDocumentNotes.mockResolvedValue({ note_text: 'checked p2\nfrom the notepad' })
      window.dispatchEvent(new Event('focus'))
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalledTimes(2))
      await new Promise((r) => setTimeout(r, 30))

      // The KNOWN HAZARD: this pane's next save must not overwrite the notepad.
      await user.type(screen.getByRole('textbox'), ' twice')
      await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalledTimes(2), { timeout: 4000 })
      expect(lastSaved()).toEqual(['doc-1', 'checked p2\nfrom the notepad twice'])
    })

    it('changing the document does not save it again', async () => {
      const user = userEvent.setup()
      const { rerender } = render(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      await typeAndSave(user, 'checked p2')

      rerender(<ReviewNotes documentId="doc-2" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalledWith('doc-2'))
      await new Promise((r) => setTimeout(r, 30))

      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'checked p2']])
    })

    it('unmounting does not save it again', async () => {
      // The detail page unmounts this pane on every move (its loading branch).
      const user = userEvent.setup()
      const { unmount } = render(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      await typeAndSave(user, 'checked p2')

      unmount()
      await new Promise((r) => setTimeout(r, 30))

      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'checked p2']])
    })

    it('a later edit is pending again: a focus reload keeps it, and leaving saves it', async () => {
      const user = userEvent.setup()
      const { unmount } = render(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      await typeAndSave(user, 'checked p2')

      await user.type(screen.getByRole('textbox'), ' and p3')
      getDocumentNotes.mockResolvedValue({ note_text: 'server text' })
      window.dispatchEvent(new Event('focus'))
      await new Promise((r) => setTimeout(r, 50))
      expect(screen.getByRole('textbox')).toHaveValue('checked p2 and p3')

      unmount()
      expect(lastSaved()).toEqual(['doc-1', 'checked p2 and p3'])
    })
  })

  // Unsaved means "not confirmed by the server", not "the debounce is pending":
  // after a failed save, or while a save is in flight, the buffer is still the
  // only copy. And a reload whose GET overlapped a save may carry text from
  // before it, so it must not land under the next edit.
  describe('unsaved text survives a failed save and stale reloads', () => {
    const deferred = () => {
      let resolve
      let reject
      const promise = new Promise((res, rej) => {
        resolve = res
        reject = rej
      })
      return { promise, resolve, reject }
    }
    const box = () => screen.getByRole('textbox')
    const focus = () => window.dispatchEvent(new Event('focus'))
    const pause = (ms) => new Promise((r) => setTimeout(r, ms))
    const mounted = async (ui) => {
      const view = render(ui)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalled())
      return view
    }
    const typeAndFail = async (user, text) => {
      saveDocumentNotes.mockRejectedValueOnce(new Error('503'))
      await user.type(box(), text)
      expect(await screen.findByText(/not saved/i, {}, { timeout: 4000 })).toBeInTheDocument()
    }
    const typeUntilSent = async (user, text, save) => {
      saveDocumentNotes.mockReturnValueOnce(save.promise)
      await user.type(box(), text)
      await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalledTimes(1), { timeout: 4000 })
    }

    it('after a failed save, a focus reload does not replace the text', async () => {
      const user = userEvent.setup()
      await mounted(<ReviewNotes documentId="doc-1" />)
      await typeAndFail(user, 'checked p2')

      getDocumentNotes.mockResolvedValue({ note_text: 'older server text' })
      focus()
      await waitFor(() => expect(getDocumentNotes).toHaveBeenCalledTimes(2))
      await pause(30)
      expect(box()).toHaveValue('checked p2')
    })

    it('after a failed save, leaving saves the text again', async () => {
      const user = userEvent.setup()
      const { unmount } = await mounted(<ReviewNotes documentId="doc-1" />)
      await typeAndFail(user, 'checked p2')

      unmount()
      expect(saveDocumentNotes.mock.calls).toEqual([
        ['doc-1', 'checked p2'],
        ['doc-1', 'checked p2'],
      ])
    })

    it('after a failed save, changing the document saves it to the one being left', async () => {
      const user = userEvent.setup()
      const { rerender } = await mounted(<ReviewNotes documentId="doc-1" />)
      await typeAndFail(user, 'checked p2')

      rerender(<ReviewNotes documentId="doc-2" />)
      expect(saveDocumentNotes.mock.calls).toEqual([
        ['doc-1', 'checked p2'],
        ['doc-1', 'checked p2'],
      ])
    })

    it('a reload answered while a save is in flight is dropped', async () => {
      const user = userEvent.setup()
      await mounted(<ReviewNotes documentId="doc-1" />)
      const save = deferred()
      await typeUntilSent(user, 'checked p2', save)

      const get = deferred()
      getDocumentNotes.mockReturnValueOnce(get.promise)
      focus()
      await act(async () => get.resolve({ note_text: 'older server text' }))
      expect(box()).toHaveValue('checked p2')
      await act(async () => save.resolve({}))
      expect(box()).toHaveValue('checked p2')
    })

    it('a reload sent during a save and answered after it succeeded is dropped; the next edit builds on the saved text', async () => {
      const user = userEvent.setup()
      await mounted(<ReviewNotes documentId="doc-1" />)
      const save = deferred()
      await typeUntilSent(user, 'checked p2', save)

      const get = deferred()
      getDocumentNotes.mockReturnValueOnce(get.promise)
      focus()
      await act(async () => save.resolve({}))
      await act(async () => get.resolve({ note_text: 'older server text' }))
      expect(box()).toHaveValue('checked p2')

      await user.type(box(), ' twice')
      await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalledTimes(2), { timeout: 4000 })
      expect(lastSaved()).toEqual(['doc-1', 'checked p2 twice'])
    })

    it('a reload sent before an edit and answered after its save succeeded is dropped', async () => {
      const user = userEvent.setup()
      await mounted(<ReviewNotes documentId="doc-1" />)
      const get = deferred()
      getDocumentNotes.mockReturnValueOnce(get.promise)
      focus()

      await user.type(box(), 'checked p2')
      expect(await screen.findByText(/^Saved$/, {}, { timeout: 4000 })).toBeInTheDocument()
      await act(async () => get.resolve({ note_text: 'older server text' }))
      expect(box()).toHaveValue('checked p2')
    })

    it('of two overlapping reloads, the older one answering last is dropped', async () => {
      await mounted(<ReviewNotes documentId="doc-1" />)
      const first = deferred()
      const second = deferred()
      getDocumentNotes.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise)
      focus()
      focus()

      await act(async () => second.resolve({ note_text: 'newer server text' }))
      expect(box()).toHaveValue('newer server text')
      await act(async () => first.resolve({ note_text: 'older server text' }))
      expect(box()).toHaveValue('newer server text')
    })

    it('leaving while the save is in flight sends nothing more when it succeeds', async () => {
      const user = userEvent.setup()
      const { unmount } = await mounted(<ReviewNotes documentId="doc-1" />)
      const save = deferred()
      await typeUntilSent(user, 'checked p2', save)

      unmount()
      await act(async () => save.resolve({}))
      await pause(30)
      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'checked p2']])
    })

    it('leaving while the save is in flight sends it once more when it fails', async () => {
      const user = userEvent.setup()
      const { unmount } = await mounted(<ReviewNotes documentId="doc-1" />)
      const save = deferred()
      await typeUntilSent(user, 'checked p2', save)

      unmount()
      await act(async () => save.reject(new Error('503')))
      await pause(30)
      expect(saveDocumentNotes.mock.calls).toEqual([
        ['doc-1', 'checked p2'],
        ['doc-1', 'checked p2'],
      ])
    })

    it('an older save failing after a newer one succeeded leaves the status at Saved', async () => {
      const user = userEvent.setup()
      await mounted(<ReviewNotes documentId="doc-1" />)
      const older = deferred()
      await typeUntilSent(user, 'checked p2', older)

      await user.type(box(), ' and p3')
      await waitFor(() => expect(saveDocumentNotes).toHaveBeenCalledTimes(2), { timeout: 4000 })
      expect(await screen.findByText(/^Saved$/)).toBeInTheDocument()
      await act(async () => older.reject(new Error('503')))
      expect(screen.getByText(/^Saved$/)).toBeInTheDocument()
      expect(screen.queryByText(/not saved/i)).not.toBeInTheDocument()
    })

    it("a save for the document being left that settles during the next one's load does not block that load", async () => {
      const user = userEvent.setup()
      const { rerender } = await mounted(<ReviewNotes documentId="doc-1" />)
      const save = deferred()
      await typeUntilSent(user, 'note for 1', save)

      const get = deferred()
      getDocumentNotes.mockReturnValueOnce(get.promise)
      rerender(<ReviewNotes documentId="doc-2" />)
      await act(async () => save.resolve({}))
      await act(async () => get.resolve({ note_text: 'doc-2 notes' }))
      expect(box()).toHaveValue('doc-2 notes')
      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'note for 1']])
    })

    // A retry queued when leaving during a save must not land over a newer save
    // of the same document sent by a later visit: the pane reused for the
    // document again, or a fresh mount of it (the detail page remounts it).
    const revisit = {
      'the same pane': async (rerender) => {
        rerender(<ReviewNotes documentId="doc-2" />)
        rerender(<ReviewNotes documentId="doc-1" />)
      },
      'a fresh mount': async (rerender, unmount) => {
        unmount()
        render(<ReviewNotes documentId="doc-1" />)
      },
    }

    it.each(Object.keys(revisit))(
      "a retry from an earlier visit does not overwrite a newer save (back on the document in %s)",
      async (how) => {
        const user = userEvent.setup()
        const { rerender, unmount } = await mounted(<ReviewNotes documentId="doc-1" />)
        const first = deferred()
        await typeUntilSent(user, 'first visit', first)

        await revisit[how](rerender, unmount)
        await waitFor(() => expect(getDocumentNotes).toHaveBeenLastCalledWith('doc-1'))
        await pause(30)
        await user.type(box(), 'second visit')
        await waitFor(() => expect(lastSaved()).toEqual(['doc-1', 'second visit']), { timeout: 4000 })
        expect(await screen.findByText(/^Saved$/)).toBeInTheDocument()

        await act(async () => first.reject(new Error('503')))
        await pause(30)
        expect(saveDocumentNotes.mock.calls).toEqual([
          ['doc-1', 'first visit'],
          ['doc-1', 'second visit'],
        ])
      },
    )

    it('a retry from an earlier visit still goes out when nothing newer was saved', async () => {
      const user = userEvent.setup()
      const { rerender } = await mounted(<ReviewNotes documentId="doc-1" />)
      const first = deferred()
      await typeUntilSent(user, 'first visit', first)

      rerender(<ReviewNotes documentId="doc-2" />)
      rerender(<ReviewNotes documentId="doc-1" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenLastCalledWith('doc-1'))
      await act(async () => first.reject(new Error('503')))
      await pause(30)
      expect(saveDocumentNotes.mock.calls).toEqual([
        ['doc-1', 'first visit'],
        ['doc-1', 'first visit'],
      ])
    })

    it("a newer save of another document does not stop the retry", async () => {
      const user = userEvent.setup()
      const { rerender } = await mounted(<ReviewNotes documentId="doc-1" />)
      const first = deferred()
      await typeUntilSent(user, 'first visit', first)

      rerender(<ReviewNotes documentId="doc-2" />)
      await waitFor(() => expect(getDocumentNotes).toHaveBeenLastCalledWith('doc-2'))
      await pause(30)
      await user.type(box(), 'note for 2')
      await waitFor(() => expect(lastSaved()).toEqual(['doc-2', 'note for 2']), { timeout: 4000 })
      await act(async () => first.reject(new Error('503')))
      await pause(30)
      expect(saveDocumentNotes.mock.calls).toEqual([
        ['doc-1', 'first visit'],
        ['doc-2', 'note for 2'],
        ['doc-1', 'first visit'],
      ])
    })

    it('under StrictMode, a pending edit is saved once, to the document being left', async () => {
      const user = userEvent.setup()
      const { rerender } = await mounted(
        <StrictMode>
          <ReviewNotes documentId="doc-1" />
        </StrictMode>,
      )
      await user.type(box(), 'half a thought')
      rerender(
        <StrictMode>
          <ReviewNotes documentId="doc-2" />
        </StrictMode>,
      )
      await pause(1300)
      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'half a thought']])
    })

    it('under StrictMode, a saved edit is not saved again on unmount', async () => {
      const user = userEvent.setup()
      const { unmount } = await mounted(
        <StrictMode>
          <ReviewNotes documentId="doc-1" />
        </StrictMode>,
      )
      await user.type(box(), 'checked p2')
      await waitFor(() => expect(lastSaved()).toEqual(['doc-1', 'checked p2']), { timeout: 4000 })
      unmount()
      await pause(30)
      expect(saveDocumentNotes.mock.calls).toEqual([['doc-1', 'checked p2']])
    })
  })
})
