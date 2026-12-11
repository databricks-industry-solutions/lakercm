"""
LakeRCM Document Management Routes

Handles document upload to Unity Catalog volumes, retrieval,
extraction comparisons, and human review submission.
"""

import asyncio
import contextlib
import hashlib
import io
import logging
import os
import re
from typing import Optional
from fastapi import (
    APIRouter,
    UploadFile,
    File,
    Form,
    Request,
    HTTPException,
    Depends,
    BackgroundTasks,
)
from fastapi.responses import Response
from databricks.sdk import WorkspaceClient
from datetime import datetime

from schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    DocumentStatusCountsResponse,
    DocumentDetailResponse,
    DocumentExtraction,
    ExtractionComparisonItem,
    ExtractionComparisonResponse,
    HumanReviewSubmission,
    HumanReviewResponse,
    DocumentNoteSubmission,
    DocumentNoteResponse,
    ReviewDraftSubmission,
    ReviewDraftResponse,
    ProcessingStatus,
)
from dependencies import (
    get_workspace_client,
    get_lakercm_db,
    get_current_user_email,
    resolve_user_identity,
)
from config import settings
from services import ingest_poll, offload
from services.pipeline_trigger import trigger_analytics_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/documents")


def _failed_detail(what: str) -> str:
    """A route's 500 detail: "Failed to <what>", no exception text.

    A Lakebase or SDK exception can name a host, a role, a table or a volume
    path, so its text goes to the server log with the route and its traceback,
    never to the body (as routes/analytics.py does).
    """
    return f"Failed to {what}; see the app logs"


# A factory preview slot's reviewer app (lakercm-pv1..pv3; the Apps platform
# sets DATABRICKS_APP_NAME) reads dev's catalog, so an upload there would land in
# dev's documents volume and dev's ingest would pick it up. Its Lakebase writes
# stay on the slot's own branch (scripts/factory_preview.py); this one can't.
_PREVIEW_SLOT_APP_RE = re.compile(r"^lakercm-pv[1-3]$")


def on_preview_slot() -> bool:
    """Also what keeps the ingest poll off on a slot (main.py)."""
    return bool(_PREVIEW_SLOT_APP_RE.match(os.getenv("DATABRICKS_APP_NAME", "")))


_UNSAFE_NAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


def safe_path_segment(name: Optional[str], fallback: str = "document") -> str:
    """One file-name segment for the documents volume, built from an untrusted
    name: the last path component only, runs of anything but letters, digits,
    '.', '_' and '-' replaced by '_', no leading dots, at most 150 characters.
    A long name is cut in its stem: a suffix bronze reads
    (ingest_poll.INGEST_SUFFIXES, in any case) stays whole, or the upload
    would succeed and never be parsed.

    A client chooses an upload's filename, so "../.." in it would otherwise aim
    the write outside documents_input. The original name is still what the
    document row records and the UI shows.
    """
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    base = _UNSAFE_NAME_CHARS.sub("_", base).lstrip(".")
    suffix = next(
        (
            base[-len(s) :]
            for s in ingest_poll.INGEST_SUFFIXES
            if base.lower().endswith(s)
        ),
        "",
    )
    stem = base[: len(base) - len(suffix)]
    return (stem[: 150 - len(suffix)] + suffix) or fallback


def inline_disposition(name: Optional[str]) -> str:
    """A Content-Disposition value for serving `name` inline. The plain
    filename keeps printable ASCII without quotes or backslashes; filename*
    carries the full name, percent-encoded (RFC 6266)."""
    from urllib.parse import quote

    name = name or "document"
    ascii_name = "".join(
        c if 0x20 <= ord(c) < 0x7F and c not in '"\\' else "_" for c in name
    )
    return f"inline; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(name, safe='')}"


# content hash -> [its lock, how many uploads hold or wait for it]. Touched only
# on the event loop, so it needs no lock of its own; an entry goes when its last
# upload leaves.
_upload_locks: dict[str, list] = {}


@contextlib.asynccontextmanager
async def _content_hash_lock(content_hash: str):
    entry = _upload_locks.get(content_hash)
    if entry is None:
        entry = _upload_locks[content_hash] = [asyncio.Lock(), 0]
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if entry[1] == 0:
            del _upload_locks[content_hash]


def _trigger_documents_refresh(workspace_client: WorkspaceClient) -> None:
    """Start lakercm-documents-refresh for the file this upload wrote.

    The job, not the pipeline alone: its load_chunks and refresh_analytics
    tasks are what put an upload in the agent's document search and the
    analytics. Skipped while a run is queued or pending, since that run hasn't
    listed the volume yet. A running one may have, so it gets a follow-up,
    which the job's queue holds until it ends. Runs after the response is sent,
    and never raises: if it fails, the ingest poll (services/ingest_poll.py)
    picks the file up.
    """
    ingest_poll.kick_for_upload(workspace_client, ingest_poll.job_id_from(settings))


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    document_type: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    workspace_client: WorkspaceClient = Depends(get_workspace_client),
    db=Depends(get_lakercm_db),
):
    user_email = get_current_user_email(request)

    if on_preview_slot():
        raise HTTPException(
            status_code=403,
            detail=(
                "Uploads are off on preview slots: the file would land in dev's "
                "documents volume."
            ),
        )

    allowed_types = ["application/pdf", "image/png", "image/jpeg"]
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, detail="Only PDF, PNG, and JPEG files are allowed"
        )

    max_size = 10 * 1024 * 1024
    # One byte past the cap, never the whole body: an oversized upload is
    # refused without holding all of it in memory.
    file_content = await file.read(max_size + 1)
    file_size = len(file_content)
    if file_size > max_size:
        raise HTTPException(
            status_code=400,
            detail=f"File size must be less than {max_size / (1024*1024):.0f}MB",
        )

    try:
        content_hash = hashlib.sha256(file_content).hexdigest()

        # The check, the upload and the row each await (they run off the event
        # loop), so two uploads of the same bytes could both pass this
        # duplicate check before either row exists. One at a time per content
        # hash, from the check to the row; the two Lakebase calls
        # run on offload's DB pool inside the lock. Per process:
        # the app is one process.
        async with _content_hash_lock(content_hash):
            existing = await offload.run_db(
                db.find_document_by_content_hash, content_hash
            )
            if existing:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        f"Duplicate file detected. A document with identical content "
                        f"was already uploaded as '{existing['document_name']}' "
                        f"on {existing['upload_timestamp']}."
                    ),
                )

            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            safe_email = safe_path_segment(user_email.split("@")[0], "user")
            unique_filename = (
                f"{safe_email}_{timestamp}_{safe_path_segment(file.filename)}"
            )

            volume_path = f"{ingest_poll.input_dir(settings.catalog, settings.lakercm_schema)}/{unique_filename}"
            # Stored form must match Auto Loader's path column (a dbfs: URI) —
            # status sync and the streamed-doc backfill join medical_documents.
            # file_path against gold_extraction_labels_sync.document_path by exact
            # string equality, so a bare /Volumes/... row is never matched: it
            # stays 'processing' forever and the backfill inserts a duplicate.
            file_path = f"dbfs:{volume_path}"

            # Up to 10 MB: off the event loop, on offload's SDK pool. If this
            # await is cancelled (server shutdown; a client that disconnects
            # doesn't cancel it), the upload still finishes on its thread but
            # the row below isn't written: the file is in the volume with no
            # row until the streamed-doc backfill adds one. A full DB pool at
            # the row (offload.Busy, a 503) leaves it the same way.
            await offload.run_sdk(
                workspace_client.files.upload,
                file_path=volume_path,
                contents=io.BytesIO(file_content),
                overwrite=False,
            )

            logger.info("Uploaded document to volume: %s", volume_path)

            document_data = {
                "user_email": user_email,
                "document_name": file.filename,
                "file_path": file_path,
                "file_size": file_size,
                "document_type": document_type,
                "notes": notes,
                "processing_status": ProcessingStatus.PROCESSING,
                "content_hash": content_hash,
            }

            document_id = await offload.run_db(db.create_document_record, document_data)

        # Start the ingest job, which picks the file out of the volume.
        # BackgroundTasks runs after the response is sent, so the user doesn't
        # wait on the SDK calls.
        background_tasks.add_task(_trigger_documents_refresh, workspace_client)

        return DocumentUploadResponse(
            id=document_id,
            filename=file.filename,
            volume_path=volume_path,
            file_size=file_size,
            status=ProcessingStatus.PROCESSING,
            message="Document uploaded successfully. Processing will begin shortly.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error("POST /api/documents/upload failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=_failed_detail("upload document"))
    finally:
        await file.close()


_VALID_STATUS_FILTERS = {"processing", "pending", "reviewed", "auto_verified"}


def _name_reviewers(documents: list, latest_reviews: dict) -> None:
    """Put each document's latest review and its reviewer's name on the row."""
    for doc in documents:
        review = latest_reviews.get(str(doc["id"]))
        if review:
            doc["review_verdict"] = review["verdict"]
            doc["review_reviewer_email"] = review["reviewer_email"]
            identity = resolve_user_identity(review["reviewer_email"])
            doc["review_reviewer_name"] = (
                identity.get("display_name") or review["reviewer_email"]
            )


@router.get("/", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    limit: int = 9,
    offset: int = 0,
    include_auto_verified: bool = False,
    status: Optional[str] = None,
    search: Optional[str] = None,
    db=Depends(get_lakercm_db),
):
    """List documents with live status derived from the gold sync table.

    Query params:
      limit/offset : pagination (UI defaults to 9 per page)
      include_auto_verified : include auto-verified docs
      status : 'processing' | 'pending' | 'reviewed' | 'auto_verified' | None
      search : case-insensitive substring on document_name / file_path / notes
    """
    try:
        status_filter = status if status in _VALID_STATUS_FILTERS else None
        search_term = search.strip() if search else None
        if not search_term:
            search_term = None

        def read():
            documents = db.list_all_documents(
                include_auto_verified=include_auto_verified,
                limit=limit,
                offset=offset,
                status_filter=status_filter,
                search=search_term,
            )

            total = db.count_all_documents(
                include_auto_verified=include_auto_verified,
                status_filter=status_filter,
                search=search_term,
            )

            doc_ids = [str(d["id"]) for d in documents]
            return documents, total, db.get_latest_review_per_document(doc_ids)

        # The Lakebase reads on offload's DB pool, then one SCIM call per
        # reviewer not seen yet on its SDK pool: off the event loop, one pool
        # per hop.
        documents, total, latest_reviews = await offload.run_db(read)
        await offload.run_sdk(_name_reviewers, documents, latest_reviews)

        return DocumentListResponse(
            documents=documents, total_count=total, limit=limit, offset=offset
        )

    except HTTPException:
        # offload.Busy: the pool is full; its 503 + Retry-After goes as is.
        raise
    except Exception as e:
        logger.error("GET /api/documents/ failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=_failed_detail("list documents"))


@router.get("/status-counts", response_model=DocumentStatusCountsResponse)
async def get_document_status_counts(
    include_auto_verified: bool = False,
    db=Depends(get_lakercm_db),
):
    """Counts for the dashboard Documents Processed tile."""
    try:
        counts = await offload.run_db(
            db.get_status_counts, include_auto_verified=include_auto_verified
        )
        return DocumentStatusCountsResponse(**counts)
    except HTTPException:
        # offload.Busy: the pool is full; its 503 + Retry-After goes as is.
        raise
    except Exception as e:
        logger.error("GET /api/documents/status-counts failed: %s", e, exc_info=True)
        raise HTTPException(status_code=500, detail=_failed_detail("get status counts"))


@router.get("/drafts", response_model=dict)
async def list_review_drafts(
    request: Request,
    db=Depends(get_lakercm_db),
):
    """Document ids the current reviewer has an unsubmitted draft for.

    Declared BEFORE GET /{document_id}: FastAPI matches in declaration order, so
    the other way round this path would be swallowed as a document id named
    "drafts" and 404 on a UUID parse. Same reason /status-counts sits above it.

    Never fails the list page: an error returns an empty set, because a missing
    badge is a cosmetic loss and a 500 here would break the queue. A full DB
    pool (offload.Busy) is no badge too.
    """
    user_email = get_current_user_email(request)
    try:
        return {
            "document_ids": await offload.run_db(db.list_review_draft_ids, user_email)
        }
    except Exception as e:
        logger.warning("draft id lookup failed: %s", e)
        return {"document_ids": []}


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    def read():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        if document.get("processing_status") not in ("pending", "auto_verified"):
            return DocumentDetailResponse(
                document=document, elements=[], extractions=DocumentExtraction()
            )

        elements = db.get_document_elements(document.get("file_path"))
        extractions = db.get_document_extractions(document.get("file_path"))

        return DocumentDetailResponse(
            document=document, elements=elements, extractions=extractions
        )

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(read)
    except HTTPException:
        raise
    except Exception as e:
        logger.error("GET /api/documents/%s failed: %s", document_id, e, exc_info=True)
        raise HTTPException(status_code=500, detail=_failed_detail("get document"))


def _download(workspace_client: WorkspaceClient, path: str) -> Optional[bytes]:
    """The file's bytes, or None when Files returns no content."""
    download = workspace_client.files.download(path)
    if download.contents is None:
        return None
    return download.contents.read()


@router.get("/{document_id}/image")
async def get_document_image(
    request: Request,
    document_id: str,
    page: int = 0,
    workspace_client: WorkspaceClient = Depends(get_workspace_client),
    db=Depends(get_lakercm_db),
):
    def read():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        file_path = document.get("file_path")
        document_name = document.get("document_name", "file")

        ext = document_name.rsplit(".", 1)[-1].lower() if "." in document_name else ""
        content_type_map = {
            "png": "image/png",
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "pdf": "application/pdf",
        }
        content_type = content_type_map.get(ext, "application/octet-stream")

        # Serve the parser's rendered page PNG when available so bounding boxes
        # overlay correctly (box coords live in the parser's render canvas, not
        # the raw upload's pixel space). Fall back to the original upload for
        # legacy docs that predate page rendering. get_document_page_images is
        # fail-soft (returns [] if the column/row is absent).
        serve_path = file_path
        served_content_type = content_type
        page_images = db.get_document_page_images(file_path)
        if page_images:
            idx = page if 0 <= page < len(page_images) else 0
            if page_images[idx]:
                serve_path = page_images[idx]
                served_content_type = "image/png"
        return document_name, serve_path, served_content_type

    try:
        # The Lakebase reads on offload's DB pool, then the download and its
        # read on its SDK pool: off the event loop, one pool per hop.
        document_name, serve_path, served_content_type = await offload.run_db(read)
        content = await offload.run_sdk(_download, workspace_client, serve_path)
        if content is None:
            raise HTTPException(status_code=404, detail="File content not available")

        return Response(
            content=content,
            media_type=served_content_type,
            headers={
                "Content-Disposition": inline_disposition(document_name),
                "Cache-Control": "private, max-age=3600",
                # Served inline: the browser must use media_type, never sniff
                # an upload into something it would run.
                "X-Content-Type-Options": "nosniff",
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "GET /api/documents/%s/image failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("load document image")
        )


@router.get("/{document_id}/comparisons", response_model=ExtractionComparisonResponse)
async def get_extraction_comparisons(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    def read():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        file_path = document.get("file_path")
        document_name = document.get("document_name", "")

        rows = db.get_extraction_comparisons(file_path)
        items = [ExtractionComparisonItem(**row) for row in rows]

        return ExtractionComparisonResponse(
            document_id=document_id,
            document_name=document_name,
            total_items=len(items),
            items=items,
        )

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(read)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "GET /api/documents/%s/comparisons failed: %s",
            document_id,
            e,
            exc_info=True,
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("get extraction comparisons")
        )


@router.post("/{document_id}/review", response_model=HumanReviewResponse)
async def submit_extraction_review(
    request: Request,
    document_id: str,
    body: HumanReviewSubmission,
    background_tasks: BackgroundTasks,
    db=Depends(get_lakercm_db),
    workspace_client=Depends(get_workspace_client),
):
    user_email = get_current_user_email(request)

    def write():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        if body.verdict != "correct" and not body.reasoning:
            raise HTTPException(
                status_code=422,
                detail="Reasoning is required when verdict is not 'correct'",
            )

        result = db.upsert_extraction_review(
            document_id=document_id,
            reviewer_email=user_email,
            verdict=body.verdict.value,
            reasoning=body.reasoning,
            corrections=body.corrections,
        )

        # An agent proposal the reviewer approved and then edited is 'modified',
        # not 'accepted'. Only the submitted corrections reveal that, so it is
        # reconciled here. Best-effort: the measurement must never fail a review
        # that has already been written.
        try:
            db.reconcile_accepted_proposals(document_id, body.corrections)
        except Exception as e:
            logger.warning("proposal reconciliation skipped for %s: %s", document_id, e)

        # The draft has served its purpose: the verdict is now on the shared
        # review row. Leaving it behind would be actively wrong, because the
        # client prefers a draft over a submitted review on load (a draft is
        # normally the NEWER edit) and would resurrect the pre-submit state.
        # Best-effort for the same reason as the reconciliation above: never fail
        # a review that has already been written.
        try:
            db.delete_review_draft(document_id, user_email)
        except Exception as e:
            logger.warning("draft cleanup skipped for %s: %s", document_id, e)
        return result

    try:
        # Off the event loop, on offload's DB pool, in one hop.
        result = await offload.run_db(write)

        # Refresh review analytics event-driven — the file-arrival path only
        # covers document ingestion, not a human verdict landing in Lakebase.
        background_tasks.add_task(trigger_analytics_pipeline, workspace_client)

        return HumanReviewResponse(**result)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "POST /api/documents/%s/review failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("submit extraction review")
        )


@router.get("/{document_id}/review", response_model=HumanReviewResponse)
async def get_extraction_review(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    def read():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        review = db.get_extraction_review(document_id)

        if not review:
            raise HTTPException(
                status_code=404, detail="No review found for this document"
            )

        return HumanReviewResponse(**review)

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(read)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "GET /api/documents/%s/review failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("get extraction review")
        )


@router.get("/{document_id}/notes", response_model=DocumentNoteResponse)
async def get_document_notes(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    """Return the current reviewer's private notepad for a document.

    Always 200s: an empty notepad (no row yet) returns note_text="" rather
    than 404, so the frontend can render the editor without special-casing.
    """
    user_email = get_current_user_email(request)

    def read():
        document = db.get_document_by_id(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        note = db.get_document_notes(document_id, user_email)
        if not note:
            return DocumentNoteResponse(
                document_id=document_id, user_email=user_email, note_text=""
            )
        return DocumentNoteResponse(**note)

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(read)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "GET /api/documents/%s/notes failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("get document notes")
        )


@router.post("/{document_id}/notes", response_model=DocumentNoteResponse)
async def save_document_notes(
    request: Request,
    document_id: str,
    body: DocumentNoteSubmission,
    db=Depends(get_lakercm_db),
):
    """Create or replace the current reviewer's notepad for a document."""
    user_email = get_current_user_email(request)

    def write():
        document = db.get_document_by_id(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        result = db.upsert_document_notes(
            document_id=document_id,
            user_email=user_email,
            note_text=body.note_text or "",
        )
        return DocumentNoteResponse(**result)

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(write)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "POST /api/documents/%s/notes failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("save document notes")
        )


@router.get("/{document_id}/draft", response_model=ReviewDraftResponse)
async def get_review_draft(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    """Return the current reviewer's UNSUBMITTED draft for a document.

    Always 200s, like the notepad: no row yet returns an empty draft with
    exists=False rather than a 404, so the client has one shape to handle and
    never treats a missing draft as an error.
    """
    user_email = get_current_user_email(request)

    def read():
        document = db.get_document_by_id(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        draft = db.get_review_draft(document_id, user_email)
        if not draft:
            return ReviewDraftResponse(
                document_id=document_id, user_email=user_email, exists=False
            )
        return ReviewDraftResponse(**draft, exists=True)

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(read)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "GET /api/documents/%s/draft failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=_failed_detail("get review draft"))


@router.post("/{document_id}/draft", response_model=ReviewDraftResponse)
async def save_review_draft(
    request: Request,
    document_id: str,
    body: ReviewDraftSubmission,
    db=Depends(get_lakercm_db),
):
    """Create or replace the current reviewer's draft for a document.

    POST rather than PUT deliberately: the client flushes a pending draft on
    visibilitychange via navigator.sendBeacon, which can only issue a POST.
    Losing the last edit when a reviewer switches tabs is the exact failure this
    endpoint exists to prevent, so the verb follows the transport.

    Writing a draft NEVER submits a review: no verdict validation, no analytics
    trigger, no proposal reconciliation. That asymmetry with the /review
    endpoint is the point.
    """
    user_email = get_current_user_email(request)

    def write():
        document = db.get_document_by_id(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        result = db.upsert_review_draft(
            document_id=document_id,
            user_email=user_email,
            verdict=body.verdict.value if body.verdict else None,
            reasoning=body.reasoning,
            corrections=body.corrections,
        )
        return ReviewDraftResponse(**result, exists=True)

    try:
        # Off the event loop, on offload's DB pool.
        return await offload.run_db(write)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "POST /api/documents/%s/draft failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=_failed_detail("save review draft"))


@router.delete("/{document_id}/draft", response_model=dict)
async def discard_review_draft(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    """Discard the current reviewer's draft without submitting anything."""
    user_email = get_current_user_email(request)
    try:
        # Off the event loop, on offload's DB pool.
        deleted = await offload.run_db(db.delete_review_draft, document_id, user_email)
        return {"deleted": deleted}
    except HTTPException:
        # offload.Busy: the pool is full; its 503 + Retry-After goes as is.
        raise
    except Exception as e:
        logger.error(
            "DELETE /api/documents/%s/draft failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(
            status_code=500, detail=_failed_detail("discard review draft")
        )


@router.delete("/{document_id}")
async def delete_document(
    request: Request,
    document_id: str,
    db=Depends(get_lakercm_db),
):
    def write():
        document = db.get_document_by_id(document_id)

        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        db.soft_delete_document(document_id)

    try:
        # Off the event loop, on offload's DB pool.
        await offload.run_db(write)
        return {"message": "Document deleted successfully", "document_id": document_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(
            "DELETE /api/documents/%s failed: %s", document_id, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=_failed_detail("delete document"))


@router.post("/sync-status")
async def sync_document_status(
    db=Depends(get_lakercm_db),
):
    """Sync processing status from the Lakebase-synced gold table.

    For each processing / stale-timestamp / unreviewed-pending doc:
      - the pipeline auto-verified it (is_automated) → 'auto_verified'
      - else                                        → 'pending' (awaiting review)

    Reads exclusively from Lakebase. The pipeline makes the call
    (gold_extraction_labels.sql): confidence at or above the threshold AND no
    invalid or non-billable code or missing member ID.

    The reads and every write run in one hop on offload's DB pool, off the
    event loop: one write per changed document, with no cap.
    """

    def sync():
        processing = db.get_pending_documents()
        needs_resync = db.get_documents_needing_timestamp_resync()
        pending_recheck = db.get_unreviewed_ready_documents()

        docs_by_path: dict = {}
        for doc in processing:
            docs_by_path[doc["file_path"]] = {"id": doc["id"], "kind": "processing"}
        for doc in needs_resync:
            if doc["file_path"] not in docs_by_path:
                docs_by_path[doc["file_path"]] = {"id": doc["id"], "kind": "resync"}
        for doc in pending_recheck:
            if doc["file_path"] not in docs_by_path:
                docs_by_path[doc["file_path"]] = {
                    "id": doc["id"],
                    "kind": "pending_recheck",
                }

        if not docs_by_path:
            return {
                "pending": 0,
                "auto_verified": 0,
                "message": "No documents to sync",
            }

        paths = list(docs_by_path.keys())
        label_rows = db.get_gold_labels_by_paths(paths)

        pending_count = 0
        auto_count = 0
        pending_paths: list = []
        auto_verified_paths: list = []

        for row in label_rows:
            path = row["document_path"]
            doc = docs_by_path.get(path)
            if not doc:
                continue
            extracted_at = row.get("extracted_at")
            if not extracted_at:
                continue
            target_status = "auto_verified" if row.get("is_automated") else "pending"
            # pending_recheck rows are already 'pending' — only write when
            # promoting to auto_verified. Avoids redundant writes and
            # never downgrades.
            if doc["kind"] == "pending_recheck" and target_status != "auto_verified":
                continue
            if db.update_document_status_with_timestamp(
                path, target_status, extracted_at
            ):
                if target_status == "auto_verified":
                    auto_count += 1
                    auto_verified_paths.append(path)
                else:
                    pending_count += 1
                    pending_paths.append(path)
                logger.info(
                    "Synced status=%s extracted_at=%s: %s",
                    target_status,
                    extracted_at,
                    path,
                )

        return {
            "pending": pending_count,
            "auto_verified": auto_count,
            "total_checked": len(paths),
            "pending_paths": pending_paths,
            "auto_verified_paths": auto_verified_paths,
        }

    try:
        return await offload.run_db(sync)
    except HTTPException:
        # offload.Busy: the pool is full; its 503 + Retry-After goes as is.
        raise
    except Exception as e:
        logger.error("POST /api/documents/sync-status failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500, detail=_failed_detail("sync document status")
        )
