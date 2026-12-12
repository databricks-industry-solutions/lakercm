#!/usr/bin/env python3
"""Move already-ingested source documents out of the Auto Loader input volume.

WHY THIS EXISTS
    dev's input volume accumulated ~5,900 PDFs: a load test generated thousands
    of documents and dev's file-arrival trigger does not fire, so nothing ingested
    them until someone ran lakercm-documents-refresh by hand -- which then tried
    to process the whole pile at once. Leaving ingested files in the landing zone
    makes every future manual run unpredictable, and it hides which files are
    genuinely new.

NON-DESTRUCTIVE BY DESIGN
    This MOVES files; it never deletes. Dry-run is the default, and --apply is
    required to touch anything. A file is only moved when bronze_doc_parsed
    already has a row for it, so a document that has not been parsed is never
    taken out of the pipeline's reach.

THE TRAP THIS AVOIDS
    The destination is a SEPARATE VOLUME (documents_archive), not a subdirectory
    of documents_input. bronze reads
    `STREAM read_files('<documents_input>/', pathGlobFilter => '*.{pdf,png,...}')`
    -- read_files RECURSES, and the glob matches the FILENAME, not the path. So an
    archive folder inside the input volume still matches it, and because Auto
    Loader keys its checkpoint on the file PATH, every moved file would look brand
    new and be re-parsed through ai_parse_document. Archiving into the input
    volume costs MORE than leaving the files where they are.

THE MANIFEST RECORDS THE MOVE
    Every document it moves gets synthetic_document_manifest.archived_at, and the
    ingest alert (bundles/observability, "documents generated but not ingested")
    skips those rows. Without the marker the alert's only evidence that a
    generated document was handled is a bronze row, and a FULL REFRESH of the
    documents pipeline rebuilds bronze from the input volume alone: every
    archived document then reads as generated-but-never-ingested. dev hit
    exactly that (2026-10-07): 5,810 archived documents, the alert TRIGGERED for
    a week. document_path is NOT rewritten. It is the key every ground-truth
    reader joins gold on (gold_extraction_fidelity, gold_fact_agent_proposal,
    verify_corpus_integrity), and an ingested document keeps its gold row.

    --reconcile-manifest moves nothing and sets the marker from the volumes:
    archived_at on every document whose file is in the archive and not the input
    volume, cleared on every document whose file is back in the input volume.
    Run it after restoring files, or for files archived before the marker existed.

Usage:
    source ~/.lakercm/<target>.env
    python3 scripts/archive_ingested_documents.py --schema lakercm_dev          # dry run
    python3 scripts/archive_ingested_documents.py --schema lakercm_dev --apply
    python3 scripts/archive_ingested_documents.py --schema lakercm_dev --reconcile-manifest --apply
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _warehouse_sql import execute, table_columns  # noqa: E402

# The catalog/schema pair identifies both the volume and the bronze table, so a
# mismatch cannot silently archive one environment's files against another's
# ingest state.
DEFAULT_ARCHIVE_VOLUME = "documents_archive"
DEFAULT_INPUT_VOLUME = "documents_input"

MANIFEST_TABLE = "synthetic_document_manifest"
ARCHIVED_COLUMN = "archived_at"
# Basenames per UPDATE, so a 5,000-file run stays far below any statement-size
# limit whatever the upload names' length.
MARK_BATCH = 500


def _volume_path(catalog: str, schema: str, volume: str) -> str:
    return f"/Volumes/{catalog}/{schema}/{volume}"


def ingested_basenames(w, warehouse_id: str, catalog: str, schema: str) -> set[str]:
    """Basenames bronze_doc_parsed already holds.

    Compared on BASENAME, not full path: bronze stores a `dbfs:`-prefixed path
    while the Files API lists bare volume paths, and the two never match as
    strings. The upload path already guarantees basenames are unique (it prefixes
    every upload with the reviewer's email and a timestamp).
    """
    from databricks.sdk.service.sql import Disposition, Format, StatementState

    sql = (
        "SELECT DISTINCT element_at(split(document_path, '/'), -1) AS name "
        f"FROM `{catalog}`.`{schema}`.bronze_doc_parsed"
    )
    resp = w.statement_execution.execute_statement(
        statement=sql,
        warehouse_id=warehouse_id,
        format=Format.JSON_ARRAY,
        disposition=Disposition.INLINE,
        wait_timeout="50s",
    )
    if resp.status and resp.status.state != StatementState.SUCCEEDED:
        raise RuntimeError(
            f"bronze read failed: {resp.status.state} {resp.status.error}"
        )
    rows = (resp.result.data_array if resp.result else None) or []
    return {r[0] for r in rows if r and r[0]}


def _sql_literal(value: str) -> str:
    # Databricks SQL treats backslash as an escape inside a string literal, so
    # the backslash is doubled first and the quote written \'. Not '': that ends
    # the literal, and the engine joins the halves, so O'Brien.pdf became
    # OBrien.pdf. Not bound: _warehouse_sql.execute takes no parameters.
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def mark_archived_sql(catalog: str, schema: str, names, archived: bool) -> list[str]:
    """UPDATEs that set (archived) or clear archived_at for these basenames.

    Matched on basename, as ingested_basenames is: the manifest stores a
    `dbfs:`-prefixed path and the Files API lists bare ones. Each statement only
    touches rows whose marker is wrong, so a re-run changes nothing.
    """
    table = f"`{catalog}`.`{schema}`.{MANIFEST_TABLE}"
    if archived:
        assign = f"{ARCHIVED_COLUMN} = current_timestamp()"
        guard = f"{ARCHIVED_COLUMN} IS NULL"
    else:
        assign = f"{ARCHIVED_COLUMN} = NULL"
        guard = f"{ARCHIVED_COLUMN} IS NOT NULL"
    ordered = sorted(names)
    statements = []
    for i in range(0, len(ordered), MARK_BATCH):
        in_list = ", ".join(_sql_literal(n) for n in ordered[i : i + MARK_BATCH])
        statements.append(
            f"UPDATE {table} SET {assign} WHERE {guard} "
            f"AND element_at(split(document_path, '/'), -1) IN ({in_list})"
        )
    return statements


def ensure_archived_column(w, warehouse_id: str, catalog: str, schema: str) -> bool:
    """Add archived_at to the manifest if missing. False when there is no manifest.

    The deploy adds it too (create_semantic_layer.py); this covers a run against
    an environment that has not deployed since.
    """
    columns = table_columns(w, warehouse_id, catalog, schema, MANIFEST_TABLE)
    if not columns:
        return False
    if ARCHIVED_COLUMN not in columns:
        execute(
            w,
            warehouse_id,
            f"ALTER TABLE `{catalog}`.`{schema}`.{MANIFEST_TABLE} "
            f"ADD COLUMN {ARCHIVED_COLUMN} TIMESTAMP",
            f"add {ARCHIVED_COLUMN} to {MANIFEST_TABLE}",
        )
    return True


def mark_manifest(
    w, warehouse_id: str, catalog: str, schema: str, names, archived: bool
) -> None:
    verb = "mark" if archived else "clear"
    statements = mark_archived_sql(catalog, schema, names, archived)
    for i, statement in enumerate(statements, 1):
        execute(
            w,
            warehouse_id,
            statement,
            f"{verb} {ARCHIVED_COLUMN} on the manifest, batch {i}/{len(statements)}",
        )


def _file_names(w, path: str) -> set[str]:
    return {
        e.name
        for e in w.files.list_directory_contents(path)
        if not e.is_directory and e.name
    }


def reconcile_manifest(w, args, src: str, dst: str) -> int:
    """Set archived_at from the volumes; moves no files."""
    in_input = _file_names(w, src)
    in_archive = _file_names(w, dst)
    archived_only = in_archive - in_input
    print(f"files in input volume   : {len(in_input)}  <- archived_at cleared")
    print(f"files only in archive   : {len(archived_only)}  <- archived_at set")
    if not args.apply:
        print("\nDRY RUN. Manifest unchanged. Re-run with --apply to reconcile it.")
        return 0
    if not ensure_archived_column(w, args.warehouse_id, args.catalog, args.schema):
        print(f"no {MANIFEST_TABLE} in this schema; nothing to reconcile")
        return 0
    mark_manifest(
        w, args.warehouse_id, args.catalog, args.schema, archived_only, archived=True
    )
    mark_manifest(
        w, args.warehouse_id, args.catalog, args.schema, in_input, archived=False
    )
    print("\nmanifest reconciled with the volumes")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--catalog", default=os.getenv("BUNDLE_VAR_catalog"))
    ap.add_argument(
        "--schema", default=os.getenv("BUNDLE_VAR_lakercm_schema", "lakercm")
    )
    ap.add_argument("--input-volume", default=DEFAULT_INPUT_VOLUME)
    ap.add_argument("--archive-volume", default=DEFAULT_ARCHIVE_VOLUME)
    ap.add_argument("--warehouse-id", default=os.getenv("BUNDLE_VAR_app_warehouse_id"))
    ap.add_argument(
        "--apply",
        action="store_true",
        help="actually move the files; without it this only reports",
    )
    ap.add_argument(
        "--reconcile-manifest",
        action="store_true",
        help=(
            "move no files; set the manifest's archived_at from the volumes (see "
            "the module docstring). Dry run without --apply"
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="move at most N files (0 = no limit); useful for a cautious first pass",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=16,
        help=(
            "parallel moves (default 16). Each move is a download + upload + delete "
            "against the Files API, so this is entirely I/O bound: measured 42s for "
            "20 files serially, which is ~3.4 hours for a 5,910-file volume"
        ),
    )
    args = ap.parse_args()

    if not args.catalog:
        print("ERROR: --catalog (or BUNDLE_VAR_catalog) is required", file=sys.stderr)
        return 2

    if not args.warehouse_id:
        print(
            "ERROR: --warehouse-id (or BUNDLE_VAR_app_warehouse_id) is required",
            file=sys.stderr,
        )
        return 2

    src = _volume_path(args.catalog, args.schema, args.input_volume)
    dst = _volume_path(args.catalog, args.schema, args.archive_volume)

    # Validate the paths BEFORE building a client: this is pure string work, so a
    # misconfiguration should be rejected without needing workspace credentials --
    # which also makes the check testable without a mocked SDK.
    # Refuse an archive that lives under the ingest path: see the module docstring.
    if dst.rstrip("/").startswith(src.rstrip("/") + "/"):
        print(
            f"ERROR: archive {dst} is inside the Auto Loader path {src}. Every moved "
            "file would be re-parsed. Use a separate volume.",
            file=sys.stderr,
        )
        return 2

    print(f"input   : {src}")
    print(f"archive : {dst}")

    from databricks.sdk import WorkspaceClient

    w = WorkspaceClient()

    if args.reconcile_manifest:
        return reconcile_manifest(w, args, src, dst)

    ingested = ingested_basenames(w, args.warehouse_id, args.catalog, args.schema)
    print(f"bronze already holds {len(ingested)} documents")

    entries = [e for e in w.files.list_directory_contents(src) if not e.is_directory]
    movable = [e for e in entries if (e.name or "") in ingested]
    pending = len(entries) - len(movable)

    print(f"files in input volume   : {len(entries)}")
    print(f"  already ingested      : {len(movable)}  <- movable")
    print(f"  NOT yet ingested      : {pending}  <- left alone")

    if args.limit:
        movable = movable[: args.limit]
        print(f"  limited to            : {len(movable)}")

    if not args.apply:
        print("\nDRY RUN. Nothing moved. Re-run with --apply to move the files above.")
        for e in movable[:5]:
            print(f"  would move {e.name}")
        if len(movable) > 5:
            print(f"  ... and {len(movable) - 5} more")
        return 0

    def move_one(entry) -> tuple[str, Optional[str]]:
        """Copy-then-delete one file. Returns (name, error-or-None).

        Copy BEFORE delete, always: the Files API has no atomic cross-volume move,
        so an interrupted run must leave the file readable in ONE of the two
        places, never neither.
        """
        target = f"{dst}/{entry.name}"
        try:
            with w.files.download(entry.path).contents as fh:
                w.files.upload(target, fh, overwrite=True)
            w.files.delete(entry.path)
            return entry.name, None
        except Exception as exc:  # noqa: BLE001 - collected and reported
            return entry.name, str(exc)

    # Parallel because every move is pure I/O against the Files API and they are
    # independent. Serially this measured 42s per 20 files -- ~3.4 hours for a
    # 5,910-file volume, which is long enough that a transient failure halfway
    # through is a real risk.
    moved = failed = 0
    moved_names: list[str] = []
    workers = max(1, args.workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(move_one, e): e for e in movable}
        for i, fut in enumerate(as_completed(futures), 1):
            name, err = fut.result()
            if err:
                failed += 1
                print(f"  FAILED {name}: {err}", flush=True)
            else:
                moved += 1
                moved_names.append(name)
            if i % 500 == 0:
                # flush=True, because this is the whole point of printing it. A
                # 5,910-file run takes minutes, and Python buffers stdout when it
                # is redirected to a file -- so without this the progress lines
                # appear only at exit, which is exactly when they are useless.
                # The deploy scripts flush for the same reason.
                print(
                    f"  ... {i}/{len(movable)} ({moved} moved, {failed} failed)",
                    flush=True,
                )

    print(f"\nmoved {moved}, failed {failed}, left in place {pending}")
    if moved_names:
        try:
            if ensure_archived_column(w, args.warehouse_id, args.catalog, args.schema):
                mark_manifest(
                    w,
                    args.warehouse_id,
                    args.catalog,
                    args.schema,
                    moved_names,
                    archived=True,
                )
            else:
                print(f"no {MANIFEST_TABLE} in this schema; nothing to mark")
        except SystemExit:
            print(
                "the files moved, but the manifest was not marked; re-run with "
                "--reconcile-manifest --apply",
                file=sys.stderr,
            )
            raise
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
