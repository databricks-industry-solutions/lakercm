"""How many synthetic documents exist, so the daily batch can stop at a cap.

The scheduled generator would otherwise grow the corpus without bound: every
document it writes stays in bronze, gold, the Lakebase copy, document_chunks and
(for the share with a planted problem) the review queue, and nothing ages them
out. Deleting from those streaming tables is not a safe age-out (a full refresh
rebuilds bronze from the input volume alone, and downstream streams don't take
deletes), so the bound is an admissions cap: a run generates at most
`cap - existing` documents, and none once the cap is reached.

`existing` counts every synthetic document ever written, by file name, from
three places, because each one misses some:

  * the manifest (archived rows included): one row per PDF, appended after the
    file is closed, but at most one batch behind when a run is killed or a flush
    raises;
  * the input volume: catches the PDFs whose rows never got flushed;
  * the archive volume: archive_ingested_documents.py moves any ingested file
    there, manifested or not, keeping its name.

The file name is the identity (docgen.file_name: ``<doc_id>-<type>.pdf``, with
doc_id ``synthetic-<seed>-NNNN``), so the union counts each document once.
Uploads through the reviewer app have other names and are not counted.

Pure functions only: the notebook does the reading and passes the names in.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence

SYNTHETIC_PREFIX = "synthetic-"

# The manifest's path columns. The generator fills both (docgen.manifest_row:
# file_path is the volume path it wrote, document_path the pipeline's dbfs:
# key), but a manifest isn't always the generator's: on a new environment
# scripts/create_semantic_layer.py creates it empty with document_path and no
# file_path (prod's is that table), and the generator's first mergeSchema
# append adds file_path. A row may also have either one null. So the cap reads
# every one of these the table has, and a row counts if any of them names it.
MANIFEST_PATH_COLUMNS = ("file_path", "document_path")


def synthetic_names(paths: Iterable[str | None]) -> set[str]:
    """The synthetic documents' file names among *paths*.

    Takes manifest file_paths (``/Volumes/.../documents_input/<name>``), volume
    listings (bare names) or document_paths (``dbfs:/Volumes/...``) alike.
    """
    names = set()
    for path in paths:
        if not path:
            continue
        name = str(path).rstrip("/").rsplit("/", 1)[-1]
        if name.startswith(SYNTHETIC_PREFIX):
            names.add(name)
    return names


def manifest_path_columns(columns: Iterable[str]) -> list[str]:
    """The MANIFEST_PATH_COLUMNS the manifest has, in that order.

    A manifest with none of them can't be counted, so this raises rather than
    count it as empty: the cap fails closed (corpus.plan).
    """
    have = set(columns)
    present = [c for c in MANIFEST_PATH_COLUMNS if c in have]
    if not present:
        raise ValueError(
            f"the manifest has none of {', '.join(MANIFEST_PATH_COLUMNS)}, so the "
            f"cap can't count it; its columns: {', '.join(sorted(have)) or 'none'}"
        )
    return present


def manifest_paths(
    rows: Iterable[Mapping[str, str | None]], columns: Sequence[str]
) -> list[str | None]:
    """Every path in *rows*, read from each of *columns* (nulls included).

    synthetic_names then reduces them to file names, so a row whose file_path
    and document_path both name its document counts once, and a row with only
    one of them still counts. *rows* are Spark Rows or dicts: item access only.
    """
    return [row[c] for row in rows for c in columns]


def listed(listdir: Callable[[str], Iterable[str]], path: str) -> list[str]:
    """The names in a volume folder, or the error that stopped the listing.

    Every error propagates, a missing folder's FileNotFoundError included. The
    foundation bundle provisions both volumes the cap counts (documents_input
    and documents_archive), so a root that can't be listed is a misconfigured
    or unmounted volume, not an empty one. Counting it as empty would let the
    cap admit documents it never checked; raising stops the run in
    corpus.plan, before any scenario is built or file written.
    """
    return list(listdir(path))


def existing_count(
    manifest_paths: Iterable[str | None], *listings: Iterable[str | None]
) -> int:
    """Distinct synthetic documents across the manifest and volume listings."""
    names = synthetic_names(manifest_paths)
    for listing in listings:
        names |= synthetic_names(listing)
    return len(names)


def plan(
    count: int, cap: int | None, count_existing: Callable[[], int]
) -> tuple[int, int | None]:
    """(documents this run may write, documents that exist) under *cap*.

    With no cap nothing is counted, and `existing` is None. With one, an error
    from *count_existing* propagates: the run stops before writing anything,
    rather than generating past a cap it couldn't check.
    """
    if cap is None:
        return count, None
    existing = count_existing()
    return admitted(count, existing, cap), existing


NO_CAP = "off"


def parse_cap(value: str | None) -> int | None:
    """A cap widget's value: blank or "off" means no cap; else a count >= 0.

    "off" exists so a target can switch the cap off with a real value: the
    bundle's dev target sets it (synthetic_data_jobs.yml), not an empty string.
    """
    value = (value or "").strip()
    if not value or value.lower() == NO_CAP:
        return None
    cap = int(value)
    if cap < 0:
        raise ValueError(f"cap must be 0 or more, not {cap}")
    return cap


def admitted(requested: int, existing: int, cap: int | None) -> int:
    """How many of *requested* documents a run may write under *cap*.

    Computed before any scenario is built, so a trimmed run is still a normal
    draw of that size and review_share holds for it.
    """
    if cap is None:
        return requested
    return max(0, min(requested, cap - existing))
