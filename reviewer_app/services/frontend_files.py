"""Serve the built single-page frontend without leaving its folder.

main.py's catch-all route hands every path the API doesn't own to
`frontend_response`. A path that names a file under the frontend's `dist/`
gets that file. Any other path inside the folder is a client-side route and
gets index.html, so a reload on /documents/123 still opens the app.

A path that would read outside the folder gets a 404 and nothing is opened:
an absolute path, a `..` segment, a NUL byte, or anything that resolves
outside the root once symlinks are followed. The check compares the resolved
path with the resolved root plus a separator, so a sibling folder whose name
starts with the root's ("dist-old") is outside too.

The earlier check (pathlib `resolve()`, then `str(requested).startswith(root)`)
touched the file system before it checked, and its prefix test let such a
sibling through (CodeQL py/path-injection).
"""

from __future__ import annotations

import os
from typing import Optional, Union

from fastapi import HTTPException
from fastapi.responses import FileResponse

INDEX_FILE = "index.html"


class OutsideFrontendRoot(Exception):
    """The requested path would read outside the frontend root."""


def resolve_frontend_file(
    root: Union[str, os.PathLike], full_path: str
) -> Optional[str]:
    """Return the real path of the file `full_path` names under `root`.

    Returns None when the path stays inside the root but names no file (a
    client-side route, a folder, the root itself): the caller serves
    index.html. Raises OutsideFrontendRoot for anything that would leave the
    root; the caller answers 404.
    """
    if "\x00" in full_path or os.path.isabs(full_path):
        raise OutsideFrontendRoot("absolute path or NUL byte")
    if ".." in full_path.replace("\\", "/").split("/"):
        raise OutsideFrontendRoot("dot-dot segment")

    real_root = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(real_root, full_path))
    if candidate == real_root:
        return None
    if not candidate.startswith(real_root + os.sep):
        raise OutsideFrontendRoot("resolves outside the root")
    if os.path.isfile(candidate):
        return candidate
    return None


def frontend_response(root: Union[str, os.PathLike], full_path: str) -> FileResponse:
    """The catch-all route's answer: the file, index.html, or a 404."""
    try:
        found = resolve_frontend_file(root, full_path)
    except OutsideFrontendRoot:
        raise HTTPException(status_code=404)
    if found is None:
        return FileResponse(os.path.join(os.path.realpath(root), INDEX_FILE))
    return FileResponse(found)
