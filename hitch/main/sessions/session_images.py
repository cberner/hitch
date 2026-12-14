"""Snapshot explicitly shared images while the worker still has its checkout."""

import hashlib
import os
import re
import stat
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from django.urls import reverse
from django.utils.safestring import SafeString

from hitch.main.formatting import render_markdown
from hitch.main.runtime.codex_pool import codex_home_dir, hitch_home_dir
from hitch.main.runtime.input_images import _INPUT_IMAGE_MAX_BYTES, image_type

_MAX_SHARED_IMAGES = 16
_MAX_SHARED_IMAGE_BYTES_TOTAL = 80 * 1024 * 1024


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def snapshot_path(session_id: str, key: str) -> Path:
    return hitch_home_dir() / "session_images" / _digest(session_id) / key


def _read_source(src: str, cwd: str, session_id: str, limit: int) -> bytes | None:
    root = Path(cwd)
    path = root / src
    if not root.is_absolute() or ".." in path.parts:
        return None
    if not path.is_relative_to(root):
        if not re.fullmatch(r"[\w-]+", session_id):
            return None
        roots = (Path("/tmp") / f"hitch-{session_id}", codex_home_dir() / "generated_images" / session_id)
        if not any(path.is_relative_to(base) for base in roots):
            return None

    # Pin every parent directory to prevent a symlink swap during capture.
    with ExitStack() as stack:
        parent = None
        for part in path.parts[:-1]:
            parent = os.open(part, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, parent)
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        stack.callback(os.close, fd)
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > limit:
            return None
        with os.fdopen(fd, "rb", closefd=False) as source:
            data = source.read(limit + 1)
    return data if len(data) <= limit and image_type(data) else None


def render_shared_images(
    text: str, session_id: str, item_id: str, *, capture_cwd: str | None = None,
) -> SafeString | None:
    """Only the worker reads source paths. History resolves immutable snapshots."""
    if "![" not in text or not session_id or not item_id:
        return None
    seen: dict[str, str | None] = {}
    remaining = _MAX_SHARED_IMAGE_BYTES_TOTAL

    def snapshot_size(target: Path, src: str) -> int | None:
        limit = min(_INPUT_IMAGE_MAX_BYTES, remaining)
        try:
            info = target.stat()
        except FileNotFoundError:
            if capture_cwd is None:
                return None
            data = _read_source(src, capture_cwd, session_id, limit)
            if data is None:
                return None
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=target.parent) as staging:
                staged = Path(staging) / target.name
                staged.write_bytes(data)
                staged.replace(target)
            return len(data)
        return info.st_size if stat.S_ISREG(info.st_mode) and info.st_size <= limit else None

    def resolve(src: str) -> str | None:
        nonlocal remaining
        if src in seen:
            return seen[src]
        if len(seen) >= _MAX_SHARED_IMAGES:
            return None
        seen[src] = None
        key = _digest(f"{item_id}\0{src}")
        try:
            size = snapshot_size(snapshot_path(session_id, key), src)
        except OSError:
            return None
        if size is None:
            return None
        remaining -= size
        seen[src] = reverse("session_image", args=[session_id, key])
        return seen[src]

    html = render_markdown(text, image_url=resolve)
    return html if any(seen.values()) else None
