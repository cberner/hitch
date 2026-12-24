"""Shared low-level helpers for invoking git subprocesses.

The callers in ``diffs``, ``repos``, and ``worktrees`` choose the timeout and
handle nonzero exit codes. All commands use the same repository isolation.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


class GitCommandError(Exception):
    """Raised when a git subprocess cannot be spawned or times out."""


# Environment variables that override git's repository discovery. If the server
# was launched from a git hook (or any tool that exports these), inheriting them
# would silently redirect every ``git -C <cwd>`` call at a different repository
# than the one named on the command line.
_GIT_REPO_OVERRIDE_ENV_VARS = (
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CEILING_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_DIR",
    "GIT_INDEX_FILE",
    "GIT_NAMESPACE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
    "GIT_WORK_TREE",
)


def hermetic_git_env() -> dict[str, str]:
    """The process environment minus git's repo-discovery overrides.

    Also disables credential prompts so an unauthenticated remote operation
    fails fast instead of stalling on a hidden terminal prompt.
    """
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _GIT_REPO_OVERRIDE_ENV_VARS
    }
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def run_git(
    cwd: str | Path,
    args: list[str],
    *,
    timeout: float,
    hooks_path: Path | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Raise GitCommandError if Git cannot start or times out."""
    command = ["git"]
    if hooks_path is not None:
        command.extend(["-c", f"core.hooksPath={hooks_path}"])
    command.extend(["-C", str(cwd), *args])
    try:
        return subprocess.run(
            command,
            capture_output=True,
            check=False,
            timeout=timeout,
            env=hermetic_git_env(),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitCommandError(str(exc)) from exc


def resolved_path(path: Path) -> Path:
    """Resolve ``path`` to an absolute path, falling back to the input on error."""
    try:
        return path.resolve()
    except OSError:
        return path
