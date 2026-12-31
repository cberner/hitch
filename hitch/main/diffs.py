"""Read paginated worktree patches and commit history for the session tool."""

import difflib
from pathlib import Path
from typing import Any

from .git_support import GitCommandError, run_git

_GIT_TIMEOUT_SECONDS = 3
_MAX_UNTRACKED_FILE_BYTES = 200_000
_BRANCH_DIFF_DEFAULT_REF = "refs/remotes/origin/HEAD"
_BRANCH_DIFF_FALLBACK_REFS = (
    "refs/remotes/origin/main",
    "refs/remotes/origin/master",
)
_DIFF_ARGS = [
    "diff",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--ignore-submodules=none",
    "--submodule=short",
    "--find-renames",
    "--src-prefix=a/",
    "--dst-prefix=b/",
]


def worktree_page(
    cwd: str, *, offset: int, char_offset: int, budget: int, all_commits: bool,
) -> dict[str, Any]:
    """Page dirty patches followed by batches of commits, newest first."""
    if not cwd:
        raise GitCommandError("Missing worktree")
    repo = _repo_root(Path(cwd))
    head = _required_git_output(repo, ["rev-parse", "--verify", "--quiet", "HEAD"], allow_statuses={0, 1}).strip()
    branch = _required_git_output(repo, ["symbolic-ref", "--short", "-q", "HEAD"], allow_statuses={0, 1}).strip()
    base = _history_base(repo, branch) if head else None
    result: dict[str, Any] = {"head": head or None, "branch": branch or None, "base": base, "next": None}
    end = char_offset + budget

    def append(key: str, text: str) -> bool:
        nonlocal char_offset, budget
        chunk = text[char_offset:char_offset + budget]
        result[key] = result.get(key, "") + chunk
        if char_offset + budget < len(text):
            result["next"] = {"offset": offset, "char_offset": end}
            return False
        char_offset = max(0, char_offset - len(text))
        budget -= len(chunk)
        return True

    if not offset:
        if not append("staged", _required_git_output(repo, [*_DIFF_ARGS, "--cached", "--"])):
            return result
        if not append("unstaged", _required_git_output(repo, [*_DIFF_ARGS, "--"])):
            return result
        result["untracked"] = ""
        for path in _untracked_paths(repo):
            if not append("untracked", _synthetic_new_file_diff(repo, path) + "\n"):
                return result

    result["commits"] = ""
    if head:
        revision = f"{base}..{head}" if base and not all_commits else head
        commits = _required_git_output(repo, [
            "rev-list", "--max-count=11", f"--skip={offset}", revision, "--",
        ]).splitlines()
        if commits:
            patches = _required_git_output(repo, [
                "log", "--no-walk=unsorted", "--format=medium", "--diff-merges=first-parent",
                "-p", *_DIFF_ARGS[1:], *commits[:10], "--",
            ])
            if append("commits", patches) and len(commits) > 10:
                result["next"] = {"offset": offset + 10}
    return result


def _history_base(repo: Path, branch: str) -> str | None:
    # origin/HEAD is authoritative: if it shares history with HEAD, diff against
    # that merge-base outright. Otherwise fall back to the closest merge-base
    # among the well-known remote default branches.
    fallback_ref = None
    closest_merge_base = None
    closest_distance = None
    for index, base_ref in enumerate(
        (_BRANCH_DIFF_DEFAULT_REF, *_BRANCH_DIFF_FALLBACK_REFS)
    ):
        if not _ref_exists(repo, base_ref):
            continue
        if fallback_ref is None:
            fallback_ref = base_ref
        # No common ancestor is a valid result; failed reads must be retried.
        merge_base = _required_git_output(
            repo, ["merge-base", "HEAD", base_ref], allow_statuses={0, 1}
        )
        merge_base = merge_base.strip()
        if not merge_base:
            continue
        if index == 0:
            return merge_base
        distance = _commit_distance_from_head(repo, merge_base)
        if closest_distance is None or distance < closest_distance:
            closest_merge_base = merge_base
            closest_distance = distance
    if closest_merge_base is not None:
        return closest_merge_base
    # A shallow clone may lack the merge base even for related histories.
    if fallback_ref:
        return fallback_ref if _is_shallow_repo(repo) else None
    for name in ("main", "master"):
        ref = f"refs/heads/{name}"
        if name != branch and _ref_exists(repo, ref):
            base = _required_git_output(repo, ["merge-base", "HEAD", ref], allow_statuses={0, 1}).strip()
            if base:
                return base
    return None


def _ref_exists(repo: Path, ref: str) -> bool:
    output = _required_git_output(
        repo, ["rev-parse", "--verify", "--quiet", ref], allow_statuses={0, 1},
    )
    return bool(output.strip())


def _is_shallow_repo(repo: Path) -> bool:
    output = _required_git_output(repo, ["rev-parse", "--is-shallow-repository"]).strip()
    if output not in {"true", "false"}:
        raise GitCommandError("Invalid shallow repository status")
    return output == "true"


def _commit_distance_from_head(repo: Path, commit: str) -> int:
    output = _required_git_output(repo, ["rev-list", "--count", f"{commit}..HEAD"])
    try:
        return int(output.strip())
    except ValueError as exc:
        raise GitCommandError("Invalid commit distance") from exc


def _repo_root(cwd: Path) -> Path:
    output = _required_git_output(cwd, ["rev-parse", "--show-toplevel"])
    root = output.strip()
    if not root:
        raise GitCommandError("Repository root unavailable")
    return Path(root)


def _required_git_output(cwd: Path, args: list[str], *, allow_statuses: set[int] | None = None) -> str:
    output = _git_output(cwd, args, allow_statuses=allow_statuses)
    if output is None:
        raise GitCommandError("Unable to read repository")
    return output


def _git_output(cwd: Path, args: list[str], *, allow_statuses: set[int] | None = None) -> str | None:
    statuses = allow_statuses or {0}
    try:
        result = run_git(cwd, args, timeout=_GIT_TIMEOUT_SECONDS)
    except GitCommandError:
        return None
    if result.returncode not in statuses:
        return None
    return result.stdout.decode("utf-8", errors="replace")


def _untracked_paths(repo: Path) -> list[str]:
    raw = _required_git_output(repo, ["ls-files", "--others", "--exclude-standard", "-z"])
    return [p for p in raw.split("\0") if p]


def _synthetic_new_file_diff(repo: Path, relpath: str) -> str:
    if "\n" in relpath or "\r" in relpath:
        return ""
    path = repo / relpath
    if path.is_symlink():
        return _synthetic_notice_diff(relpath, "Symlink not shown")
    if not path.is_file():
        return ""
    with path.open("rb") as fh:
        data = fh.read(_MAX_UNTRACKED_FILE_BYTES + 1)
    if b"\0" in data:
        return _synthetic_notice_diff(relpath, "Binary file not shown")
    clipped = len(data) > _MAX_UNTRACKED_FILE_BYTES
    text = data[:_MAX_UNTRACKED_FILE_BYTES].decode("utf-8", errors="replace")
    # Only LF separates git patch lines. Embedded Unicode separators are content.
    lines = _split_diff_lines(text)
    file_ends_with_newline = text.endswith("\n")
    if clipped:
        lines.append("File preview truncated")
    body = list(
        difflib.unified_diff(
            [],
            lines,
            fromfile="/dev/null",
            tofile=f"b/{relpath}",
            lineterm="",
        )
    )
    if lines and not clipped and not file_ends_with_newline:
        body.append("\\ No newline at end of file")
    return "\n".join([f"diff --git a/{relpath} b/{relpath}", "new file mode 100644", *body])


def _synthetic_notice_diff(relpath: str, message: str) -> str:
    return (
        f"diff --git a/{relpath} b/{relpath}\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        f"+++ b/{relpath}\n"
        "@@ -0,0 +1 @@\n"
        f"+{message}"
    )


def _split_diff_lines(text: str) -> list[str]:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        # ``text`` is newline-terminated; the split's trailing empty element is
        # not a real line.
        lines.pop()
    return [line[:-1] if line.endswith("\r") else line for line in lines]
