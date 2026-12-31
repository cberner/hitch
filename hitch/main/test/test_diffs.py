import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

from django.test import SimpleTestCase

from hitch.main import diffs as diffs_module
from hitch.main.diffs import worktree_page
from hitch.main.git_support import GitCommandError
from hitch.main.test.support import _git


class WorktreeDiffTests(SimpleTestCase):
    def test_branch_diff_origin_head_beats_closer_non_default_ref(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            repo = root / "repo"
            worktree = root / "feature-worktree"
            subprocess.run(["git", "init", "--initial-branch=main", str(repo)], check=True, capture_output=True)
            tracked = repo / "example.py"
            tracked.write_text("def answer():\n    return 1\n")
            _git(repo, "add", "example.py")
            _git(repo, "commit", "-m", "initial")
            _git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")
            _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")
            _git(repo, "worktree", "add", "-b", "feature", str(worktree), "main")

            branch_file = worktree / "example.py"
            branch_file.write_text("def answer():\n    return 2\n")
            _git(worktree, "commit", "-am", "feature change")
            _git(worktree, "update-ref", "refs/remotes/origin/master", "HEAD")

            page = worktree_page(str(worktree), offset=0, char_offset=0, budget=10000, all_commits=False)
            self.assertEqual(page["base"], _git(repo, "rev-parse", "HEAD").strip())
            self.assertIn("feature change", page["commits"])

    def test_base_discovery_failures_are_distinct_from_disjoint_history(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(
                ["git", "init", "--initial-branch=master", str(repo)],
                check=True, capture_output=True,
            )
            (repo / "base.py").write_text("def base():\n    return 1\n")
            (repo / "shared.py").write_text("def shared():\n    return 0\n")
            _git(repo, "add", "base.py", "shared.py")
            _git(repo, "commit", "-m", "initial")
            _git(repo, "update-ref", "refs/remotes/origin/master", "HEAD")
            (repo / "base.py").write_text("def base():\n    return 2\n")
            _git(repo, "commit", "-am", "local change")

            real_git_output = diffs_module._git_output

            for disjoint in (False, True):
                if disjoint:
                    _git(repo, "checkout", "--orphan", "unrelated")
                    _git(repo, "commit", "-m", "Create disjoint history")
                commands = (
                    [["rev-parse", "--is-shallow-repository"]]
                    if disjoint else [["merge-base"], ["rev-list"]]
                )
                for command in commands:
                    def fake_git_output(
                        repo_arg: Path, args: list[str], *, command: list[str] = command,
                        allow_statuses: set[int] | None = None,
                    ) -> str | None:
                        if args[:len(command)] == command:
                            return None
                        return real_git_output(repo_arg, args, allow_statuses=allow_statuses)

                    with self.subTest(command=command), patch.object(
                        diffs_module, "_git_output", side_effect=fake_git_output,
                    ), self.assertRaises(GitCommandError):
                        diffs_module._history_base(repo, "master")

                self.assertEqual(diffs_module._history_base(repo, "master") is None, disjoint)

    def test_unborn_repo_still_shows_untracked_files(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            repo = Path(raw)
            subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
            (repo / "new_file.py").write_text("def created():\n    return 3\n")
            (repo / "staged.py").write_text("staged = True\n")
            _git(repo, "add", "staged.py")

            page = worktree_page(str(repo), offset=0, char_offset=0, budget=10000, all_commits=False)
            self.assertIsNone(page["base"])
            self.assertIn("+staged = True", page["staged"])
            self.assertIn("+def created():", page["untracked"])

    def test_git_output_returns_none_on_spawn_failure(self) -> None:
        with patch(
            "hitch.main.git_support.subprocess.run", side_effect=OSError("no git")
        ):
            self.assertIsNone(diffs_module._git_output(Path("/repo"), ["status"]))
