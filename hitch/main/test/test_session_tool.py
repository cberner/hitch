import json
import tempfile
from pathlib import Path
from typing import Any, override
from unittest.mock import patch

from django.test import TestCase, override_settings

from hitch.main.models import Project, SessionMetadata
from hitch.main.runtime import daemon_client, rollout, session_tool
from hitch.main.runtime.codex_tools import ToolContext, handle_dynamic_tool_call
from hitch.main.test.support import _git, _init_repo
from hitch.main.test.test_rollout import _line


class SessionToolTests(TestCase):
    @override
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "session.jsonl"
        self.project = Project.objects.create(name="Shared")
        self.caller = SessionMetadata.objects.create(project=self.project, thread_id="caller")
        self.peer = SessionMetadata.objects.create(
            project=self.project, thread_id="peer", codex_path=str(self.path), cwd=str(self.root), codex_name="Peer",
        )

    def call(self, action: str, *, ok: bool = True, **args: Any) -> dict[str, Any]:
        response = handle_dynamic_tool_call(
            {"tool": "session", "arguments": {"action": action, **args}}, ToolContext("/unused", "caller"),
        )
        body = response["contentItems"][0]["text"]
        self.assertEqual(response["success"], ok, body)
        result: dict[str, Any] = json.loads(body) if ok else {}
        return result

    def test_project_visibility_and_validation(self) -> None:
        excluded: list[tuple[str, dict[str, Any]]] = [
            ("hidden", {"codex_thread_source": "subagent", "project": self.project}),
            ("other", {"project": Project.objects.create(name="Other")}),
            ("archived", {"project": self.project, "codex_archived": True}),
            ("unassigned", {}),
        ]
        for thread, fields in excluded:
            SessionMetadata.objects.create(thread_id=thread, **fields)
            for action in ("read", "get_worktree"):
                self.call(action, session_id=thread, ok=False)
        page = self.call("list", limit=1)
        self.assertEqual(page["total"], 2)
        self.assertEqual(page["sessions"][0]["name"], "Peer")
        self.assertEqual(self.call("list", **page["next"])["sessions"][0]["session_id"], "caller")
        self.call("rename", session_id="peer", name="Other", ok=False)
        self.call("read", session_id="", ok=False)
        self.call("read", limit=False, ok=False)
        self.call("read", offset="1", ok=False)
        self.call("read", limit=0, ok=False)
        self.call("read", session_id="peer", ok=False)
        self.call("get_worktree", session_id="peer", ok=False)
        self.call("get_worktree", offset=-1, ok=False)
        self.call("get_worktree", all_commits="yes", ok=False)
        self.call("get_worktree", cwd="/tmp", ok=False)
        self.call("list", host="remote", ok=False)
        self.call("unknown", ok=False)
        SessionMetadata.objects.filter(pk=self.caller.pk).update(project=None)
        self.call("list", ok=False)

    def test_transcript_slices_exclude_internal_activity_and_preserve_long_messages(self) -> None:
        self.path.write_text("\n".join([
            _line("event_msg", {"type": "user_message", "message": "Hello"}),
            _line("event_msg", {"type": "agent_reasoning", "text": "private"}),
            _line("response_item", {"type": "message", "role": "developer", "content": [{"text": "private"}]}),
            _line("event_msg", {"type": "item_completed", "item": {"type": "Plan", "text": "Next"}}),
            _line("event_msg", {"type": "item_completed", "item": {
                "type": "AgentMessage", "content": [{"type": "text", "text": "Reply"}],
            }}),
            _line("response_item", {"type": "message", "role": "assistant",
                                    "content": [{"type": "output_text", "text": "Reply"}]}),
        ]))
        result = self.call("read", session_id="peer")
        self.assertEqual([m["text"] for m in result["messages"]], ["Hello", "Next", "Reply"])
        self.assertIsNone(result["next"])
        self.assertEqual(self.call("read", session_id="peer", offset=-1)["messages"][0]["text"], "Reply")
        with patch.object(session_tool, "_PAGE_CHARS", 3):
            first = self.call("read", session_id="peer", limit=1)
            second = self.call("read", session_id="peer", limit=1, **first["next"])
            self.assertEqual(second["messages"][0]["text"], "lo")
            self.assertEqual(second["next"]["offset"], 1)

    def test_worktree_separates_committed_staged_unstaged_and_untracked(self) -> None:
        repo = self.root
        _init_repo(repo)
        _git(repo, "checkout", "-b", "topic")
        path = repo / "README.md"
        path.write_text("committed\n")
        _git(repo, "commit", "-am", "Topic change")
        path.write_text("staged\n")
        _git(repo, "add", ".")
        path.write_text("unstaged\n")
        (repo / "extra").write_text("new file\n")
        before = _git(repo, "status", "--porcelain")
        page = self.call("get_worktree", session_id="peer")
        self.assertEqual(page["base"], _git(repo, "rev-parse", "master"))
        self.assertIn("Topic change", page["commits"])
        self.assertNotIn("initial", page["commits"])
        history = self.call("get_worktree", session_id="peer", all_commits=True)
        self.assertIn("initial", history["commits"])
        self.assertIn("+committed", page["commits"])
        self.assertIn("+staged", page["staged"])
        self.assertIn("+unstaged", page["unstaged"])
        self.assertIn("+new file", page["untracked"])
        self.assertIsNone(page["next"])
        with patch.object(session_tool, "_PAGE_CHARS", 100):
            fields = ("staged", "unstaged", "untracked", "commits")
            reconstructed = dict.fromkeys(fields, "")
            cursor: dict[str, Any] = {}
            for _ in range(20):
                part = self.call("get_worktree", session_id="peer", **cursor)
                for field in fields:
                    reconstructed[field] += part.get(field, "")
                if not part["next"]:
                    break
                cursor = part["next"]
            self.assertEqual(reconstructed, {key: page[key] for key in fields})
        self.assertEqual(_git(repo, "status", "--porcelain"), before)

    def test_unborn_and_long_history(self) -> None:
        _git(self.root, "init", "--initial-branch=main")
        (self.root / "file").write_text("before first commit")
        _git(self.root, "add", ".")
        tree = self.call("get_worktree", session_id="peer")
        self.assertIsNone(tree["head"])
        self.assertIn("+before first commit", tree["staged"])
        for index in range(11):
            _git(self.root, "commit", "--allow-empty", "-m", f"change {index}")
        first = self.call("get_worktree", session_id="peer")
        self.assertIn("change 10", first["commits"])
        self.assertNotIn("change 0", first["commits"])
        last = self.call("get_worktree", session_id="peer", **first["next"])
        self.assertIn("change 0", last["commits"])
        self.assertIsNone(last["next"])

    @override_settings(HITCH_HOSTS=["local", "remote"], HITCH_DAEMONS={"remote": "x" * 48})
    def test_remote_access_rechecks_owner_and_project(self) -> None:
        self.path.write_text(_line("event_msg", {"type": "user_message", "message": "Hello"}))
        SessionMetadata.objects.filter(pk=self.peer.pk).update(host_id="remote")
        self.assertEqual(self.call("list")["sessions"][0]["host"], "remote")
        body = json.dumps({"caller": "caller", "args": {"action": "read", "session_id": "peer"}}).encode()
        with patch.object(daemon_client, "post", side_effect=OSError), patch.object(
            rollout, "conversation_entries",
        ) as read:
            self.call("read", session_id="peer", ok=False)
            read.assert_not_called()
        self.assertIn("error", json.loads(session_tool.owner_request("local", body, route=True)))
        with override_settings(HITCH_HOST_ID="remote"):
            self.assertIn("error", json.loads(session_tool.owner_request("remote", body)))
            self.assertEqual(json.loads(session_tool.owner_request("local", body))["messages"][0]["text"], "Hello")
            SessionMetadata.objects.filter(pk=self.peer.pk).update(project=None)
            self.assertIn("error", json.loads(session_tool.owner_request("local", body)))
