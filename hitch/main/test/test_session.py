import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

from django.http import HttpResponse
from django.template.loader import render_to_string
from django.test import Client, TestCase
from django.urls import reverse
from django.utils import timezone
from openai_codex.generated.v2_all import ReasoningThreadItem

from hitch.main import caches
from hitch.main.management.commands.codex_worker import _commit_terminal_status
from hitch.main.models import (
    CodexInstance,
    Project,
    SessionMetadata,
    SessionPullRequest,
)
from hitch.main.runtime import codex_events
from hitch.main.sessions.entry_render import tool_call_detail, tool_call_status
from hitch.main.sessions.session_pr import _registered_pr_url
from hitch.main.test.support import (
    _make_project,
    _rollout_line,
    _seed_cookies,
)

# Used for active-worker rendering tests so the session view's
# ``reconcile_dead`` sweep doesn't mark the row failed before the assertions
# run; the current process pid is by definition alive.
_LIVE_PID = os.getpid()


def _worker_is_live_for_test(instance: CodexInstance) -> bool:
    return instance.pid == _LIVE_PID


def _root(item: Any) -> SimpleNamespace:
    """Wrap an item to look like a pydantic RootModel from the codex SDK."""
    return SimpleNamespace(root=item)


def _user_message(*texts: str) -> SimpleNamespace:
    return _root(
        SimpleNamespace(
            type="userMessage",
            content=[_root(SimpleNamespace(type="text", text=t)) for t in texts],
        )
    )


def _agent_message(
    text: str,
    phase: str | None = None,
    memory_citation: SimpleNamespace | dict[str, object] | None = None,
) -> SimpleNamespace:
    # The SDK surfaces phase as a MessagePhase enum (with `.value`); mirror
    # that shape so tests match production deserialization.
    phase_obj = SimpleNamespace(value=phase) if phase is not None else None
    return _root(
        SimpleNamespace(
            type="agentMessage",
            text=text,
            phase=phase_obj,
            memory_citation=memory_citation,
        )
    )


def _command(command: str, status: str = "completed") -> SimpleNamespace:
    return _root(
        SimpleNamespace(
            type="commandExecution",
            command=command,
            status=SimpleNamespace(value=status),
        )
    )


def _reasoning(text: str) -> SimpleNamespace:
    return _root(
        ReasoningThreadItem(
            id="reasoning-item",
            type="reasoning",
            summary=[text],
            content=[],
        )
    )


def _web_search(query: str) -> SimpleNamespace:
    return _root(SimpleNamespace(type="webSearch", query=query))


def _tool_call(item_type: str) -> SimpleNamespace:
    return _root(SimpleNamespace(type=item_type))


def _mcp_tool_call(
    server: str,
    tool: str,
    result: object | None = None,
) -> SimpleNamespace:
    return _root(
        SimpleNamespace(
            type="mcpToolCall",
            server=server,
            tool=tool,
            result=result,
            status=SimpleNamespace(value="completed"),
        )
    )


def _turn(items: list[SimpleNamespace], started_at: int | None = 1700000000) -> SimpleNamespace:
    return SimpleNamespace(items=items, started_at=started_at)


def _thread(turns: list[SimpleNamespace], **overrides: object) -> SimpleNamespace:
    defaults: dict[str, object] = {
        "id": "thread-1",
        "name": "Sample session",
        "preview": "first message",
        "cwd": "/tmp/repo",
        "updated_at": 1700000000,
        "turns": turns,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _write_rollout_tempfile(lines: list[str], *, binary: bytes | None = None) -> Path:
    if binary is not None:
        with tempfile.NamedTemporaryFile(prefix="rollout-", suffix=".jsonl", mode="wb", delete=False) as fh:
            fh.write(binary)
            return Path(fh.name)
    with tempfile.NamedTemporaryFile(prefix="rollout-", suffix=".jsonl", mode="w", delete=False) as fh:
        fh.write("\n".join(lines))
        if lines:
            fh.write("\n")
        return Path(fh.name)


def _patch_thread(test: TestCase, mock_codex: MagicMock, thread: SimpleNamespace) -> None:
    client = mock_codex.return_value.__enter__.return_value
    client._client.thread_read.return_value.thread = thread


def _clear_models_cache() -> None:
    with caches._MODELS_REFRESH_LOCK:
        caches._MODELS_CACHE_VALUE = {}
        caches._MODELS_CACHE_FETCHED_AT = {}
        caches._MODELS_REFRESH_IN_FLIGHT = set()


def _seed_models_cache(models: list[SimpleNamespace]) -> None:
    with caches._MODELS_REFRESH_LOCK:
        caches._MODELS_CACHE_VALUE[False] = list(models)
        caches._MODELS_CACHE_FETCHED_AT[False] = timezone.now()
        caches._MODELS_REFRESH_IN_FLIGHT.discard(False)


def _make_rollout(test: TestCase, lines: list[str], *, binary: bytes | None = None) -> Path:
    path = _write_rollout_tempfile(lines, binary=binary)
    test.addCleanup(path.unlink, missing_ok=True)
    return path


def _get_session(client: Client, session_id: str = "thread-1") -> HttpResponse:
    response = client.get(reverse("session", kwargs={"session_id": session_id}))
    assert isinstance(response, HttpResponse)
    return response


class PrUrlDetectionTests(TestCase):
    def test_registered_repo_and_number_identity(self) -> None:
        record = SessionPullRequest(
            state={
                "pr_handoff": {
                    "repository_full_name": "cberner/hitch",
                    "pr_number": 94,
                }
            },
        )

        self.assertEqual(
            _registered_pr_url(record),
            "https://github.com/cberner/hitch/pull/94",
        )

class SessionViewTests(TestCase):
    @override
    def setUp(self) -> None:
        super().setUp()
        patcher = patch(
            "hitch.main.runtime.codex_pool.worker_is_alive",
            side_effect=_worker_is_live_for_test,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(_clear_models_cache)

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/tmp/repo")])
    @patch("hitch.main.views.common.Codex")
    def test_btw_opens_editable_side_question_without_steering(
        self, codex: MagicMock, discover: MagicMock,
    ) -> None:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import Route, sync_playwright

        path = _make_rollout(self, [])
        _patch_thread(self, codex, _thread([], path=str(path)))
        CodexInstance.objects.create(thread_id="thread-1", status=CodexInstance.STATUS_RUNNING, pid=_LIVE_PID)
        response = _get_session(self.client)
        dialog_url = cast(Any, response).context["btw_url"]
        dialog = self.client.get(dialog_url)
        requests: list[str] = []

        def serve(route: Route) -> None:
            url = urlparse(route.request.url)
            if "/assets/" in url.path:
                name = url.path.split("/assets/")[1]
                route.fulfill(body=render_to_string("assets/" + name), content_type=(
                    "text/css" if name.endswith(".css") else "text/javascript"
                ))
            elif "/static/" in url.path:
                route.fulfill(path=str(Path(__file__).parent.parent / url.path.lstrip("/")))
            else:
                requests.append(route.request.method)
                page_html = dialog if url.path == reverse("new_session") else response
                route.fulfill(content_type="text/html", body=page_html.content)

        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"playwright browser unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 375, "height": 812})
                page.add_init_script("window.EventSource = class { addEventListener() {} close() {} };")
                page.route("**/*", serve)
                page.goto("http://testserver" + reverse("session", args=["thread-1"]))
                draft = page.locator("[data-composer-input]")
                draft.fill("Main chat draft")
                page.locator("[data-slash-trigger]").click()
                self.assertEqual(page.locator("[data-slash-menu] [role=menuitem]").count(), 1)
                page.locator("[data-slash-btw]").click()
                prompt = page.locator("#new-session-prompt")
                self.assertIn(str(path), prompt.input_value())
                self.assertTrue(prompt.evaluate("el => el === document.activeElement"))
                page.locator("[data-new-session-submit]").click()
                self.assertEqual(prompt.evaluate("el => el.validationMessage"), "Enter your question.")
                page.keyboard.type("Why?")
                self.assertTrue(prompt.input_value().endswith("Question: Why?"))
                page.get_by_role("link", name="Cancel", exact=True).click()
                self.assertEqual(draft.input_value(), "Main chat draft")
                draft.fill("/BTW How & why?\nMore #1")
                page.locator("[data-composer-submit]").click()
                self.assertTrue(prompt.input_value().endswith("Question: How & why?\nMore #1"))
                self.assertNotIn("POST", requests)
            finally:
                browser.close()

    @patch(
        "hitch.main.repos.discover_repos",
        return_value=[Path("/tmp/other"), Path("/tmp/hitch")],
    )
    @patch("hitch.main.views.common.Codex")
    def test_action_menu_prefers_hitch_project_for_debug_chat_link(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        session_project = _make_project(name="Other", repo_path="/tmp/other", auto_pr_mode=Project.AUTO_PR_ON)
        hitch_project = _make_project(repo_path="/tmp/hitch")
        SessionMetadata.objects.create(thread_id="thread-1", cwd="/tmp/other", project=session_project)
        thread = _thread([_turn([_user_message("hi")])], cwd="/tmp/other")
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        debug_url = cast(str, cast(Any, response).context["debug_chat_url"])
        query = parse_qs(urlparse(debug_url).query)
        self.assertEqual(query["project"], [str(hitch_project.pk)])
        self.assertNotEqual(query["project"], [str(session_project.pk)])
        self.assertContains(response, "data-slash-btw", count=1)
        btw_url = cast(str, cast(Any, response).context["btw_url"])
        query = parse_qs(urlparse(btw_url).query)
        self.assertEqual(query["project"], [str(session_project.pk)])
        self.assertIn("http://testserver/sessions/thread-1/", query["prompt"][0])
        self.assertTrue(query["prompt"][0].endswith("Question: "))
        dialog = self.client.get(btw_url)
        self.assertEqual(dialog.context["initial_new_session_prompt"], query["prompt"][0])
        self.assertEqual(dialog.context["new_session_cancel_url"], reverse("session", args=["thread-1"]))
        self.assertFalse(dialog.context["current_new_session_auto_pr"])

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/tmp/other")])
    @patch("hitch.main.views.common.Codex")
    def test_action_menu_ignores_undiscovered_hitch_project_for_debug_chat_link(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        session_project = _make_project(name="Other", repo_path="/tmp/other")
        hitch_project = _make_project(name="Hitch", repo_path="/tmp/missing-hitch")
        SessionMetadata.objects.create(thread_id="thread-1", cwd="/tmp/other", project=session_project)
        thread = _thread([_turn([_user_message("hi")])], cwd="/tmp/other")
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        debug_url = cast(str, cast(Any, response).context["debug_chat_url"])
        query = parse_qs(urlparse(debug_url).query)
        self.assertEqual(query["project"], [str(session_project.pk)])
        self.assertNotEqual(query["project"], [str(hitch_project.pk)])

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/tmp/repo")])
    @patch("hitch.main.views.common.Codex")
    def test_action_menu_includes_cwd_for_bare_repo_debug_chat_link(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        _make_project(name="Other", repo_path="/tmp/repo")
        SessionMetadata.objects.create(thread_id="thread-1", cwd="/tmp/repo", project_cleared=True)
        thread = _thread([_turn([_user_message("hi")])], cwd="/tmp/repo")
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        debug_url = cast(str, cast(Any, response).context["debug_chat_url"])
        query = parse_qs(urlparse(debug_url).query)
        self.assertNotIn("project", query)
        self.assertEqual(query["cwd"], ["/tmp/repo"])
        btw_url = cast(str, cast(Any, response).context["btw_url"])
        query = parse_qs(urlparse(btw_url).query)
        self.assertNotIn("project", query)
        self.assertEqual(query["cwd"], ["/tmp/repo"])

    @patch("hitch.main.views.common.Codex")
    def test_set_session_project_moves_and_clears_project(self, mock_codex: MagicMock) -> None:
        project = _make_project(repo_path="/tmp/repo")
        thread = _thread([_turn([_user_message("hi")])])
        _patch_thread(self, mock_codex, thread)

        response = self.client.post(
            reverse("set_session_project", kwargs={"session_id": "thread-1"}),
            data={"project": str(project.pk)},
        )

        self.assertEqual(response.status_code, 302)
        metadata = SessionMetadata.objects.get(thread_id="thread-1")
        self.assertEqual(metadata.project, project)
        self.assertEqual(metadata.cwd, "/tmp/repo")
        self.assertFalse(metadata.project_cleared)

        response = self.client.post(
            reverse("set_session_project", kwargs={"session_id": "thread-1"}),
            data={"project": ""},
        )

        self.assertEqual(response.status_code, 302)
        metadata.refresh_from_db()
        self.assertIsNone(metadata.project)
        self.assertTrue(metadata.project_cleared)

    @patch("hitch.main.views.common.Codex")
    def test_next_message_model_comes_only_from_resumed_thread(self, mock_codex: MagicMock) -> None:
        client = mock_codex.return_value.__enter__.return_value
        client._client.thread_read.return_value = SimpleNamespace(
            thread=_thread([_turn([_user_message("hi")])]),
            reasoning_effort=SimpleNamespace(value="medium"),
        )
        _seed_cookies(self.client, hitch_model="gpt-stale")

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, ">model<")
        self.assertContains(response, 'data-next-message-value>Unknown</span>')
        self.assertNotContains(response, 'data-next-message-value>gpt-stale</span>')

    @patch("hitch.main.views.common.Codex")
    def test_archived_session_menu_offers_unarchive(self, mock_codex: MagicMock) -> None:
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        rollout_path = Path(temp_dir.name) / "archived_sessions" / "2026" / "05" / "15" / "rollout-thread-1.jsonl"
        rollout_path.parent.mkdir(parents=True)
        rollout_path.write_text(_rollout_line("event_msg", {"type": "user_message", "message": "hi"}) + "\n")
        thread = _thread(
            [_turn([_user_message("hi")])],
            path=str(rollout_path),
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'name="archived" value="false"')
        self.assertContains(response, 'role="menuitem">Unarchive</button>')
        self.assertNotContains(response, 'role="menuitem">Archive</button>')

    @patch("hitch.main.views.common.Codex")
    def test_sdk_memory_citation_renders_details(self, mock_codex: MagicMock) -> None:
        memory_citation = SimpleNamespace(
            entries=[
                SimpleNamespace(
                    path="MEMORY.md",
                    line_start=1,
                    line_end=2,
                    note="project convention",
                )
            ],
            thread_ids=["019cc2ea-1dff-7902-8d40-c8f6e5d83cc4"],
        )
        thread = _thread(
            [
                _turn(
                    [
                        _user_message("Use prior context"),
                        _agent_message(
                            "Applied the remembered convention.",
                            memory_citation=memory_citation,
                        ),
                    ]
                )
            ]
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Applied the remembered convention.")
        # 1 file-line entry + 1 prior-session id; both render in the popover,
        # so the summary count must include both kinds.
        self.assertContains(response, "Memories used: 2")
        self.assertContains(response, "MEMORY.md:1-2")
        self.assertContains(response, "project convention")
        self.assertContains(response, "019cc2ea-1dff-7902-8d40-c8f6e5d83cc4")
        script = self.client.get(reverse("session_asset", args=["session.js"]))
        self.assertContains(script, "function renderMemoryCitation")
        self.assertContains(script, "item.memoryCitation || item.memory_citation")


class RolloutFileViewTests(TestCase):
    """When ``thread.path`` points at a rollout file, the view parses it
    directly to recover the commandExecution items codex strips from
    ``thread/read``; failure modes (missing, malformed, empty, or
    contentless rollouts) fall back to the SDK-derived entries instead of
    bubbling the error to the response.
    """

    @patch("hitch.main.views.common.Codex")
    def test_rollout_memory_citation_renders_details(self, mock_codex: MagicMock) -> None:
        raw_text = (
            "Used prior context."
            "<oai-mem-citation>"
            "<citation_entries>\n"
            "MEMORY.md:3-4|note=[repo preference]\n"
            "</citation_entries>\n"
            "<rollout_ids>\n"
            "019cc2ea-1dff-7902-8d40-c8f6e5d83cc4\n"
            "</rollout_ids>"
            "</oai-mem-citation>"
        )
        rollout_lines = [
            _rollout_line("event_msg", {"type": "user_message", "message": "remember?"}),
            _rollout_line(
                "response_item",
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": raw_text}],
                },
            ),
        ]
        rollout_path = _make_rollout(self, rollout_lines)
        _patch_thread(self, mock_codex, _thread([], path=str(rollout_path)))

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Used prior context.")
        # 1 file-line entry + 1 prior-session id; both render in the popover,
        # so the summary count must include both kinds.
        self.assertContains(response, "Memories used: 2")
        self.assertContains(response, "MEMORY.md:3-4")
        self.assertContains(response, "repo preference")
        self.assertNotContains(response, "oai-mem-citation")

    @patch("hitch.main.views.common.Codex")
    def test_rejected_command_renders_approval_choice(self, mock_codex: MagicMock) -> None:
        rejection = (
            "exec_command failed for `/bin/bash -lc 'printf Reason: command && git push origin master'`: "
            'CreateProcess { message: "Rejected(\\"This action was rejected'
            "\\\\nReason: Pushing directly to origin/master is risky."
            '\\\\nStop and request user input.\\\\")" }'
        )
        rollout_lines = [
            _rollout_line("event_msg", {"type": "user_message", "message": "push it"}),
            _rollout_line(
                "response_item",
                {
                    "type": "function_call",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "git push origin master"}),
                    "call_id": "push",
                },
            ),
            _rollout_line(
                "response_item",
                {
                    "type": "function_call_output",
                    "call_id": "push",
                    "output": rejection,
                },
            ),
            _rollout_line(
                "event_msg",
                {
                    "type": "agent_message",
                    "message": "Please confirm explicitly.",
                    "phase": "final_answer",
                },
            ),
        ]
        rollout_path = _make_rollout(self, rollout_lines)
        _patch_thread(self, mock_codex, _thread([], path=str(rollout_path)))

        response = _get_session(self.client)
        body = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Approval declined")
        self.assertContains(response, "git push origin master")
        self.assertContains(response, "Pushing directly to origin/master is risky.")
        self.assertNotContains(response, "I explicitly approve")
        self.assertNotContains(response, "No, do not run this command")
        self.assertLess(body.index("git push origin master"), body.index("Approval declined"))
        self.assertLess(body.index("Approval declined"), body.index("Please confirm explicitly."))

    @patch("hitch.main.views.common.Codex")
    def test_resolved_plan_card_hides_approval_actions(self, mock_codex: MagicMock) -> None:
        plan = "# Fix Login CSRF Redirect Failure\n\n## Summary\nRead the CSRF cookie at submit time."
        rollout_lines = [
            _rollout_line(
                "event_msg",
                {"type": "user_message", "message": "Debug the login CSRF issue"},
            ),
            _rollout_line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {"type": "Plan", "id": "turn-plan", "text": plan},
                },
            ),
            _rollout_line(
                "response_item",
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": f"<proposed_plan>\n{plan}\n</proposed_plan>",
                        }
                    ],
                    "phase": "final_answer",
                },
            ),
            _rollout_line(
                "event_msg",
                {"type": "user_message", "message": "Implement the plan."},
            ),
            _rollout_line(
                "response_item",
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done."}],
                    "phase": "final_answer",
                },
            ),
        ]
        rollout_path = _make_rollout(self, rollout_lines)
        _patch_thread(self, mock_codex, _thread([], path=str(rollout_path)))

        response = self.client.get(reverse("session", args=["thread-1"]))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'class="plan-card"')
        self.assertContains(response, "Fix Login CSRF Redirect Failure")
        self.assertNotContains(response, "Approve plan")
        self.assertNotContains(response, 'name="plan_action" value="approve"')
        self.assertNotContains(response, "data-plan-toggle")

    @patch("hitch.main.views.common.Codex")
    def test_falls_back_to_sdk_on_rollout_failure_modes(self, mock_codex: MagicMock) -> None:
        """Unreadable / unparseable / message-less / empty rollouts each fall
        through to the SDK-derived turns rather than crashing or dropping
        the page back to an empty state."""
        sdk_turns = [_turn([_user_message("hi"), _agent_message("hello")])]

        # (label, thread.path) — each path is a different failure mode.
        cases: list[tuple[str, str]] = [
            ("missing path", "/nonexistent/rollout.jsonl"),
            (
                "binary garbage that survives line splitting",
                str(_make_rollout(self, [], binary=b"\xff\xfe\x00not json\n")),
            ),
            (
                "tool-only rollout (no user/agent messages)",
                str(
                    _make_rollout(
                        self,
                        [
                            _rollout_line(
                                "response_item",
                                {
                                    "type": "function_call",
                                    "name": "exec_command",
                                    "arguments": json.dumps({"cmd": "uname -a"}),
                                    "call_id": "c1",
                                },
                            ),
                        ],
                    )
                ),
            ),
            ("empty rollout file", str(_make_rollout(self, []))),
        ]

        for label, path in cases:
            with self.subTest(label=label):
                _patch_thread(self, mock_codex, _thread(sdk_turns, path=path))
                response = _get_session(self.client)
                self.assertEqual(response.status_code, 200)
                self.assertContains(response, "hi")
                self.assertContains(response, "hello")
                # The tool-only rollout's commandExecution must NOT leak into
                # the response — the SDK path took over entirely.
                if "tool-only" in label:
                    self.assertNotContains(response, "uname -a")

    @patch("hitch.main.views.common.Codex")
    def test_empty_rollout_with_no_sdk_turns_renders_placeholder(self, mock_codex: MagicMock) -> None:
        # Both the rollout and Thread.turns are empty — the page should still
        # render its empty-state placeholder rather than fall back to a
        # second SDK call.
        rollout_path = _make_rollout(self, [])
        _patch_thread(self, mock_codex, _thread([], path=str(rollout_path)))

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No messages in this session yet.")

    @patch("hitch.main.views.common.Codex")
    def test_token_usage_renders_under_title(self, mock_codex: MagicMock) -> None:
        # The most recent token_count event's non-cached input and output
        # surface under the session title with thousands separators, while
        # context usage comes from the non-cumulative active context token
        # count. Threads with no token_count event in their rollout hide the
        # section entirely.
        rollout_lines = [
            _rollout_line("event_msg", {"type": "user_message", "message": "go"}),
            _rollout_line(
                "event_msg",
                {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 12345,
                            "cached_input_tokens": 678,
                            "output_tokens": 9012,
                            "reasoning_output_tokens": 3,
                            "total_tokens": 22038,
                        },
                        "last_token_usage": {
                            "input_tokens": 10000,
                            "cached_input_tokens": 500,
                            "output_tokens": 8000,
                            "reasoning_output_tokens": 3,
                            "total_tokens": 22038,
                        },
                        "model_context_window": 200000,
                    },
                },
            ),
        ]
        path = _make_rollout(self, rollout_lines)
        _patch_thread(self, mock_codex, _thread([], path=str(path)))

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'class="usage"')
        self.assertContains(response, ">context<")
        self.assertContains(response, "11%")
        self.assertContains(response, "22,038 of 200,000 tokens in current context")
        self.assertContains(response, ">in<")
        self.assertContains(response, ">out<")
        self.assertContains(response, ">cached<")
        self.assertContains(response, "11,667")
        self.assertNotContains(response, "12,345")
        self.assertContains(response, "9,012")
        self.assertContains(response, "678")

        # Same view with no token_count events: usage row is omitted.
        empty_path = _make_rollout(
            self,
            [_rollout_line("event_msg", {"type": "user_message", "message": "hi"})],
        )
        _patch_thread(self, mock_codex, _thread([], path=str(empty_path)))
        response = _get_session(self.client)
        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, 'class="usage"')

    @patch("hitch.main.views.common.Codex")
    def test_rollout_commentary_phase_never_treated_as_final(self, mock_codex: MagicMock) -> None:
        # Scanning from the end must skip the trailing tool call AND both
        # commentary messages, falling through to "no final agent".
        rollout_lines = [
            _rollout_line("event_msg", {"type": "user_message", "message": "go"}),
            _rollout_line(
                "event_msg",
                {"type": "agent_message", "message": "preamble", "phase": "commentary"},
            ),
            _rollout_line(
                "event_msg",
                {"type": "agent_message", "message": "narrating", "phase": "commentary"},
            ),
            _rollout_line(
                "response_item",
                {
                    "type": "function_call",
                    "name": "exec_command",
                    "arguments": json.dumps({"cmd": "ls"}),
                    "call_id": "c1",
                },
            ),
        ]
        rollout_path = _make_rollout(self, rollout_lines)
        _patch_thread(self, mock_codex, _thread([], path=str(rollout_path)))

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "preamble")
        self.assertContains(response, "narrating")
        self.assertNotContains(response, '<span class="role">Agent</span>')
        self.assertContains(response, ">Agent (thinking)<", count=2)
        self.assertNotContains(response, '<details class="intermediate">')


class IntermediateCollapseTests(TestCase):
    """Consecutive tool activity collapses while narration stays visible."""

    @patch("hitch.main.views.common.Codex")
    def test_thinking_messages_stay_visible_and_split_activity_groups(self, mock_codex: MagicMock) -> None:
        thread = _thread(
            [
                _turn(
                    [
                        _user_message("Help me out"),
                        _agent_message("Let me look at this."),
                        _reasoning("Inspecting the code"),
                        _command("./scripts/check.sh"),
                        _agent_message("Trying something else."),
                        _command("./scripts/check-again.sh"),
                        _reasoning("Reviewing the result"),
                        _agent_message("Here is the answer."),
                    ]
                ),
            ]
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)
        body = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Here is the answer.")
        self.assertContains(response, '<details class="intermediate">', count=2)
        self.assertContains(response, "1 reasoning message and 1 command message", count=2)
        self.assertContains(response, "Let me look at this.")
        self.assertContains(response, "Trying something else.")
        self.assertContains(response, "./scripts/check.sh")
        self.assertContains(response, ">Agent (thinking)<", count=2)
        self.assertLess(body.index("Let me look at this."), body.index("<details"))
        self.assertLess(body.index("./scripts/check.sh"), body.index("Trying something else."))

    @patch("hitch.main.views.common.Codex")
    def test_file_changes_collapse_with_commands_reasoning_and_web_search(self, mock_codex: MagicMock) -> None:
        watch = _user_message("")
        watch.root.client_id = "hitch-async-pr-123"
        thread = _thread(
            [
                _turn(
                    [
                        _user_message("Research it"),
                        _tool_call("fileChange"),
                        _mcp_tool_call("github", "read_issue"),
                        watch,
                        _command("check local sources"),
                        _web_search("current documentation"),
                        _reasoning("Compare the results"),
                        _tool_call("fileChange"),
                        _mcp_tool_call("github", "post_comment"),
                        _agent_message("Done."),
                    ]
                )
            ]
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, '<details class="intermediate">', count=1)
        self.assertContains(
            response,
            "1 reasoning message, 1 command message, 1 web search, 2 file changes, "
            "2 MCP tool calls, and 1 Hitch async tool call",
        )
        self.assertContains(response, '<span class="detail">hitch.pr</span>', count=1)
        self.assertContains(response, "current documentation")
        self.assertContains(response, "github / read_issue", count=1)
        self.assertContains(response, "github / post_comment", count=1)

    @patch("hitch.main.runtime.codex_pool.worker_is_alive", return_value=True)
    @patch("hitch.main.views.common.Codex")
    def test_live_file_changes_share_activity_group(self, mock_codex: MagicMock, _alive: MagicMock) -> None:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import Route, sync_playwright

        _patch_thread(self, mock_codex, _thread([]))
        CodexInstance.objects.create(thread_id="thread-1", status=CodexInstance.STATUS_RUNNING, pid=_LIVE_PID)
        html = _get_session(self.client).content.decode()
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"playwright browser unavailable: {exc}")
            try:
                page = browser.new_page()
                errors: list[str] = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.add_init_script("""
                    window.EventSource = class {
                        constructor() { window.streamHandlers = {}; }
                        addEventListener(name, callback) { window.streamHandlers[name] = callback; }
                        close() {}
                    };
                """)
                def route_request(route: Route) -> None:
                    if "/assets/" in route.request.url:
                        asset = route.request.url.split("/assets/", 1)[1]
                        route.fulfill(body=render_to_string("assets/" + asset), content_type=(
                            "text/css" if asset.endswith(".css") else "text/javascript"
                        ))
                    elif "/static/" in route.request.url:
                        path = route.request.url.split("/static/", 1)[1]
                        route.fulfill(path=str(Path(__file__).parent.parent / "static" / path))
                    else:
                        route.fulfill(content_type="text/html", body=html)

                page.route("**/*", route_request)
                page.goto("http://hitch.test" + reverse("session", args=["thread-1"]))

                def emit(item_type: str, item_id: str) -> None:
                    page.evaluate("item => streamHandlers.message({data: JSON.stringify({"
                                  "method: 'item/started', payload: {threadId: 'thread-1', turnId: 'turn', item}})})",
                                  {"type": item_type, "id": item_id, "changes": [{"path": item_id}],
                                   "command": item_id, "text": item_id, "phase": "commentary",
                                   "server": "github", "tool": item_id})

                emit("fileChange", "first.py")
                self.assertEqual(page.locator(".intermediate-group").count(), 0)
                emit("commandExecution", "check")
                emit("fileChange", "latest.py")
                group = page.locator(".intermediate-group")
                self.assertEqual(group.count(), 1)
                self.assertIn("1 command message and 2 file changes", group.locator("summary").inner_text())
                self.assertFalse(group.locator(".intermediate-body").is_visible())
                self.assertEqual(group.locator(".intermediate-latest .entry").count(), 1)
                self.assertIn("latest.py", group.locator(".intermediate-latest").inner_text())
                group.locator("summary").click()
                self.assertTrue(group.locator(".intermediate-body").is_visible())
                self.assertEqual(group.locator(".entry").count(), 3)
                emit("agentMessage", "Thinking")
                emit("mcpToolCall", "read_issue")
                emit("fileChange", "last.py")
                self.assertEqual(page.locator(".intermediate-group").count(), 2)
                latest = page.locator(".intermediate-group").last
                self.assertIn("1 file change and 1 MCP tool call", latest.inner_text())
                emit("mcpToolCall", "post_comment")
                self.assertIn("1 file change and 2 MCP tool calls", latest.inner_text())
                self.assertIn("github / post_comment", latest.locator(".intermediate-latest").inner_text())
                self.assertNotIn("github / read_issue", latest.inner_text())
                latest.locator("summary").click()
                self.assertIn("github / read_issue", latest.inner_text())
                self.assertEqual(latest.locator(".entry").count(), 3)
                self.assertEqual(errors, [])
            finally:
                browser.close()

    @patch("hitch.main.views.common.Codex")
    def test_commentary_phase_is_never_final(self, mock_codex: MagicMock) -> None:
        """All-commentary turns keep every Thinking message top-level."""
        thread = _thread(
            [
                _turn(
                    [
                        _user_message("Working on it"),
                        _agent_message("Step 1", phase="commentary"),
                        _agent_message("Step 2", phase="commentary"),
                    ]
                ),
            ]
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, '<details class="intermediate">')
        self.assertNotContains(response, '<span class="role">Agent</span>')
        self.assertContains(response, ">Agent (thinking)<", count=2)

    @patch("hitch.main.views.common.Codex")
    def test_phase_accepts_raw_string_shape(self, mock_codex: MagicMock) -> None:
        """Robustness: phase as a raw wire string (e.g. data deserialized
        without pydantic) is still recognized."""
        commentary = _root(SimpleNamespace(type="agentMessage", text="Thinking.", phase="commentary"))
        final = _root(SimpleNamespace(type="agentMessage", text="42.", phase="final_answer"))
        thread = _thread([_turn([_user_message("Q"), commentary, final])])
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)
        body = response.content.decode()

        self.assertEqual(response.status_code, 200)
        self.assertLess(body.index(">Agent<"), body.index("42."))
        self.assertContains(response, ">Agent (thinking)<")


class FinalAgentMarkdownTests(TestCase):
    """The turn's final agent reply is rendered as markdown when the body
    contains a high-confidence markdown construct.
    """

    @patch("hitch.main.views.common.Codex")
    def test_final_agent_markdown_is_rendered(self, mock_codex: MagicMock) -> None:
        thread = _thread(
            [
                _turn(
                    [
                        _user_message("Plan it"),
                        _agent_message("# Plan\n\n- step one\n- step two"),
                    ]
                ),
            ]
        )
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "<h1>Plan</h1>", html=False)
        self.assertContains(response, "<li>step one</li>", html=False)
        self.assertContains(response, '<div class="body markdown">', html=False)

    @patch("hitch.main.views.common.Codex")
    def test_plain_final_agent_is_not_treated_as_markdown(
        self, mock_codex: MagicMock
    ) -> None:
        thread = _thread([_turn([_user_message("Hi"), _agent_message("Hello, friend.")])])
        _patch_thread(self, mock_codex, thread)

        response = _get_session(self.client)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Hello, friend.")
        self.assertNotContains(response, '<div class="body markdown">')


class ToolCallDetailTests(TestCase):
    """Exercise every branch of ``tool_call_detail`` and ``tool_call_status``
    so the per-type description and status badge stay stable.
    """

    def test_detail_per_tool_type(self) -> None:
        cases: list[tuple[str, str, SimpleNamespace, str]] = [
            ("commandExecution", "with command", SimpleNamespace(command="ls -la"), "ls -la"),
            ("commandExecution", "missing command", SimpleNamespace(command=None), ""),
            (
                "mcpToolCall",
                "server and tool",
                SimpleNamespace(server="github", tool="create_pr"),
                "github / create_pr",
            ),
            (
                "dynamicToolCall",
                "with namespace",
                SimpleNamespace(namespace="codex", tool="apply_patch"),
                "codex::apply_patch",
            ),
            (
                "dynamicToolCall",
                "without namespace",
                SimpleNamespace(namespace=None, tool="apply_patch"),
                "apply_patch",
            ),
            ("fileChange", "empty changes", SimpleNamespace(changes=[]), ""),
            (
                "fileChange",
                "single change",
                SimpleNamespace(changes=[SimpleNamespace(path="a.py")]),
                "a.py",
            ),
            (
                "fileChange",
                "multiple changes",
                SimpleNamespace(changes=[SimpleNamespace(path="a.py"), SimpleNamespace(path="b.py")]),
                "a.py (+1 more)",
            ),
            ("webSearch", "query", SimpleNamespace(query="how to django"), "how to django"),
            (
                "plan",
                "first line only",
                SimpleNamespace(text="Step 1\nStep 2\nStep 3"),
                "Step 1",
            ),
            ("imageView", "path", SimpleNamespace(path="/tmp/x.png"), "/tmp/x.png"),
            (
                "imageGeneration",
                "prefers revised_prompt",
                SimpleNamespace(revised_prompt="a cat", saved_path="/tmp/y.png"),
                "a cat",
            ),
            (
                "imageGeneration",
                "falls back to saved_path",
                SimpleNamespace(revised_prompt=None, saved_path="/tmp/y.png"),
                "/tmp/y.png",
            ),
            ("somethingNew", "unknown type", SimpleNamespace(), ""),
        ]
        for tool_type, label, item, expected in cases:
            with self.subTest(tool_type=tool_type, case=label):
                self.assertEqual(tool_call_detail(item, tool_type), expected)

    def test_collab_agent_detail(self) -> None:
        # Two cases share an assertion shape but differ in what they expose.
        with_receiver = SimpleNamespace(tool=SimpleNamespace(value="spawn"), receiver_thread_ids=["child-thread"])
        without_receiver = SimpleNamespace(tool=SimpleNamespace(value="spawn"), receiver_thread_ids=[])
        result = tool_call_detail(with_receiver, "collabAgentToolCall")
        self.assertIn("child-thread", result)
        self.assertIn("spawn", result)
        self.assertEqual(tool_call_detail(without_receiver, "collabAgentToolCall"), "spawn")

    def test_status_badge(self) -> None:
        # ``completed`` and missing status both render no badge; ``failed``
        # surfaces verbatim so the UI can highlight it.
        self.assertIsNone(tool_call_status(SimpleNamespace(status=SimpleNamespace(value="completed"))))
        self.assertIsNone(tool_call_status(SimpleNamespace()))
        self.assertEqual(
            tool_call_status(SimpleNamespace(status=SimpleNamespace(value="failed"))),
            "failed",
        )


def _make_codex_instance(**kwargs: object) -> CodexInstance:
    """Helper used by the active-worker session view tests."""
    defaults: dict[str, object] = {
        "pid": 0,
        "thread_id": "thread-1",
        "cwd": "/repo",
        "prompt": "do work",
        "events_path": "/tmp/some.jsonl",
        "status": CodexInstance.STATUS_RUNNING,
    }
    defaults.update(kwargs)
    return CodexInstance.objects.create(**defaults)


class SessionViewActiveWorkerTests(TestCase):
    """How the session detail view surfaces an in-progress turn: the
    streaming UI guard, the pending user bubble, the in-progress turn
    trim, and the dead-worker reconciliation sweep.
    """

    @override
    def setUp(self) -> None:
        super().setUp()
        patcher = patch(
            "hitch.main.runtime.codex_pool.worker_is_alive",
            side_effect=_worker_is_live_for_test,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("hitch.main.views.common.Codex")
    def test_inactive_thread_surfaces_latest_user_turn_failure(self, mock_codex: MagicMock) -> None:
        _patch_thread(self, mock_codex, _thread([]))
        ended_at = timezone.now().replace(microsecond=0)
        instance = _make_codex_instance(
            thread_id="thread-1",
            status=CodexInstance.STATUS_FAILED,
            error="This content was flagged for possible cybersecurity risk.",
        )
        CodexInstance.objects.filter(pk=instance.pk).update(ended_at=ended_at)

        response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))

        self.assertContains(response, "data-turn-failure")
        self.assertContains(response, "Agent turn failed")
        self.assertContains(
            response,
            "This content was flagged for possible cybersecurity risk.",
        )
        self.assertContains(response, f'data-ts="{int(ended_at.timestamp())}"')

        for code, title in (
            ("serverOverloaded", "Model at capacity"),
            ("cyberPolicy", "Request blocked"),
            ({"responseStreamDisconnected": {"httpStatusCode": None}}, "Connection to model lost"),
            ({"responseStreamConnectionFailed": {"httpStatusCode": 503}}, "Connection to model lost"),
            ({"httpConnectionFailed": {"httpStatusCode": 502}}, "Connection to model lost"),
            ({"responseTooManyFailedAttempts": {"httpStatusCode": None}}, "Connection to model lost"),
            ("other", "Agent turn failed"),
        ):
            with self.subTest(code=code):
                instance.codex_error_info = code
                instance.error = "Original <script>message</script>"
                instance.save(update_fields=["codex_error_info", "error"])
                response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))
                self.assertContains(response, title)
                self.assertContains(response, "Original &lt;script&gt;message&lt;/script&gt;")
                failure = response.context["latest_user_turn_failure"]
                self.assertEqual(bool(failure["details"]), code != "other")
                self.assertEqual(failure["change_model"], code == "serverOverloaded")

        for disconnect_code in ("other", None):
            with self.subTest(disconnect_code=disconnect_code):
                instance.codex_error_info = disconnect_code
                instance.error = "stream disconnected before completion: An error occurred. Request ID <request>."
                instance.save(update_fields=["codex_error_info", "error"])
                response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))
                self.assertContains(response, "Connection to model lost")
                self.assertContains(response, "Send a follow-up message to continue this session.")
                self.assertContains(response, "Request ID &lt;request&gt;")
                self.assertEqual(response.context["latest_user_turn_failure"]["details"], instance.error)


    @patch("hitch.main.views.common.Codex")
    def test_idle_status_and_cached_native_pane(self, mock_codex: MagicMock) -> None:
        _patch_thread(self, mock_codex, _thread([]))
        SessionMetadata.objects.create(thread_id="thread-1", status_bullets=["Deploy after merge"])
        worker = _make_codex_instance()
        goal = {"objective": "Ship safely", "status": "paused", "tokensUsed": 12, "tokenBudget": 500}
        for method, payload in (
            (codex_events.GOAL_UPDATED_METHOD, {"goal": goal}),
            (codex_events.TASK_PLAN_UPDATED_METHOD, {"plan": [{"step": "Test"}]}),
        ):
            codex_events.cache_pane_event(worker, {
                "method": method, "payload": {"threadId": worker.thread_id, **payload},
            })
        worker.status = CodexInstance.STATUS_COMPLETED
        _commit_terminal_status(worker)
        saved, plan = codex_events.cached_pane(worker.thread_id)
        self.assertEqual(saved and saved.tokens_used, 12)
        self.assertEqual(plan and plan.steps[0].step, "Test")
        self.assertContains(_get_session(self.client), "Deploy after merge")
        followup = _make_codex_instance(status=CodexInstance.STATUS_COMPLETED)
        saved, plan = codex_events.cached_pane(worker.thread_id)
        self.assertEqual(saved and saved.objective, "Ship safely")
        self.assertIsNone(plan)
        codex_events.cache_pane_event(followup, {
            "method": codex_events.GOAL_CLEARED_METHOD, "payload": {"threadId": worker.thread_id},
        })
        followup.save()
        saved, _ = codex_events.cached_pane(worker.thread_id)
        self.assertIsNone(saved and saved.objective)

    @patch("hitch.main.views.common.Codex")
    def test_finished_worker_rebuilds_task_plan_on_page_load(self, mock_codex: MagicMock) -> None:
        # The task-plan widget must rebuild from the thread's persisted worker
        # logs after a reload, when no worker is running, just as the goal
        # objective does.
        _patch_thread(self, mock_codex, _thread([]))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as fh:
            fh.write(
                json.dumps(
                    {
                        "method": codex_events.TASK_PLAN_UPDATED_METHOD,
                        "payload": {
                            "threadId": "thread-1",
                            "explanation": "Persist plan past the worker",
                            "plan": [
                                {"step": "Inspect current live UI", "status": "completed"},
                                {"step": "Render saved task plan", "status": "in_progress"},
                            ],
                        },
                        "recordedAt": 30,
                        "eventSeq": 3,
                    }
                )
                + "\n"
            )
            events_path = fh.name
        self.addCleanup(Path(events_path).unlink, missing_ok=True)
        _make_codex_instance(
            thread_id="thread-1",
            status=CodexInstance.STATUS_COMPLETED,
            prompt="finished work",
            pid=0,
            events_path=events_path,
        )

        response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))
        body = response.content.decode()

        # No active worker: the page renders without a live stream root.
        self.assertNotContains(response, "data-live-root></div>")
        self.assertContains(response, 'class="has-task-plan"')
        self.assertContains(response, "Render saved task plan")
        self.assertContains(response, 'class="plan-step inProgress"')
        self.assertNotIn('aria-label="Agent status" hidden', body)
        self.assertContains(
            response,
            '<span class="task-plan-current" data-task-plan-current>Render saved task plan</span>',
            html=False,
        )

    @patch("hitch.main.views.common.Codex")
    def test_active_worker_preserves_cleared_task_plan_order_after_refresh(
        self, mock_codex: MagicMock
    ) -> None:
        _patch_thread(self, mock_codex, _thread([]))
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False) as fh:
            fh.write(
                json.dumps(
                    {
                        "method": codex_events.TASK_PLAN_UPDATED_METHOD,
                        "payload": {
                            "threadId": "thread-1",
                            "plan": [
                                {"step": "Stale task", "status": "in_progress"},
                            ],
                        },
                        "recordedAt": 10,
                        "eventSeq": 1,
                    }
                )
                + "\n"
            )
            fh.write(
                json.dumps(
                    {
                        "method": codex_events.TASK_PLAN_UPDATED_METHOD,
                        "payload": {"threadId": "thread-1", "plan": []},
                        "recordedAt": 20,
                        "eventSeq": 2,
                    }
                )
                + "\n"
            )
            events_path = fh.name
        self.addCleanup(Path(events_path).unlink, missing_ok=True)
        _make_codex_instance(
            thread_id="thread-1",
            status=CodexInstance.STATUS_RUNNING,
            prompt="warming up",
            pid=_LIVE_PID,
            events_path=events_path,
        )

        response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))
        body = response.content.decode()

        self.assertContains(response, "data-task-plan")
        self.assertContains(response, 'data-stream-url="')
        self.assertContains(response, 'class="">')
        self.assertContains(response, 'data-recorded-at="20"')
        self.assertContains(response, 'data-event-seq="2"')
        self.assertContains(response, 'data-fallback-order="2"')
        self.assertRegex(
            body,
            r'<aside class="task-plan"[\s\S]*?data-recorded-at="20"'
            r'[\s\S]*?data-fallback-order="2"'
            r'[\s\S]*?aria-label="Agent status"\s+hidden>',
        )
        self.assertNotIn("Stale task", body)
        self.assertContains(
            response,
            '<span class="task-plan-current" data-task-plan-current></span>',
            html=False,
        )

    @patch("hitch.main.views.common.Codex")
    def test_inactive_thread_omits_stop_button(self, mock_codex: MagicMock) -> None:
        # Stop is only meaningful while a turn is in progress; otherwise it
        # would just be dead chrome cluttering the composer.
        _patch_thread(self, mock_codex, _thread([]))

        response = self.client.get(reverse("session", kwargs={"session_id": "thread-1"}))

        self.assertEqual(response.status_code, 200)
        self.assertNotContains(response, reverse("stop_session", kwargs={"session_id": "thread-1"}))
