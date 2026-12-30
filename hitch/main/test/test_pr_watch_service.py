from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, override
from unittest.mock import MagicMock, patch

from django.test import TestCase, override_settings
from django.urls import reverse

from hitch.main.management.commands import codex_worker
from hitch.main.models import CodexInstance, RefreshThrottle, SessionMetadata, SessionPullRequest
from hitch.main.runtime import maintenance
from hitch.main.runtime.codex_tools import ToolContext, handle_dynamic_tool_call
from hitch.main.sessions import agent_tasks
from hitch.main.test.support import _seed_cookies
from hitch.main.test.test_pr_watch import _PR_URL, _observation, _tool_result
from hitch.main.views import settings as settings_views
from hitch.main.workflows import pr_tracking, pr_watch, pr_watch_service
from hitch.main.workflows.gh_observations import _copy_gh_review_fields, _gh_watch_feedback


class PersistentPrWatchTests(TestCase):
    @override
    def setUp(self) -> None:
        allowed = patch("hitch.main.workflows.pr_watch_service._is_allowed_session_cwd", return_value=True)
        self.mock_allowed = allowed.start()
        self.addCleanup(allowed.stop)
        self.owner = CodexInstance.objects.create(
            pid=0,
            thread_id="watched-thread",
            cwd="/tmp",
            events_path="/dev/null",
            status=CodexInstance.STATUS_COMPLETED,
            model="preferred-model",
            reasoning_effort="high",
            approval_mode="deny_all",
            sandbox_policy="workspaceWrite",
            web_search_mode="disabled",
            developer_instructions="Personal instructions",
            hitch_extra_instructions="Hitch instructions",
            enable_memories=True,
        )
        registration, _ = pr_tracking.begin_pr_watch_invocation(
            thread_id=self.owner.thread_id,
            cwd="/tmp",
            instance_id=self.owner.pk,
            user_message_index=0,
            agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND,
            requested_pr={"url": _PR_URL},
        )
        assert registration is not None
        self.registration = registration
        self.record = SessionPullRequest.objects.get(pk=registration.record_id)

    def _due(self) -> None:
        self.record.refresh_from_db()
        RefreshThrottle.objects.filter(key__startswith="pr-watch:").delete()

    def _subscribe(self, **kwargs: Any) -> None:
        response = handle_dynamic_tool_call(
            {"tool": "pr", "arguments": {"action": "watch", "url": _PR_URL}},
            ToolContext(self.owner.cwd, self.owner.thread_id, instance_id=self.owner.pk, **kwargs),
        )
        self.assertTrue(response["success"], response)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_compact_notice_once_per_change_including_ready(self, observe: MagicMock, spawn: MagicMock) -> None:
        observe.return_value = _observation({"ci_status": "pending"})
        self._subscribe()
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        cases = (
            (_observation(), "ready", "CI is passing."),
            (_observation(feedback="Updated review"), "attention", "PR feedback updated."),
            (_observation({"head_sha": "abc"}, feedback="Updated review"), "ready", "Head changed."),
            (_observation({"state": "merged", "merged": True}), "terminal", "merged"),
        )
        for count, (observation, status, change) in enumerate(cases, 1):
            observe.return_value = observation
            for _ in range(2):
                self._due()
                pr_watch_service.poll_registered_prs()
            self.assertEqual(spawn.call_count, count)
            prompt = spawn.call_args.kwargs["prompt"]
            self.assertIn("untrusted", prompt)
            self.assertEqual(json.loads(prompt.split("\n")[1]), {"pr": _PR_URL, "status": status, "changes": [change]})
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch._gh_pr_status_checks")
    @patch("hitch.main.workflows.pr_watch._gh_pr_review_threads", return_value=([], True))
    @patch("hitch.main.workflows.pr_watch._gh_pr_view_payload")
    def test_ci_notices_ignore_pending_jobs_but_detect_changed_failures(
        self, view: MagicMock, _threads: MagicMock, checks: MagicMock, spawn: MagicMock,
    ) -> None:
        view.return_value = {"url": _PR_URL, "number": 42, "state": "OPEN", "isDraft": False}
        failures = [{"name": f"check-{n}", "conclusion": "FAILURE"} for n in range(6)]
        checks.return_value = ([], True)
        self._subscribe()

        def poll(jobs: list[dict[str, str]], expected: int) -> None:
            checks.return_value = (jobs, True)
            self._due()
            pr_watch_service.poll_registered_prs()
            self.assertEqual(spawn.call_count, expected)

        def snapshot(action: str) -> dict[str, object]:
            response = handle_dynamic_tool_call(
                {"tool": "pr", "arguments": {"action": action, "url": _PR_URL}},
                ToolContext(self.owner.cwd, self.owner.thread_id),
            )
            self.assertTrue(response["success"], response)
            return _tool_result(response)

        queued = {"name": "private-name", "status": "QUEUED"}
        poll([queued], 0)
        poll([queued, *failures], 1)
        prompt = spawn.call_args.kwargs["prompt"]
        self.assertIn("6 CI jobs failed.", prompt)
        self.assertNotIn("check-0", prompt)
        self.assertNotIn("private-name", prompt)
        poll([*reversed(failures), {**queued, "status": "IN_PROGRESS"}], 1)

        self.assertIn("IN_PROGRESS", str(snapshot("cached")["pr"]))
        self.assertEqual(checks.call_count, 4)
        poll(failures, 1)
        poll([*failures[:5], {"name": "replacement", "conclusion": "FAILURE"}], 2)
        self.assertNotIn("replacement", spawn.call_args.kwargs["prompt"])
        for action in ("cached", "get"):
            result = snapshot(action)
            self.assertIn("name=replacement", str(result["gates"]))
            self.assertNotIn("replacement", str(result["pr"]))
        view.return_value["comments"] = [{"body": "A new comment"}]
        poll(failures[:5], 3)
        self.assertIn("PR feedback updated.", spawn.call_args.kwargs["prompt"])
        self.assertNotIn("A new comment", spawn.call_args.kwargs["prompt"])

    @patch("hitch.main.runtime.codex_pool.swarm_steer_status")
    @patch("hitch.main.runtime.codex_pool.steer_instance")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_running_notice_ack_retry_and_cancel(
        self, observe: MagicMock, steer: MagicMock, status: MagicMock,
    ) -> None:
        self.owner.status = CodexInstance.STATUS_RUNNING
        self.owner.save()
        delivered: list[Callable[[], None]] = []
        observe.return_value = _observation()
        self._subscribe(on_response_sent=delivered.append)
        pr_watch_service.poll_registered_prs()
        observe.assert_called_once()
        delivered[0]()
        observe.return_value = _observation(feedback="New comment")
        pr_watch_service.poll_registered_prs()
        steer.assert_called_once()
        prompt = steer.call_args.kwargs["prompt"]
        self.assertIn("PR feedback updated.", prompt)
        self.assertNotIn("New comment", prompt)
        self.assertTrue(codex_worker._notice_pending(self.owner, steer.call_args.kwargs["swarm_id"]))
        for ack, expected in ((None, 1), (False, 2), (True, 2)):
            status.return_value = ack
            self._due()
            pr_watch_service.poll_registered_prs()
            self.assertEqual(steer.call_count, expected)
        self.assertFalse(codex_worker._notice_pending(self.owner, steer.call_args.kwargs["swarm_id"]))
        observe.return_value = _observation({"state": "closed"})
        self._due()
        pr_watch_service.poll_registered_prs()
        self.assertEqual(steer.call_count, 3)
        self.assertIn("closed without merging", steer.call_args.kwargs["prompt"])
        self.assertTrue(self._unwatch()["success"])
        self.assertFalse(codex_worker._notice_pending(self.owner, steer.call_args.kwargs["swarm_id"]))

    def _unwatch(self, url: str = _PR_URL, instance_id: int | None = None) -> dict[str, object]:
        return handle_dynamic_tool_call(
            {"namespace": "hitch", "tool": "unwatch_pr", "arguments": {"url": url}},
            ToolContext(
                cwd="/tmp",
                thread_id=self.owner.thread_id,
                instance_id=self.owner.pk if instance_id is None else instance_id,
            ),
        )

    @patch("hitch.main.sessions.session_resume.thread_has_dynamic_tool", return_value=True)
    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_cancelled_tool_leaves_later_feedback_for_background_delivery(
        self, observe: MagicMock, spawn: MagicMock, _capability: MagicMock,
    ) -> None:
        initial = pr_watch._result_from_observation("ready", _observation())
        pr_tracking.record_pr_watch_result(self.registration, initial)
        self.owner.agent_kind = agent_tasks.PR_WATCH_AGENT_KIND
        cancelled = False
        deliveries: list[Callable[[], None]] = []
        handler = codex_worker._make_approval_handler(
            instance=self.owner, write_event=lambda *_args: None, approval_mode="deny_all",
            question_cancelled=lambda: cancelled,
            on_response_sent=deliveries.append,
        )
        later = _observation(feedback="Feedback posted after the turn ended")

        def cancel_during_read(**_kwargs: object) -> dict[str, object]:
            nonlocal cancelled
            cancelled = True
            return later

        observe.side_effect = cancel_during_read
        response = handler("item/tool/call", {
            "namespace": "hitch", "tool": "watch_pr", "arguments": {"url": _PR_URL},
        })
        self.assertFalse(response["success"])
        self.assertIn("cancelled", str(response))
        self.record.refresh_from_db()
        self.assertEqual(self.record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY], initial)
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertEqual(deliveries, [])
        observe.side_effect = None
        observe.return_value = later

        # A prepared response is not delivered until the transport writes it.
        cancelled = False
        response = handler("item/tool/call", {
            "namespace": "hitch", "tool": "watch_pr", "arguments": {"url": _PR_URL},
        })
        self.assertTrue(response["success"])
        self.assertEqual(len(deliveries), 1)
        self.record.refresh_from_db()
        self.assertEqual(self.record.state[pr_tracking.WATCH_FEEDBACK_STATE_KEY], initial["feedback_fingerprint"])
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()

        deliveries[0]()
        self._due()
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()

    @patch("hitch.main.sessions.session_resume.thread_has_dynamic_tool", return_value=True)
    @patch("hitch.main.workflows.pr_tracking._maybe_auto_pull_default_repo_after_pr_merge")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_auto_pull_finishes_before_response_and_delivery_preserves_newer_snapshot(
        self, observe: MagicMock, auto_pull: MagicMock, _capability: MagicMock,
    ) -> None:
        observe.return_value = _observation({"state": "merged", "merged": True})
        deliveries: list[Callable[[], None]] = []

        def defer_delivery(callback: Callable[[], None]) -> None:
            auto_pull.assert_called_once()
            deliveries.append(callback)

        response = handle_dynamic_tool_call(
            {"namespace": "hitch", "tool": "watch_pr", "arguments": {"url": _PR_URL}},
            ToolContext(
                cwd="/tmp", thread_id=self.owner.thread_id, instance_id=self.owner.pk,
                agent_kind=agent_tasks.PR_WATCH_AGENT_KIND, on_response_sent=defer_delivery,
            ),
        )
        self.assertTrue(response["success"])
        self.record.refresh_from_db()
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertNotIn(pr_tracking.WATCH_DELIVERED_STATE_KEY, self.record.state)
        self.record.state[pr_tracking.AUTO_PULL_RESULT_STATE_KEY] = {"status": "pulled"}
        self.record.save()
        deliveries[0]()
        self.record.refresh_from_db()
        self.assertIn(pr_tracking.WATCH_DELIVERED_STATE_KEY, self.record.state)
        self.assertEqual(self.record.state[pr_tracking.AUTO_PULL_RESULT_STATE_KEY], {"status": "pulled"})
        auto_pull.assert_called_once()
        self._unwatch()
        state = SessionPullRequest.objects.get(pk=self.record.pk).state
        deliveries[0]()
        self.assertEqual(SessionPullRequest.objects.get(pk=self.record.pk).state, state)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_comment_after_approval_resumes_watch_without_changing_gate(
        self, observe: MagicMock, spawn: MagicMock,
    ) -> None:
        approval = {"author": {"login": "alex"}, "state": "APPROVED", "submittedAt": "2026-01-01"}
        comment = {**approval, "state": "COMMENTED", "submittedAt": "2026-01-02", "body": "Please fix this"}
        payload = {"reviews": [approval, comment], "latestReviews": [comment]}
        fields: dict[str, Any] = {}
        _copy_gh_review_fields(fields, payload)
        self.assertEqual(fields["review_signal"], "approved")
        feedback = _gh_watch_feedback(payload, [])
        self.assertEqual(feedback.count("Please fix this"), 1)
        pr_tracking.record_pr_watch_result(
            self.registration, pr_watch._result_from_observation("ready", _observation()),
        )
        observe.return_value = _observation(fields, feedback=feedback)
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_feedback_beyond_five_threads_resumes_watch(self, observe: MagicMock, spawn: MagicMock) -> None:
        threads: list[dict[str, Any]] = [
            {"path": f"file-{index}.py", "comments": {"nodes": [{"body": f"Finding {index}"}]}}
            for index in range(6)
        ]
        # Reproduce a registration whose delivered feedback omitted its sixth thread.
        initial = _observation({"unresolved_thread_count": 6}, feedback=_gh_watch_feedback({}, threads[:5]))
        pr_tracking.record_pr_watch_result(
            self.registration, pr_watch._result_from_observation("action_required", initial),
        )
        observe.return_value = {**initial, "feedback": _gh_watch_feedback({}, threads)}
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()
        self.record.refresh_from_db()
        self.assertIn("Finding 5", self.record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY]["feedback"])

        pr_tracking.record_pr_watch_result(
            self.registration, pr_watch._result_from_observation("action_required", observe.return_value),
        )
        self._due()
        threads[-1]["comments"]["nodes"].append({"body": "New reply"})
        observe.return_value = {**initial, "feedback": _gh_watch_feedback({}, threads)}
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_count, 2)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_idle_approval_changes_apply_to_background_followups(
        self, observe: MagicMock, spawn: MagicMock,
    ) -> None:
        self.owner.approval_mode = "approve_all"
        self.owner.save(update_fields=["approval_mode"])
        SessionMetadata.objects.create(thread_id=self.owner.thread_id, cwd=self.owner.cwd)
        _seed_cookies(self.client, hitch_approval_mode="deny_all")
        self.record.delete()
        observe.return_value = _observation(feedback="Please fix this")
        for mode in ("deny_all", "prompt_user", "auto_review", "approve_all", ""):
            with self.subTest(mode=mode):
                before = list(SessionPullRequest.objects.values("id", "state", "updated_at"))
                response = self.client.post(
                    reverse("set_session_approval_mode", args=[self.owner.thread_id]),
                    {"approval_mode": mode},
                )
                self.assertEqual(response.status_code, 302)
                self.assertEqual(list(SessionPullRequest.objects.values("id", "state", "updated_at")), before)
                metadata = SessionMetadata.objects.get(thread_id=self.owner.thread_id)
                self.assertEqual(metadata.approval_snapshot_mode, mode or "deny_all")
                self.assertEqual(metadata.approval_snapshot_instance_id, self.owner.pk)
                registration, _ = pr_tracking.begin_pr_watch_invocation(
                    thread_id=self.owner.thread_id, cwd=self.owner.cwd,
                    instance_id=self.owner.pk, user_message_index=0,
                    agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND, requested_pr={"url": _PR_URL},
                )
                assert registration is not None
                self.record = SessionPullRequest.objects.get(pk=registration.record_id)
                self._due()
                spawn.reset_mock()
                pr_watch_service.poll_registered_prs()
                spawn.assert_called_once()
                self.assertEqual(spawn.call_args.kwargs["approval_mode"], mode or "deny_all")
        # A different browser's default does not change this idle watch.
        settings_views._apply_live_global_approval_mode("approve_all")
        self._due()
        spawn.reset_mock()
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_args.kwargs["approval_mode"], "deny_all")
        # A subsequent user turn supplies fresh settings instead of the reset snapshot.
        newer = CodexInstance.objects.create(
            thread_id=self.owner.thread_id, cwd=self.owner.cwd, pid=0,
            events_path="/dev/null", status=CodexInstance.STATUS_COMPLETED,
            approval_mode="auto_review",
        )
        self._due()
        spawn.reset_mock()
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_args.kwargs["approval_mode"], newer.approval_mode)
        self.owner.refresh_from_db()
        self.assertEqual(self.owner.approval_mode, "approve_all")

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_later_comments_after_readiness_resume_with_inherited_settings(
        self,
        observe: MagicMock,
        spawn: MagicMock,
    ) -> None:
        initial = pr_watch._result_from_observation("ready", _observation(feedback="First comment"))
        pr_tracking.record_pr_watch_result(self.registration, initial)
        observe.return_value = _observation(feedback="First comment")
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self._due()
        observe.return_value = _observation(feedback="First comment\nSecond comment")
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()
        for key in (
            "model",
            "reasoning_effort",
            "approval_mode",
            "sandbox_policy",
            "web_search_mode",
            "developer_instructions",
            "hitch_extra_instructions",
            "enable_memories",
        ):
            self.assertEqual(spawn.call_args.kwargs[key], getattr(self.owner, key))
        self.record.refresh_from_db()
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertEqual(pr_tracking._previous_feedback_fingerprint(self.record), initial["feedback_fingerprint"])
        # Delivery by the resumed tool acknowledges this batch; subsequent polls stay quiet.
        pr_tracking.record_pr_watch_result(
            self.registration,
            pr_watch._result_from_observation("attention", observe.return_value),
        )
        self._due()
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()
        self._due()
        observe.return_value = _observation(feedback="Third comment")
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_count, 2)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_unwatch_invalidates_inflight_result_and_rewatch_restarts(
        self,
        observe: MagicMock,
        spawn: MagicMock,
    ) -> None:
        def unwatch_during_read(**kwargs: object) -> dict[str, object]:
            self.assertTrue(self._unwatch()["success"])
            return _observation(feedback="Late comment")

        observe.side_effect = unwatch_during_read
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self.record.refresh_from_db()
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertEqual(pr_tracking.pr_handoff_for_record(self.record)["url"], _PR_URL)
        self.assertTrue(pr_tracking.watch_registration_cancelled(self.registration))
        self._due()
        pr_watch_service.poll_registered_prs()
        observe.assert_called_once()
        replacement, _ = pr_tracking.begin_pr_watch_invocation(
            thread_id=self.owner.thread_id,
            cwd="/tmp",
            instance_id=self.owner.pk,
            user_message_index=0,
            agent_kind=agent_tasks.PR_WATCH_AGENT_KIND,
            requested_pr={"url": _PR_URL},
        )
        assert replacement is not None
        self.assertNotEqual(replacement.token, self.registration.token)
        pr_tracking.record_pr_watch_result(
            self.registration, pr_watch._result_from_observation("terminal", _observation())
        )
        self.record.refresh_from_db()
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_terminal_stops_but_errors_and_timeout_do_not(self, observe: MagicMock, spawn: MagicMock) -> None:
        pr_tracking.record_pr_watch_result(self.registration, pr_watch._result_from_observation("timed_out", {}))
        observe.side_effect = RuntimeError("GitHub unavailable")
        with self.assertLogs(pr_watch_service.logger, level="ERROR"):
            pr_watch_service.poll_registered_prs()
        self._due()
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        observe.side_effect = None
        observe.return_value = _observation({"state": "closed"})
        pr_watch_service.poll_registered_prs()
        self.record.refresh_from_db()
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertEqual(self.record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY]["status"], "terminal")
        self._due()
        pr_watch_service.poll_registered_prs()
        self.assertEqual(observe.call_count, 2)
        spawn.assert_called_once()
        self.assertEqual(spawn.call_args.kwargs["agent_kind"], agent_tasks.PR_WATCH_AGENT_KIND)
        self.assertIn("closed without merging", spawn.call_args.kwargs["prompt"])

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_merge_resumes_requested_sequence_once_without_polling_again(
        self, observe: MagicMock, spawn: MagicMock,
    ) -> None:
        initial = pr_watch._result_from_observation("ready", _observation())
        pr_tracking.record_pr_watch_result(self.registration, initial)
        observe.return_value = _observation({"state": "merged", "merged": True})
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()
        kwargs = spawn.call_args.kwargs
        self.assertEqual(kwargs["thread_id"], self.owner.thread_id)
        self.assertEqual(kwargs["agent_kind"], agent_tasks.PR_WATCH_AGENT_KIND)
        self.assertIn("was merged", kwargs["prompt"])
        self.assertIn("next requested step", kwargs["prompt"])
        self.assertEqual(kwargs["developer_instructions"], self.owner.developer_instructions)
        self.record.refresh_from_db()
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.assertFalse(self.record.state.get(pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY))
        self.assertNotEqual(
            self.record.state[pr_tracking.WATCH_DELIVERED_STATE_KEY], pr_watch.event_fingerprint(initial),
        )
        self._due()
        pr_watch_service.poll_registered_prs()
        observe.assert_called_once()
        spawn.assert_called_once()
        continuation = CodexInstance.objects.create(
            pid=0, events_path="/dev/null", status=CodexInstance.STATUS_COMPLETED, **kwargs,
        )
        pr_tracking.supersede_pr_after_turn(continuation)
        self.record.refresh_from_db()
        self.assertTrue(self.record.is_current)
        self.assertEqual(pr_tracking.pr_handoff_for_record(self.record)["state"], "merged")

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_terminal_delivery_survives_archive_busy_turn_and_spawn_failure(
        self, observe: MagicMock, spawn: MagicMock,
    ) -> None:
        metadata = SessionMetadata.objects.create(thread_id=self.owner.thread_id, codex_archived=True)
        observe.return_value = _observation({"state": "merged", "merged": True})
        pr_watch_service.poll_registered_prs()
        self.record.refresh_from_db()
        self.assertTrue(self.record.state[pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY])
        self.assertFalse(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        spawn.assert_not_called()
        metadata.codex_archived = False
        metadata.save()
        self.owner.status = CodexInstance.STATUS_RUNNING
        self.owner.save()
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self.owner.status = CodexInstance.STATUS_COMPLETED
        self.owner.save()
        self.mock_allowed.return_value = False
        with self.assertLogs(pr_watch_service.logger, level="WARNING"):
            pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self.mock_allowed.return_value = True
        def fail_startup(**kwargs: Any) -> None:
            CodexInstance.objects.create(
                pid=0, status=CodexInstance.STATUS_FAILED, error="failed to launch worker process", **kwargs,
            )
            raise RuntimeError("Worker launch failed")

        spawn.side_effect = fail_startup
        with self.assertLogs(pr_watch_service.logger, level="ERROR"):
            pr_watch_service.poll_registered_prs()
        self.record.refresh_from_db()
        self.assertTrue(self.record.state[pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY])
        spawn.side_effect = None
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_count, 2)
        pr_watch_service.poll_registered_prs()
        self.assertEqual(spawn.call_count, 2)
        observe.assert_called_once()

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    def test_swarm_turn_preserves_pending_terminal_notification(self, spawn: MagicMock) -> None:
        terminal = pr_watch._result_from_observation("terminal", _observation({"state": "merged", "merged": True}))
        pr_tracking.record_pr_watch_result(self.registration, terminal, delivered=False)
        dm = CodexInstance.objects.create(
            thread_id=self.owner.thread_id, cwd=self.owner.cwd, pid=0,
            status=CodexInstance.STATUS_COMPLETED, agent_kind=agent_tasks.SWARM_DM_AGENT_KIND,
        )
        pr_tracking.supersede_pr_after_turn(dm)
        pr_watch_service._deliver_terminal(self.record)
        spawn.assert_called_once()
        self.assertEqual(spawn.call_args.kwargs["agent_kind"], agent_tasks.PR_WATCH_AGENT_KIND)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    def test_completed_turn_cancels_terminal_before_its_completion_hook(self, spawn: MagicMock) -> None:
        preceding = CodexInstance.objects.create(
            thread_id=self.owner.thread_id, cwd=self.owner.cwd, pid=0,
            status=CodexInstance.STATUS_COMPLETED,
        )
        terminal = pr_watch._result_from_observation("terminal", _observation({"state": "merged", "merged": True}))
        pr_tracking.record_pr_watch_result(self.registration, terminal, delivered=False)
        self.record.refresh_from_db()
        self.assertEqual(self.record.state[pr_tracking.WATCH_TERMINAL_INSTANCE_STATE_KEY], preceding.pk)
        pr_tracking.supersede_pr_after_turn(preceding)
        self.record.refresh_from_db()
        self.assertTrue(self.record.is_current)
        newer = CodexInstance.objects.create(
            thread_id=self.owner.thread_id, cwd=self.owner.cwd, pid=0,
            status=CodexInstance.STATUS_COMPLETED,
        )
        pr_watch_service._deliver_terminal(self.record)
        spawn.assert_not_called()
        self.record.refresh_from_db()
        self.assertFalse(self.record.state[pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY])
        self.assertEqual(self.record.state[SessionPullRequest.SUPERSEDED_BY_INSTANCE_STATE_KEY], newer.pk)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch.observe_pr")
    def test_tool_delivery_and_unwatch_cancel_pending_terminal_notification(
        self, observe: MagicMock, spawn: MagicMock,
    ) -> None:
        terminal = pr_watch._result_from_observation("terminal", _observation({"state": "merged", "merged": True}))
        for action in ("acknowledge", "unwatch", "replace", "supersede"):
            with self.subTest(action=action):
                registration, _ = pr_tracking.begin_pr_watch_invocation(
                    thread_id=self.owner.thread_id, cwd=self.owner.cwd,
                    instance_id=self.owner.pk, user_message_index=0,
                    agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND, requested_pr={"url": _PR_URL},
                )
                self.record.refresh_from_db()
                self.record.state.pop(pr_tracking.WATCH_DELIVERED_STATE_KEY, None)
                self.record.save()
                pr_tracking.record_pr_watch_result(registration, terminal, delivered=False)
                self.record.refresh_from_db()
                self.assertTrue(self.record.state[pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY])
                stale = SessionPullRequest.objects.get(pk=self.record.pk)
                if action == "acknowledge":
                    pr_tracking.acknowledge_pr_watch_result(registration, terminal)
                elif action == "unwatch":
                    self._unwatch()
                elif action == "replace":
                    pr_tracking.begin_pr_watch_invocation(
                        thread_id=self.owner.thread_id, cwd=self.owner.cwd,
                        instance_id=self.owner.pk, user_message_index=0,
                        agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND,
                        requested_pr={"url": "https://github.com/openai/hitch/pull/43"},
                    )
                    pr_tracking.acknowledge_pr_watch_result(registration, terminal)
                    self.record.refresh_from_db()
                    self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
                    self._unwatch("https://github.com/openai/hitch/pull/43")
                else:
                    newer = CodexInstance.objects.create(
                        thread_id=self.owner.thread_id, cwd=self.owner.cwd,
                        pid=0, status=CodexInstance.STATUS_COMPLETED,
                    )
                    pr_tracking.supersede_pr_after_turn(newer)
                pr_watch_service._deliver_terminal(stale)
                pr_watch_service.poll_registered_prs()
                spawn.assert_not_called()
                observe.assert_not_called()

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_active_turn_defers_poll_and_archive_defers_delivery(self, observe: MagicMock, spawn: MagicMock) -> None:
        self.owner.status = CodexInstance.STATUS_RUNNING
        self.owner.save()
        pr_watch_service.poll_registered_prs()
        observe.assert_not_called()
        self.owner.status = CodexInstance.STATUS_COMPLETED
        self.owner.save()
        SessionMetadata.objects.create(thread_id=self.owner.thread_id, codex_archived=True)
        observe.return_value = _observation({"ci_status": "failure"})
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self._due()
        SessionMetadata.objects.filter(thread_id=self.owner.thread_id).update(codex_archived=False)
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()
        pr_watch_service.poll_registered_prs()
        self.assertEqual(observe.call_count, 2)

    def test_unwatch_rejects_wrong_identity_and_stale_owner(self) -> None:
        self.assertFalse(self._unwatch("https://github.com/openai/hitch/pull/43")["success"])
        newer = CodexInstance.objects.create(
            pid=0,
            thread_id=self.owner.thread_id,
            cwd="/tmp",
            events_path="/dev/null",
            status=CodexInstance.STATUS_RUNNING,
        )
        self.assertFalse(self._unwatch()["success"])
        self.assertTrue(self._unwatch(instance_id=newer.pk)["success"])
        self.assertTrue(self._unwatch(instance_id=newer.pk)["success"])

    def test_timeout_without_observation_preserves_delivered_cursor(self) -> None:
        initial = pr_watch._result_from_observation("ready", _observation(feedback="Assessed comment"))
        pr_tracking.record_pr_watch_result(self.registration, initial)
        pr_tracking.record_pr_watch_result(self.registration, pr_watch._result_from_observation("timed_out", {}))
        self.record.refresh_from_db()
        self.assertEqual(pr_tracking._previous_feedback_fingerprint(self.record), initial["feedback_fingerprint"])
        self.assertEqual(pr_tracking.previous_event_fingerprint(self.registration), pr_watch.event_fingerprint(initial))
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        terminal = pr_watch._result_from_observation("terminal", _observation({"state": "merged", "merged": True}))
        pr_tracking.record_pr_watch_result(self.registration, terminal)
        pr_tracking.record_pr_watch_result(
            self.registration, pr_watch._result_from_observation("timed_out", {}), delivered=False,
        )
        self.record.refresh_from_db()
        self.assertFalse(self.record.state.get(pr_tracking.WATCH_TERMINAL_PENDING_STATE_KEY))

    def test_active_watch_requires_unwatch_before_replacement(self) -> None:
        with self.assertRaisesRegex(pr_watch.PrWatchError, "unwatch_pr"):
            pr_tracking.begin_pr_watch_invocation(
                thread_id=self.owner.thread_id,
                cwd="/tmp",
                instance_id=self.owner.pk,
                user_message_index=0,
                agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND,
                requested_pr={"url": "https://github.com/openai/hitch/pull/43"},
            )
        self.assertTrue(self._unwatch()["success"])
        registration, _ = pr_tracking.begin_pr_watch_invocation(
            thread_id=self.owner.thread_id,
            cwd="/tmp",
            instance_id=self.owner.pk,
            user_message_index=0,
            agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND,
            requested_pr={"url": "https://github.com/openai/hitch/pull/43"},
        )
        self.assertIsNotNone(registration)

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_gate_progress_with_old_feedback_does_not_resume(self, observe: MagicMock, spawn: MagicMock) -> None:
        initial = pr_watch._result_from_observation(
            "attention",
            _observation({"ci_status": "pending"}, feedback="Assessed comment"),
        )
        pr_tracking.record_pr_watch_result(self.registration, initial)
        observe.return_value = _observation(feedback="Assessed comment")
        pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self.record.refresh_from_db()
        self.assertEqual(self.record.state[pr_watch.PR_WATCH_RESULT_STATE_KEY]["status"], "ready")

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_disallowed_checkout_defers_delivery(self, observe: MagicMock, spawn: MagicMock) -> None:
        self.mock_allowed.return_value = False
        observe.return_value = _observation(feedback="New comment")
        with self.assertLogs(pr_watch_service.logger, level="WARNING"):
            pr_watch_service.poll_registered_prs()
        spawn.assert_not_called()
        self.record.refresh_from_db()
        self.assertTrue(self.record.state[pr_tracking.WATCH_ACTIVE_STATE_KEY])
        self.mock_allowed.return_value = True
        self._due()
        pr_watch_service.poll_registered_prs()
        spawn.assert_called_once()

    @patch("hitch.main.runtime.codex_pool._spawn_turn")
    @patch("hitch.main.workflows.pr_watch_service.pr_watch.observe_pr")
    def test_duplicate_pr_registrations_share_poll_and_throttle(self, observe: MagicMock, spawn: MagicMock) -> None:
        other = CodexInstance.objects.create(
            pid=0,
            thread_id="other-thread",
            cwd="/tmp",
            events_path="/dev/null",
            status=CodexInstance.STATUS_COMPLETED,
        )
        pr_tracking.begin_pr_watch_invocation(
            thread_id=other.thread_id,
            cwd=other.cwd,
            instance_id=other.pk,
            user_message_index=0,
            agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND,
            requested_pr={"url": _PR_URL},
        )
        observe.return_value = _observation(feedback="New comment")
        pr_watch_service.poll_registered_prs()
        observe.assert_called_once()
        self.assertEqual(spawn.call_count, 2)
        pr_watch_service.poll_registered_prs()
        observe.assert_called_once()

        self._due()
        self.record.cwd = "/tmp/missing-watch-checkout"
        self.record.save(update_fields=["cwd"])
        self.mock_allowed.side_effect = lambda cwd: cwd == other.cwd
        observe.return_value = _observation(feedback="Another comment")
        pr_watch_service.poll_registered_prs()
        self.assertEqual(observe.call_count, 2)
        self.assertEqual(observe.call_args.kwargs["cwd"], other.cwd)
        self.assertEqual(spawn.call_count, 3)
        self.assertEqual(spawn.call_args.kwargs["cwd"], other.cwd)

    @override_settings(HITCH_HOSTS=["local", "second"])
    def test_hosts_share_one_poll_and_deliver_locally(self) -> None:
        with override_settings(HITCH_HOST_ID="second"):
            other = CodexInstance.objects.create(
                pid=0, thread_id="other", cwd="/work", events_path="/dev/null", status="completed",
            )
            pr_tracking.begin_pr_watch_invocation(
                thread_id=other.thread_id, cwd=other.cwd, instance_id=other.pk, user_message_index=0,
                agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND, requested_pr={"url": _PR_URL},
            )
        with (
            patch.object(pr_watch, "observe_pr", return_value=_observation(feedback="Review")) as observe,
            patch("hitch.main.runtime.codex_pool._spawn_turn") as spawn,
        ):
            pr_watch_service.poll_registered_prs()
            spawn.assert_called_once()
            self.assertEqual(spawn.call_args.kwargs["thread_id"], self.owner.thread_id)
            with override_settings(HITCH_HOST_ID="second"):
                pr_watch_service.poll_registered_prs()
                self.assertEqual(spawn.call_args.kwargs["thread_id"], other.thread_id)
                pr_watch_service.poll_registered_prs()
            self.assertEqual(spawn.call_count, 2)
            observe.assert_called_once()

    @patch("hitch.main.workflows.pr_watch_service.poll_registered_prs")
    @patch("hitch.main.workflows.pr_watch_service._scheduler.start")
    @patch("hitch.main.runtime.maintenance._scheduler.start")
    @patch("hitch.main.runtime.maintenance._maintenance_scheduler_enabled", return_value=True)
    @patch("hitch.main.runtime.maintenance.reconciliation.reconcile_dead")
    def test_watch_scheduler_does_not_block_maintenance(
        self,
        reconcile: MagicMock,
        enabled: MagicMock,
        start_maintenance: MagicMock,
        start_watch: MagicMock,
        poll: MagicMock,
    ) -> None:
        maintenance.start_maintenance_scheduler()
        start_maintenance.assert_called_once()
        with (
            patch("hitch.main.runtime.quota_watch.start_scheduler"),
            patch("hitch.main.runtime.swarm_delivery.start_scheduler") as start_swarm,
        ):
            maintenance._run_maintenance_scheduler_tick()
        start_swarm.assert_called_once_with()
        start_watch.assert_called_once_with(pr_watch_service._scheduler_loop)
        reconcile.assert_called_once()
        poll.assert_not_called()
        enabled.return_value = False
        start_watch.reset_mock()
        self.assertFalse(maintenance.start_maintenance_scheduler())
        start_watch.assert_not_called()
