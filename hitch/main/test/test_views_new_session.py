"""New-session form and start-flow tests."""

import html
import os
import tempfile
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast, override
from unittest.mock import MagicMock, patch

from django.contrib.auth import get_user_model
from django.core.exceptions import SuspiciousOperation
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import DatabaseError
from django.http import HttpResponse
from django.test import (
    Client,
    RequestFactory,
    TestCase,
    override_settings,
)
from django.urls import reverse

from hitch.main import caches
from hitch.main import repos as repos_module
from hitch.main.models import (
    CodexInstance,
    Project,
    RecentPrompt,
    SessionMetadata,
    UserSettings,
)
from hitch.main.runtime import input_images
from hitch.main.sessions import (
    agent_tasks,
)
from hitch.main.sessions.hitch_instructions import hitch_instructions_for_turn
from hitch.main.sessions.prompt_history import remember_initial_prompt
from hitch.main.sessions.settings_cookies import (
    _HITCH_EXTRA_INSTRUCTIONS_COOKIE,
    _encode_hitch_extra_instructions_cookie,
)
from hitch.main.test.support import (
    _cookie_value,
    _encode_extra_system_prompt,
    _make_model,
    _make_project,
    _seed_cookies,
    _setup_codex,
)
from hitch.main.test.views_helpers import (
    _AUTO_PR_COOKIE,
    _ENABLE_MEMORIES_COOKIE,
    _EXTRA_SYSTEM_PROMPT_COOKIE,
    _LAST_SELECTED_REPO_COOKIE,
    _MODEL_COOKIE,
    _PNG_BYTES,
    _SANDBOX_COOKIE,
    _USE_WORKTREES_COOKIE,
    _WEB_SEARCH_COOKIE,
    _FailingUploadWriter,
    _UnreadableUpload,
)
from hitch.main.views import common as common_views
from hitch.main.views import messages as message_views
from hitch.main.views import new_session as new_session_views
from hitch.main.worktrees import (
    ManagedWorktree,
    WorktreeCleanupError,
    WorktreeCreationError,
)


class NewSessionViewTests(TestCase):
    REPO = "/home/user/proj"

    @override
    def setUp(self) -> None:
        super().setUp()
        self._clear_models_cache()
        self.addCleanup(self._clear_models_cache)

    @staticmethod
    def _clear_models_cache() -> None:
        with caches._MODELS_REFRESH_LOCK:
            caches._MODELS_CACHE_VALUE = {}
            caches._MODELS_CACHE_FETCHED_AT = {}
            caches._MODELS_REFRESH_IN_FLIGHT = set()

    def test_stale_plan_form_cannot_start_a_coding_turn(self) -> None:
        response = self.client.post(reverse("new_session"), {"prompt": "Consider options", "plan_mode": "true"})
        self.assertContains(response, "Plan mode has been removed", status_code=400)

    def _assert_new_session_spawn(
        self,
        mock_spawn: MagicMock,
        *,
        cwd: str = REPO,
        prompt: str = "do thing",
        **overrides: Any,
    ) -> None:
        expected = {
            "cwd": cwd,
            "prompt": prompt,
            "hitch_extra_instructions": hitch_instructions_for_turn(None),
            "developer_instructions": None,
            "model": None,
            "reasoning_effort": None,
            "sandbox_policy": None,
            "approval_mode": "auto_review",
        }
        expected.update(overrides)
        mock_spawn.assert_called_once_with(**expected)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_cold_empty_catalog_keeps_rendered_preferred_effort(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        mock_spawn.return_value = SimpleNamespace(thread_id="thread-cold-empty")
        caches._store_models_cache(enable_memories=False, models_data=[])
        _setup_codex(mock_codex, models=[])

        response = self.client.post(
            reverse("new_session"),
            data={
                "prompt": "do thing",
                "cwd": self.REPO,
                "model": "",
                "reasoning_effort": "high",
                "rendered_model": "",
                "rendered_reasoning_effort": "high",
            },
        )

        self.assertEqual(response.status_code, 302)
        self._assert_new_session_spawn(
            mock_spawn,
            reasoning_effort="high",
        )

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_rejects_unsupported_model_effort_override(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        _setup_codex(
            mock_codex,
            models=[_make_model("gpt-default", is_default=True)],
        )

        response = self.client.post(
            reverse("new_session"),
            data={
                "prompt": "do thing",
                "cwd": self.REPO,
                "model": "gpt-default",
                "reasoning_effort": "xhigh",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertContains(
            response,
            "reasoning effort 'xhigh' is not supported by model 'gpt-default'",
            status_code=400,
        )
        mock_spawn.assert_not_called()

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_rejects_unadvertised_effort_without_constraints(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        cases = ("unconstrained catalog", "empty catalog")

        for label in cases:
            with self.subTest(label=label):
                self._clear_models_cache()
                client = Client()
                model = _make_model("provider-model", is_default=True)
                model.supported_reasoning_efforts = []
                models = [model] if label == "unconstrained catalog" else []
                _setup_codex(mock_codex, models=models)
                if models:
                    caches._store_models_cache(
                        enable_memories=False,
                        models_data=models,
                    )
                _seed_cookies(
                    client,
                    **{
                        _MODEL_COOKIE: "provider-model",
                        "hitch_reasoning_effort": "provider-effort",
                    },
                )

                response = client.post(
                    reverse("new_session"),
                    data={
                        "prompt": "do thing",
                        "cwd": self.REPO,
                        "model": "provider-model",
                        "reasoning_effort": "crafted-effort",
                    },
                )

                self.assertContains(
                    response,
                    "invalid reasoning effort",
                    status_code=400,
                )
                mock_spawn.assert_not_called()

    def test_input_image_upload_handler_rejects_limits_during_parse(self) -> None:
        with patch("hitch.main.runtime.input_images._INPUT_IMAGE_MAX_BYTES", 8):
            handler = input_images._InputImageLimitUploadHandler()
            with self.assertRaisesMessage(
                SuspiciousOperation,
                "image attachment is too large",
            ):
                handler.new_file(
                    "input_images",
                    "screen.png",
                    "image/png",
                    9,
                )

            handler = input_images._InputImageLimitUploadHandler()
            handler.new_file("input_images", "screen.png", "image/png", None)
            with self.assertRaisesMessage(
                SuspiciousOperation,
                "image attachment is too large",
            ):
                handler.receive_data_chunk(b"123456789", 0)

        handler = input_images._InputImageLimitUploadHandler()
        with self.assertRaisesMessage(
            SuspiciousOperation,
            "at most 4 image attachments are allowed",
        ):
            for index in range(5):
                handler.new_file(
                    "input_images",
                    f"screen-{index}.png",
                    "image/png",
                    1,
                )

    def test_input_image_request_size_cap_runs_before_parse(self) -> None:
        request = RequestFactory().post(reverse("new_session"), data={})
        request.META["CONTENT_LENGTH"] = str(input_images._INPUT_IMAGE_MAX_REQUEST_BYTES + 1)

        self.assertEqual(
            input_images._input_image_request_size_error(request),
            "image attachments are too large",
        )

    def test_input_image_upload_limiter_handles_cased_multipart_before_csrf(
        self,
    ) -> None:
        def view(request: Any) -> Any:
            self.assertIsInstance(
                request.upload_handlers[0],
                input_images._InputImageLimitUploadHandler,
            )
            return HttpResponse("ok")

        request = RequestFactory().generic("POST", reverse("new_session"), data=b"")
        request.content_type = "Multipart/form-data"
        request.META["CONTENT_TYPE"] = "Multipart/form-data; boundary=BOUNDARY"
        cast(Any, request)._dont_enforce_csrf_checks = True

        response = input_images._limit_input_image_uploads(view)(request)

        self.assertEqual(response.status_code, 200)
        self.assertTrue(getattr(new_session_views.new_session, "csrf_exempt", False))
        self.assertTrue(getattr(message_views.send_message, "csrf_exempt", False))

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_upload_limited_new_session_still_enforces_csrf(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        mock_spawn.return_value = SimpleNamespace(thread_id="thread-xyz")
        _setup_codex(mock_codex, models=[])
        client = Client(enforce_csrf_checks=True)
        url = reverse("new_session")

        denied = client.post(
            url,
            data={
                "prompt": "Use this screenshot",
                "cwd": self.REPO,
                "input_images": SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png"),
            },
        )

        self.assertEqual(denied.status_code, 403)
        mock_spawn.assert_not_called()

        client.get(reverse("index"))
        token = client.cookies["csrftoken"].value
        allowed = client.post(
            url,
            data={
                "csrfmiddlewaretoken": token,
                "prompt": "Use this screenshot",
                "cwd": self.REPO,
                "input_images": SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png"),
            },
        )

        self.assertEqual(allowed.status_code, 302)
        mock_spawn.assert_called_once()

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_rejects_invalid_image_uploads_before_spawn(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        _setup_codex(mock_codex, models=[])
        cases: list[tuple[str, object, str]] = [
            (
                "too many",
                [SimpleUploadedFile(f"screen-{index}.png", _PNG_BYTES, content_type="image/png") for index in range(5)],
                "at most 4 image attachments are allowed",
            ),
            (
                "empty",
                SimpleUploadedFile("screen.png", b"", content_type="image/png"),
                "image attachment is empty",
            ),
            (
                "bad magic",
                SimpleUploadedFile("screen.png", b"not an image", content_type="image/png"),
                "image attachment must be PNG, JPEG, GIF, or WebP",
            ),
        ]

        with (
            tempfile.TemporaryDirectory() as raw,
            override_settings(CODEX_EVENTS_DIR=Path(raw)),
        ):
            for label, upload, message in cases:
                with self.subTest(label=label):
                    mock_spawn.reset_mock()
                    response = self.client.post(
                        reverse("new_session"),
                        data={
                            "prompt": "Use the screenshot",
                            "cwd": self.REPO,
                            "input_images": upload,
                        },
                    )

                    self.assertContains(response, message, status_code=400)
                    mock_spawn.assert_not_called()
                    self.assertFalse((Path(raw) / "attachments").exists())

            with patch("hitch.main.runtime.input_images._INPUT_IMAGE_MAX_BYTES", len(_PNG_BYTES) - 1):
                response = self.client.post(
                    reverse("new_session"),
                    data={
                        "prompt": "Use the screenshot",
                        "cwd": self.REPO,
                        "input_images": SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png"),
                    },
                )

            self.assertContains(response, "image attachment is too large", status_code=400)
            mock_spawn.assert_not_called()
            self.assertFalse((Path(raw) / "attachments").exists())

            with (
                patch(
                "os.fdopen",
                side_effect=lambda fd, *_args: _FailingUploadWriter(fd),
                ),
                self.assertLogs("hitch.main.views", level="ERROR"),
            ):
                response = self.client.post(
                    reverse("new_session"),
                    data={
                        "prompt": "Use the screenshot",
                        "cwd": self.REPO,
                        "input_images": SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png"),
                    },
                )

            self.assertContains(
                response,
                "failed to save image attachment",
                status_code=400,
            )
            self.assertNotContains(response, "disk full", status_code=400)
            mock_spawn.assert_not_called()
            attachments = Path(raw) / "attachments"
            self.assertTrue(attachments.exists())
            self.assertEqual([path for path in attachments.rglob("*") if path.is_file()], [])

            real_fdopen = os.fdopen
            fdopen_calls = 0

            def fail_second_file(fd: int, *args: Any, **kwargs: Any) -> Any:
                nonlocal fdopen_calls
                fdopen_calls += 1
                if fdopen_calls == 2:
                    return _FailingUploadWriter(fd)
                return real_fdopen(fd, *args, **kwargs)

            with (
                patch(
                "os.fdopen",
                side_effect=fail_second_file,
                ),
                self.assertLogs("hitch.main.views", level="ERROR"),
            ):
                response = self.client.post(
                    reverse("new_session"),
                    data={
                        "prompt": "Use the screenshots",
                        "cwd": self.REPO,
                        "input_images": [
                            SimpleUploadedFile("first.png", _PNG_BYTES, content_type="image/png"),
                            SimpleUploadedFile("second.png", _PNG_BYTES, content_type="image/png"),
                        ],
                    },
                )

            self.assertContains(
                response,
                "failed to save image attachment",
                status_code=400,
            )
            self.assertEqual([path for path in attachments.rglob("*") if path.is_file()], [])

    def test_image_upload_read_failure_returns_generic_error(self) -> None:
        with self.assertLogs("hitch.main.views", level="ERROR"):
            _extension, error = common_views._uploaded_input_image_extension(
                _UnreadableUpload("screen.png", _PNG_BYTES, content_type="image/png")
            )

        self.assertEqual(error, "failed to read image attachment")
        assert error is not None
        self.assertNotIn("/tmp/private", error)


    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_treats_commands_as_literal_text(
        self, discover: MagicMock, spawn: MagicMock, codex: MagicMock,
    ) -> None:
        discover.return_value = [Path(self.REPO)]
        _setup_codex(codex)
        for prompt in ("/plan something", "/pr", "/pr-now", "/qa", "/fix-pr", "/btw"):
            with self.subTest(prompt=prompt):
                spawn.reset_mock()
                spawn.return_value = SimpleNamespace(thread_id=prompt[1:])
                response = self.client.post(reverse("new_session"), {"prompt": prompt, "cwd": self.REPO})
                self.assertEqual(response.status_code, 302)
                self.assertEqual(spawn.call_args.kwargs["prompt"], prompt)
                self.assertNotIn("plan_mode", spawn.call_args.kwargs)

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/repo")])
    @patch("hitch.main.views.common.Codex")
    def test_new_session_page_prefills_prompt_and_project_from_query(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        project = _make_project()
        _setup_codex(mock_codex)
        prompt = "Debug and fix the user's issue from session UID thread-1.\n\nUser issue: "

        response = self.client.get(reverse("new_session"), {"prompt": prompt, "project": str(project.pk)})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, html.escape(prompt))
        self.assertContains(response, f'value="{project.pk}" selected')

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/other")])
    @patch("hitch.main.views.common.Codex")
    def test_new_session_page_rejects_unavailable_project_from_query(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        project = _make_project()
        _setup_codex(mock_codex)

        response = self.client.get(reverse("new_session"), {"prompt": "debug this", "project": str(project.pk)})

        self.assertEqual(response.status_code, 404)

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/repo")])
    @patch("hitch.main.views.common.Codex")
    def test_new_session_page_prefills_bare_repo_cwd_from_query(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        project = _make_project()
        _setup_codex(mock_codex)

        response = self.client.get(reverse("new_session"), {"prompt": "debug this", "cwd": "/repo"})

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "debug this")
        self.assertContains(response, 'value="__bare_repo__" selected')
        self.assertContains(response, '<option value="/repo" selected>')
        self.assertNotContains(response, f'value="{project.pk}" selected')

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/repo"), Path("/other")])
    @patch("hitch.main.views.common.Codex")
    def test_remembered_bare_repo_takes_precedence_over_first_project(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        _make_project()
        _setup_codex(mock_codex)
        _seed_cookies(self.client, hitch_last_selected_repo="/other")
        response = self.client.get(reverse("new_session"))
        self.assertContains(response, 'value="__bare_repo__" selected')
        self.assertContains(response, '<option value="/other" selected>')

    @patch("hitch.main.repos.discover_repos", return_value=[Path("/other")])
    @patch("hitch.main.views.common.Codex")
    def test_new_session_page_rejects_unavailable_bare_repo_cwd(
        self, mock_codex: MagicMock, _mock_discover: MagicMock
    ) -> None:
        _setup_codex(mock_codex)

        response = self.client.get(reverse("new_session"), {"cwd": "/repo"})

        self.assertEqual(response.status_code, 404)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_remembers_selected_repo_in_account_settings(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        user_model = get_user_model()
        user = user_model.objects.create_user("dev@example.com", password="StrongPass123!")
        self.client.force_login(user)
        other_repo = "/home/user/other"
        mock_discover.return_value = [Path(self.REPO), Path(other_repo)]
        mock_spawn.return_value = SimpleNamespace(thread_id="thread-xyz")
        _setup_codex(mock_codex, models=[])

        response = self.client.post(
            reverse("new_session"),
            data={"prompt": "do thing", "cwd": other_repo},
        )

        self.assertEqual(response.status_code, 302)
        settings = UserSettings.objects.get(user=user)
        self.assertEqual(settings.last_selected_repo, other_repo)
        self.assertEqual(_cookie_value(response, _LAST_SELECTED_REPO_COOKIE), other_repo)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_auto_pr_precedence_matrix(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        _setup_codex(mock_codex, models=[])
        cases: list[dict[str, Any]] = [
            {
                "name": "posted override enables bare repo",
                "post_auto_pr": "true",
                "expected": True,
            },
            {
                "name": "posted override disables global setting",
                "global_auto_pr": "true",
                "post_auto_pr": "false",
                "expected": False,
            },
            {
                "name": "project on sets default",
                "project_auto_pr_mode": Project.AUTO_PR_ON,
                "expected": True,
            },
            {
                "name": "project off overrides global setting",
                "global_auto_pr": "true",
                "project_auto_pr_mode": Project.AUTO_PR_OFF,
                "expected": False,
            },
            {
                "name": "posted override disables project setting",
                "project_auto_pr_mode": Project.AUTO_PR_ON,
                "post_auto_pr": "false",
                "expected": False,
            },
        ]

        for index, case in enumerate(cases):
            with self.subTest(case["name"]):
                client = Client()
                thread_id = f"thread-{index}"
                repo = f"{self.REPO}-{index}" if "project_auto_pr_mode" in case else self.REPO
                data = {"prompt": "do thing"}
                project_auto_pr_mode = case.get("project_auto_pr_mode")
                if project_auto_pr_mode is None:
                    data["cwd"] = repo
                else:
                    project = _make_project(
                        name=f"Hitch {index}",
                        repo_path=repo,
                        auto_pr_mode=project_auto_pr_mode,
                    )
                    data["project"] = str(project.pk)
                if "post_auto_pr" in case:
                    data["auto_pr"] = case["post_auto_pr"]
                if "global_auto_pr" in case:
                    _seed_cookies(client, **{_AUTO_PR_COOKIE: case["global_auto_pr"]})
                mock_discover.return_value = [Path(repo)]
                mock_spawn.return_value = SimpleNamespace(thread_id=thread_id)
                mock_spawn.reset_mock()

                response = client.post(reverse("new_session"), data=data)

                self.assertEqual(response.status_code, 302)
                metadata = SessionMetadata.objects.get(thread_id=thread_id)
                self.assertEqual(metadata.auto_pr_enabled, case["expected"])
                expected_spawn: dict[str, Any] = {
                    "cwd": repo,
                    "prompt": "do thing",
                    "hitch_extra_instructions": hitch_instructions_for_turn(
                        None,
                        auto_pr_enabled=case["expected"],
                    ),
                    "developer_instructions": None,
                    "model": None,
                    "reasoning_effort": None,
                    "sandbox_policy": None,
                    "approval_mode": "auto_review",
                }
                if case["expected"]:
                    expected_spawn["agent_kind"] = agent_tasks.PR_PUBLISH_AGENT_KIND
                    expected_spawn["user_message_index"] = 0
                mock_spawn.assert_called_once_with(**expected_spawn)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_forwards_cookie_settings_to_spawn_matrix(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        codex = _setup_codex(mock_codex, models=[])
        cases: list[tuple[str, dict[str, str], dict[str, Any]]] = [
            (
                "extra prompt",
                {_EXTRA_SYSTEM_PROMPT_COOKIE: _encode_extra_system_prompt("  Always run focused tests.  ")},
                {"developer_instructions": "Always run focused tests."},
            ),
            (
                "model effort sandbox",
                {
                    "hitch_model": "gpt-5",
                    "hitch_reasoning_effort": "high",
                    "hitch_sandbox_policy": "workspaceWrite",
                },
                {
                    "model": "gpt-5",
                    "reasoning_effort": "high",
                    "sandbox_policy": "workspaceWrite",
                },
            ),
            ("memories", {_ENABLE_MEMORIES_COOKIE: "true"}, {"enable_memories": True}),
            (
                "web search",
                {_WEB_SEARCH_COOKIE: "live"},
                {"web_search_mode": "live"},
            ),
            (
                "deny all approval",
                {"hitch_approval_mode": "deny_all"},
                {"approval_mode": "deny_all"},
            ),
            (
                "prompt user approval",
                {"hitch_approval_mode": "prompt_user"},
                {"approval_mode": "prompt_user"},
            ),
        ]

        for index, (label, cookies, expected) in enumerate(cases):
            with self.subTest(label=label):
                self._clear_models_cache()
                client = Client()
                codex.models.return_value.data = (
                    [_make_model("gpt-5", is_default=True)] if "hitch_model" in cookies else []
                )
                mock_spawn.return_value = SimpleNamespace(thread_id=f"thread-{index}")
                mock_spawn.reset_mock()
                _seed_cookies(client, **cookies)

                response = client.post(
                    reverse("new_session"),
                    data={"prompt": "do thing", "cwd": self.REPO},
                )

                self.assertEqual(response.status_code, 302)
                self._assert_new_session_spawn(mock_spawn, **expected)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_hitch_instructions_are_separate_from_new_session_prompts(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        _setup_codex(mock_codex, models=[_make_model("gpt-default", is_default=True)])
        project = _make_project(repo_path=self.REPO, extra_system_prompt="Use project fixtures.")
        cases = ((False, False), (True, False), (True, True))
        for index, (guidance_override, (auto_pr, image_only)) in enumerate(
            product((None, "Use my Hitch workflow.\nKeep explanations brief.", ""), cases)
        ):
            with (
                self.subTest(
                    guidance=guidance_override, auto_pr=auto_pr, image=image_only
                ),
                tempfile.TemporaryDirectory() as raw,
                override_settings(CODEX_EVENTS_DIR=Path(raw)),
            ):
                client = Client()
                _seed_cookies(
                    client,
                    **{
                        _HITCH_EXTRA_INSTRUCTIONS_COOKIE: _encode_hitch_extra_instructions_cookie(guidance_override),
                        _EXTRA_SYSTEM_PROMPT_COOKIE: _encode_extra_system_prompt("Use personal conventions."),
                    },
                )
                mock_spawn.reset_mock()
                mock_spawn.return_value = SimpleNamespace(thread_id=f"guidance-{index}")
                prompt = "" if image_only else "Implement this.\n\nKeep this user text intact."
                data: dict[str, Any] = {
                    "prompt": prompt,
                    "project": str(project.pk),
                    "auto_pr": str(auto_pr).lower(),
                }
                if image_only:
                    data["input_images"] = SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png")

                response = client.post(reverse("new_session"), data=data)

                self.assertEqual(response.status_code, 302)
                expected: dict[str, Any] = {
                    "developer_instructions": "Use personal conventions.\n\nUse project fixtures.",
                    "hitch_extra_instructions": hitch_instructions_for_turn(
                        guidance_override, auto_pr_enabled=auto_pr
                    ),
                    "model": "gpt-default",
                    "reasoning_effort": "high",
                }
                if auto_pr and guidance_override != "":
                    expected.update(agent_kind=agent_tasks.PR_PUBLISH_AGENT_KIND, user_message_index=0)
                if image_only:
                    image_paths = mock_spawn.call_args.kwargs["input_image_paths"]
                    self.assertEqual(len(image_paths), 1)
                    self.assertEqual(Path(image_paths[0]).read_bytes(), _PNG_BYTES)
                    expected["input_image_paths"] = image_paths
                self._assert_new_session_spawn(mock_spawn, prompt=prompt, **expected)

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_rejects_invalid_web_search_override(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        _setup_codex(mock_codex, models=[])

        response = self.client.post(
            reverse("new_session"),
            data={
                "prompt": "do thing",
                "cwd": self.REPO,
                "web_search_mode": "maybe",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertContains(response, "invalid web search setting", status_code=400)
        mock_spawn.assert_not_called()

    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_new_session_rejects_invalid_worktree_override(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        _setup_codex(mock_codex, models=[])

        response = self.client.post(
            reverse("new_session"),
            data={
                "prompt": "do thing",
                "cwd": self.REPO,
                "use_worktrees": "maybe",
            },
        )

        self.assertEqual(response.status_code, 400)
        self.assertContains(response, "invalid worktree setting", status_code=400)
        mock_spawn.assert_not_called()

    @patch("hitch.main.views.common.create_worktree_for_session")
    @patch("hitch.main.repos.pull_default_branch_from_origin")
    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    def test_auto_pull_failure_blocks_new_session(
        self,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
        mock_pull: MagicMock,
        mock_create_worktree: MagicMock,
    ) -> None:
        project = _make_project(repo_path=self.REPO, auto_pull_enabled=True)
        _setup_codex(mock_codex, models=[])
        _seed_cookies(self.client, **{_USE_WORKTREES_COOKIE: "true"})
        mock_pull.side_effect = repos_module.AutoPullError("project repository has uncommitted changes")

        response = self.client.post(
            reverse("new_session"),
            data={"prompt": "do thing", "project": str(project.pk)},
        )

        self.assertEqual(response.status_code, 400)
        self.assertContains(
            response,
            "could not update project before session: project repository has uncommitted changes",
            status_code=400,
        )
        mock_create_worktree.assert_not_called()
        mock_spawn.assert_not_called()

    @patch("hitch.main.views.common.create_worktree_for_session")
    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_managed_worktree_respects_explicit_sandbox_setting(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
        mock_create_worktree: MagicMock,
    ) -> None:
        worktree = Path("/home/user/.hitch/worktrees/proj/20260516120000-abcdef12")
        mock_discover.return_value = [Path(self.REPO)]
        mock_create_worktree.return_value = ManagedWorktree(
            path=worktree,
            branch="hitch/proj/20260516120000-abcdef12",
            source_repo=Path(self.REPO),
        )
        mock_spawn.return_value = SimpleNamespace(thread_id="thread-xyz")
        _setup_codex(mock_codex, models=[])
        _seed_cookies(
            self.client,
            **{
                _USE_WORKTREES_COOKIE: "true",
                _SANDBOX_COOKIE: "readOnly",
            },
        )

        response = self.client.post(
            reverse("new_session"),
            data={"prompt": "do thing", "cwd": self.REPO},
        )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(mock_spawn.call_args.kwargs["sandbox_policy"], "readOnly")

    @patch("hitch.main.views.common.Codex")
    def test_pid_write_failure_preserves_launched_worktree_and_images(self, mock_codex: MagicMock) -> None:
        real_filter = CodexInstance.objects.filter

        def fail_pid_claim(**kwargs: Any) -> Any:
            if kwargs.get("pid") == 0:
                raise DatabaseError("locked")
            return real_filter(**kwargs)

        _setup_codex(mock_codex, models=[])
        _seed_cookies(self.client, **{_USE_WORKTREES_COOKIE: "true"})
        with tempfile.TemporaryDirectory() as raw:
            worktree = ManagedWorktree(path=Path(raw), branch="hitch/test", source_repo=Path(self.REPO))
            with (
                override_settings(CODEX_EVENTS_DIR=Path(raw)),
                patch("hitch.main.repos.discover_repos", return_value=[Path(self.REPO)]),
                patch.object(common_views, "create_worktree_for_session", return_value=worktree),
                patch.object(common_views, "cleanup_worktree") as cleanup,
                patch("hitch.main.runtime.app_server_pool.run_codex_op_with_retry", return_value=("live", None)),
                patch("hitch.main.runtime.codex_pool._launch_worker_process", return_value=SimpleNamespace(pid=42)),
                patch.object(CodexInstance.objects, "filter", side_effect=fail_pid_claim),
                self.assertLogs("hitch.main.runtime.codex_pool", level="ERROR"),
            ):
                response = self.client.post(reverse("new_session"), data={
                    "prompt": "work", "cwd": self.REPO,
                    "input_images": SimpleUploadedFile("screen.png", _PNG_BYTES, content_type="image/png"),
                })
            self.assertEqual(response.status_code, 302)
            cleanup.assert_not_called()
            worker = CodexInstance.objects.get(thread_id="live")
            self.assertTrue(worker.is_active)
            self.assertEqual(Path(worker.input_image_paths[0]).read_bytes(), _PNG_BYTES)

    @patch("hitch.main.views.common.cleanup_worktree")
    @patch("hitch.main.views.common.create_worktree_for_session")
    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_cleans_up_managed_worktree_when_upload_validation_fails(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
        mock_create_worktree: MagicMock,
        mock_cleanup: MagicMock,
    ) -> None:
        worktree = ManagedWorktree(
            path=Path("/home/user/.hitch/worktrees/proj/20260516120000-abcdef12"),
            branch="hitch/proj/20260516120000-abcdef12",
            source_repo=Path(self.REPO),
        )
        mock_discover.return_value = [Path(self.REPO)]
        mock_create_worktree.return_value = worktree
        _setup_codex(mock_codex, models=[])
        _seed_cookies(self.client, **{_USE_WORKTREES_COOKIE: "true"})

        response = self.client.post(
            reverse("new_session"),
            data={
                "prompt": "use this screenshot",
                "cwd": self.REPO,
                "input_images": SimpleUploadedFile("screen.png", b"not an image", content_type="image/png"),
            },
        )

        self.assertContains(
            response,
            "image attachment must be PNG, JPEG, GIF, or WebP",
            status_code=400,
        )
        mock_cleanup.assert_called_once_with(worktree)
        mock_spawn.assert_not_called()

    @patch("hitch.main.views.common.cleanup_worktree")
    @patch("hitch.main.views.common.create_worktree_for_session")
    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_preserves_spawn_error_when_managed_worktree_cleanup_fails(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
        mock_create_worktree: MagicMock,
        mock_cleanup: MagicMock,
    ) -> None:
        worktree = ManagedWorktree(
            path=Path("/home/user/.hitch/worktrees/proj/20260516120000-abcdef12"),
            branch="hitch/proj/20260516120000-abcdef12",
            source_repo=Path(self.REPO),
        )
        mock_discover.return_value = [Path(self.REPO)]
        mock_create_worktree.return_value = worktree
        mock_spawn.side_effect = RuntimeError("spawn failed")
        mock_cleanup.side_effect = WorktreeCleanupError("cleanup failed")
        _setup_codex(mock_codex, models=[])
        _seed_cookies(self.client, **{_USE_WORKTREES_COOKIE: "true"})

        with (
            self.assertLogs("hitch.main.views", level="ERROR") as logs,
            self.assertRaisesRegex(RuntimeError, "spawn failed"),
        ):
            self.client.post(
                reverse("new_session"),
                data={"prompt": "do thing", "cwd": self.REPO},
            )

        mock_cleanup.assert_called_once_with(worktree)
        self.assertIn("failed to clean up managed worktree", logs.output[0])

    @patch("hitch.main.views.common.create_worktree_for_session")
    @patch("hitch.main.views.common.Codex")
    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_reports_worktree_creation_failure(
        self,
        mock_discover: MagicMock,
        mock_spawn: MagicMock,
        mock_codex: MagicMock,
        mock_create_worktree: MagicMock,
    ) -> None:
        mock_discover.return_value = [Path(self.REPO)]
        mock_create_worktree.side_effect = WorktreeCreationError("boom")
        _setup_codex(mock_codex, models=[])
        _seed_cookies(self.client, **{_USE_WORKTREES_COOKIE: "true"})

        response = self.client.post(
            reverse("new_session"),
            data={"prompt": "do thing", "cwd": self.REPO},
        )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.content, b"boom")
        mock_spawn.assert_not_called()

    @patch("hitch.main.runtime.codex_pool.spawn_new_session")
    @patch("hitch.main.repos.discover_repos")
    def test_rejects_invalid_input(self, mock_discover: MagicMock, mock_spawn: MagicMock) -> None:
        mock_discover.return_value = [Path(self.REPO)]

        cases: list[tuple[dict[str, str], str]] = [
            ({"prompt": "", "cwd": self.REPO}, "empty prompt"),
            ({"prompt": "hello", "cwd": ""}, "missing cwd"),
            ({"prompt": "hello", "cwd": "/etc"}, "cwd outside allowed list"),
        ]
        for data, label in cases:
            with self.subTest(label=label):
                mock_spawn.reset_mock()
                response = self.client.post(reverse("new_session"), data=data)
                self.assertEqual(response.status_code, 400)
                mock_spawn.assert_not_called()

    @patch("hitch.main.repos.discover_repos")
    @patch("hitch.main.views.common.Codex")
    def test_renders_get(self, mock_codex: MagicMock, mock_discover: MagicMock) -> None:
        _setup_codex(mock_codex)
        mock_discover.return_value = []

        response = self.client.get(reverse("new_session"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Start a new session")
        self.assertContains(response, 'class="new-session-form"')
        self.assertContains(response, 'class="new-session-close"')
        self.assertContains(response, 'aria-label="Cancel new session"')
        self.assertContains(response, ">Cancel</a>", count=1)
        self.assertContains(response, "No recent prompts yet for this project.")
        self.assertEqual(response.context["recent_prompts"], [])

    @patch("hitch.main.repos.discover_repos", return_value=[])
    @patch("hitch.main.views.common.Codex")
    def test_recent_prompts_store_only_new_initial_prompts_and_keep_latest_twenty(
        self, mock_codex: MagicMock, _mock_discover: MagicMock,
    ) -> None:
        _setup_codex(mock_codex)
        CodexInstance.objects.create(
            pid=0, thread_id="existing", cwd=self.REPO, prompt="Old worker prompt",
            status=CodexInstance.STATUS_COMPLETED,
        )
        response = self.client.get(reverse("new_session"))
        self.assertEqual(response.context["recent_prompts"], [])

        prompts = [f"Prompt {index}" for index in range(22)]
        prompts[-1] = 'Full prompt\n<script>alert("unsafe")</script> & quotes'
        for prompt in prompts:
            remember_initial_prompt(prompt)
        remember_initial_prompt("")
        remember_initial_prompt(" \n\t ")
        response = self.client.get(reverse("new_session"))

        self.assertEqual(
            response.context["recent_prompts"],
            [{"prompt": prompt, "project_id": None} for prompt in reversed(prompts[2:])],
        )
        self.assertContains(response, 'data-recent-prompt="', count=20)
        self.assertNotContains(response, '<script>alert("unsafe")</script>')
        self.assertNotContains(response, "Old worker prompt")

        remember_initial_prompt("A new submitted prompt")
        self.assertEqual(RecentPrompt.objects.count(), 20)
        self.assertEqual(RecentPrompt.objects.latest("pk").prompt, "A new submitted prompt")
        self.assertFalse(RecentPrompt.objects.filter(prompt=prompts[2]).exists())
        with (
            patch.object(RecentPrompt.objects, "create", side_effect=DatabaseError("locked")),
            self.assertLogs("hitch.main.sessions.prompt_history", level="ERROR"),
        ):
            remember_initial_prompt("Already accepted by worker")
        self.assertEqual(RecentPrompt.objects.count(), 20)

    def test_recent_prompts_retain_twenty_per_project(self) -> None:
        project = _make_project()
        SessionMetadata.objects.create(
            thread_id="hidden-thread", project=project, codex_thread_source="subagent",
        )
        remember_initial_prompt("Bare repo prompt")
        for index in range(22):
            thread_id = f"project-thread-{index}"
            SessionMetadata.objects.create(thread_id=thread_id, project=project)
            remember_initial_prompt(f"Project prompt {index}", thread_id)
        remember_initial_prompt("Hidden prompt", "hidden-thread")
        self.assertEqual(RecentPrompt.objects.filter(project=project).count(), 20)
        self.assertEqual(
            RecentPrompt.objects.filter(project=project).earliest("pk").prompt,
            "Project prompt 2",
        )
        self.assertEqual(RecentPrompt.objects.get(project=None).prompt, "Bare repo prompt")
        project.delete()
        self.assertEqual(RecentPrompt.objects.count(), 1)

    def test_recent_prompt_infers_project_unless_explicitly_cleared(self) -> None:
        project = _make_project()
        for metadata_fields in (None, {}, {"project_cleared": True}):
            with self.subTest(metadata=metadata_fields):
                SessionMetadata.objects.all().delete()
                if metadata_fields is not None:
                    SessionMetadata.objects.create(
                        thread_id="imported", cwd=project.repo_path, **metadata_fields,
                    )
                remember_initial_prompt("Initial prompt", "imported", cwd=project.repo_path)
                self.assertEqual(
                    RecentPrompt.objects.latest("pk").project,
                    None if metadata_fields else project,
                )
        SessionMetadata.objects.all().delete()
        CodexInstance.objects.create(
            pid=0, thread_id="active", cwd=project.repo_path, prompt="Initial prompt",
        )
        remember_initial_prompt("Initial prompt", "active")
        self.assertEqual(RecentPrompt.objects.latest("pk").project, project)

    @override_settings(HITCH_HOSTS=["local", "remote"], HITCH_HOST_ID="local")
    @patch("hitch.main.repos.discover_repos", return_value=[])
    @patch("hitch.main.caches._start_models_refresh_thread")
    def test_sync_on_empty_host_browser(self, _refresh: MagicMock, _discover: MagicMock) -> None:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import expect, sync_playwright

        with override_settings(HITCH_HOST_ID="remote"):
            project = _make_project()
        response = self.client.get("/sessions/new/?host=local")
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"playwright browser unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 375, "height": 812})
                page.route("**/sessions/new/", lambda r: r.fulfill(content_type="text/html", body=response.content))
                page.goto("http://testserver/sessions/new/")
                sync = page.get_by_role("button", name="Sync")
                start = page.locator("[data-new-session-submit]")
                project_select = page.locator("[data-new-session-project]")
                expect(project_select).to_have_value(str(project.pk))
                expect(start).to_be_disabled()
                page.locator("#new-session-prompt").fill("keep this draft")
                page.route("**/projects/sync/?host=local", lambda r: r.fulfill(status=400, json={"error": "Failed"}))
                sync.click()
                expect(page.get_by_role("alert")).to_have_text("Failed")
                expect(start).to_be_disabled()
                project_select.select_option("__bare_repo__")
                expect(sync).to_be_hidden()
                expect(start).to_be_disabled()
                project_select.select_option(str(project.pk))
                page.route("**/projects/sync/?host=local", lambda r: r.fulfill(json={"repo": "/repo"}))
                sync.click()
                expect(start).to_be_enabled()
                expect(sync).to_be_hidden()
                expect(page.locator("#new-session-prompt")).to_have_value("keep this draft")
                project_select.select_option("__bare_repo__")
                expect(page.locator("#new-session-cwd")).to_have_value("/repo")
            finally:
                browser.close()

    @patch("hitch.main.repos.discover_repos", return_value=[])
    @patch("hitch.main.views.common.Codex")
    def test_recent_prompt_picker_browser(
        self, mock_codex: MagicMock, _mock_discover: MagicMock,
    ) -> None:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright

        _setup_codex(mock_codex)
        prompt = 'First line\n<script>alert("unsafe")</script> & "quoted"\n' + "long text " * 100
        project = _make_project()
        empty_project = _make_project(name="Empty project", repo_path="/empty")
        _mock_discover.return_value = [Path(project.repo_path), Path(empty_project.repo_path)]
        SessionMetadata.objects.create(thread_id="project-thread", project=project)
        remember_initial_prompt("Bare repo prompt")
        remember_initial_prompt(prompt, "project-thread")
        response = self.client.get(
            reverse("new_session"),
            {"prompt": "Existing draft", "project": str(project.pk)},
        )
        self.assertNotContains(response, "data-plan-toggle")
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"playwright browser unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 375, "height": 812})
                page.set_content(response.content.decode())
                history = page.locator("[data-prompt-history]")
                trigger = history.locator("summary")
                textarea = page.locator("#new-session-prompt")
                project_select = page.locator("[data-new-session-project]")
                visible_entries = history.locator("[data-recent-prompt]:visible")
                self.assertEqual(page.locator("[data-slash-trigger]").count(), 0)
                self.assertTrue(page.locator("[data-settings-effort-select]").is_enabled())
                trigger.focus()
                page.keyboard.press("Enter")
                self.assertTrue(history.evaluate("element => element.open"))
                page.keyboard.press("Escape")
                self.assertFalse(history.evaluate("element => element.open"))
                self.assertTrue(trigger.evaluate("element => element === document.activeElement"))
                self.assertEqual(textarea.input_value(), "Existing draft")
                trigger.click()
                page.locator("#new-session-title").click()
                self.assertFalse(history.evaluate("element => element.open"))
                trigger.click()
                self.assertEqual(visible_entries.count(), 1)
                self.assertEqual(visible_entries.inner_text(), prompt)
                project_select.select_option(str(empty_project.pk))
                self.assertEqual(visible_entries.count(), 0)
                self.assertTrue(history.locator("[data-prompt-history-empty]").is_visible())
                bare_value = project_select.locator("option").last.get_attribute("value")
                assert bare_value is not None
                project_select.select_option(bare_value)
                self.assertEqual(visible_entries.inner_text(), "Bare repo prompt")
                project_select.select_option(str(project.pk))
                self.assertEqual(visible_entries.inner_text(), prompt)
                self.assertFalse(history.locator("[data-prompt-history-empty]").is_visible())
                self.assertEqual(textarea.input_value(), "Existing draft")
                trigger.focus()
                bounds = history.locator(".prompt-history-panel").bounding_box()
                assert bounds is not None
                self.assertGreaterEqual(bounds["x"], 0)
                self.assertLessEqual(bounds["x"] + bounds["width"], 375)
                textarea.evaluate("element => element.setCustomValidity('Enter a prompt')")
                page.keyboard.press("Tab")
                page.keyboard.press("Enter")
                self.assertEqual(textarea.input_value(), prompt)
                self.assertEqual(textarea.evaluate("element => element.validationMessage"), "")
                self.assertTrue(textarea.evaluate("element => element === document.activeElement"))
                self.assertFalse(history.evaluate("element => element.open"))
                self.assertEqual(page.url, "about:blank")
            finally:
                browser.close()
