import json
import tempfile
from pathlib import Path
from typing import Any, override

from django.test import TestCase

from hitch.main.runtime import rollout


def _line(line_type: str, payload: dict[str, Any], *, timestamp: str = "2025-01-05T12:00:00Z") -> str:
    return json.dumps({"timestamp": timestamp, "type": line_type, "payload": payload})


def _func_call(call_id: str, cmd: str | int | None, *, name: str = "exec_command", arg_key: str = "cmd") -> str:
    arguments: Any
    if cmd is None:
        arguments = None
    elif isinstance(cmd, str) and not cmd.startswith("{") and not cmd.startswith('"'):
        arguments = json.dumps({arg_key: cmd})
    else:
        arguments = cmd
    return _line(
        "response_item",
        {"type": "function_call", "name": name, "arguments": arguments, "call_id": call_id},
    )


def _write_rollout(lines: list[str]) -> Path:
    with tempfile.NamedTemporaryFile(
        prefix="rollout-",
        suffix=".jsonl",
        mode="w",
        delete=False,
    ) as tmp:
        tmp.write("\n".join(lines))
        if lines:
            tmp.write("\n")
        return Path(tmp.name)


class SessionHistoryPageTests(TestCase):
    def test_completed_multimodal_user_and_agent_phases(self) -> None:
        items = [
            {
                "type": "UserMessage",
                "content": [
                    {"type": "text", "text": "Look"},
                    {"type": "image", "url": "private-image"},
                    {"type": "local_image", "path": "/private/image.png"},
                    {"type": "mention", "name": "app", "path": "/private/app"},
                    {"type": "skill", "name": "review", "path": "/private/skill"},
                ],
            },
            {
                "type": "AgentMessage",
                "phase": "commentary",
                "content": [
                    {"type": "Text", "text": "Looking"},
                    {"type": "Text", "text": " now"},
                ],
            },
            {
                "type": "AgentMessage",
                "phase": "final_answer",
                "content": [
                    {"type": "Text", "text": "Done"},
                ],
            },
            {"type": "AgentMessage", "content": None},
            {"type": "AgentMessage", "content": [None, {"type": "Text", "text": 1}]},
        ]
        path = _write_rollout([
            _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
            *[_line("event_msg", {"type": "item_completed", "item": item}) for item in items],
        ])
        self.addCleanup(path.unlink, missing_ok=True)
        prompt = "Look\n[image]\n[image]\n@app\n/review"
        page = rollout.session_history_page(
            path,
            active_user_identity=rollout.SessionHistoryUserIdentity(
                text=prompt,
                prompt="Look",
                started_at=1736078400,
            ),
        )
        assert page is not None
        self.assertEqual([entry["text"] for entry in page.flat_entries], [prompt, "Looking now", "Done"])
        self.assertTrue(page.flat_entries[0]["_hitch_active_user"])
        self.assertEqual([entry.get("phase") for entry in page.flat_entries], [None, "commentary", "final_answer"])
        full = list(rollout.iter_entries(path))
        self.assertEqual([entry["text"] for entry in full], [prompt, "Looking now", "Done"])
        detail = rollout.session_detail_data(path)
        assert detail is not None
        self.assertEqual(detail.latest_collaboration_mode, "plan")

    def test_oversized_completed_messages_preserve_active_boundary_and_phase(self) -> None:
        prompt = "Large prompt " * 6000
        lines = [
            _line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "UserMessage",
                        "content": [{"type": "text", "text": prompt}],
                    },
                },
                timestamp=timestamp,
            )
            for timestamp in ("2025-01-05T11:59:59Z", "2025-01-05T12:00:01Z")
        ]
        lines.append(
            _line(
                "event_msg",
                {
                    "type": "item_completed",
                    "item": {
                        "type": "AgentMessage",
                        "content": [{"type": "Text", "text": "x" * 70000}],
                        "phase": "commentary",
                    },
                },
            )
        )
        path = _write_rollout(lines)
        self.addCleanup(path.unlink, missing_ok=True)
        page = rollout.session_history_page(
            path,
            active_user_identity=rollout.SessionHistoryUserIdentity(
                text=prompt,
                prompt=prompt,
                started_at=1736078400,
            ),
        )
        assert page is not None
        self.assertEqual(len(page.flat_entries), 3)
        self.assertEqual([entry["_hitch_active_user"] for entry in page.flat_entries[:2]], [False, True])
        self.assertEqual(page.flat_entries[-1]["phase"], "commentary")
        self.assertTrue(all(entry["text"] == rollout._HISTORY_OMITTED_MESSAGE for entry in page.flat_entries))
        self.assertEqual(list(rollout.iter_entries(path))[-1]["text"], "x" * 70000)

    def test_oversized_completed_agent_ids_survive_bounded_history(self) -> None:
        for metadata_first in (True, False):
            with self.subTest(metadata_first=metadata_first):
                item_id = 'async-"choice"'
                metadata = {"id": item_id, "delivery": "async", "phase": "final_answer"}
                content = {"content": [{"type": "Text", "text": '"id": "fake" ' * 6000}]}
                item: dict[str, Any] = {"type": "AgentMessage"}
                item.update(metadata if metadata_first else content)
                item.update(content if metadata_first else metadata)
                item["questions"] = [{"title": "Which scope?"}]
                path = _write_rollout([_line("event_msg", {"type": "item_completed", "item": item})])
                self.addCleanup(path.unlink, missing_ok=True)
                page = rollout.session_history_page(path)
                assert page is not None
                self.assertEqual(page.flat_entries[0]["text"], rollout._HISTORY_OMITTED_MESSAGE)
                self.assertEqual(page.flat_entries[0]["async_question_item_id"], item_id)
                self.assertEqual(page.flat_entries[0]["phase"], "final_answer")

    def test_detects_persisted_namespaced_dynamic_tool(self) -> None:
        path = _write_rollout(
            [
                _line(
                    "session_meta",
                    {
                        "dynamic_tools": [
                            {
                                "type": "namespace",
                                "name": "hitch",
                                "tools": [
                                    {"type": "function", "name": "watch_pr"}
                                ],
                            }
                        ]
                    },
                )
            ]
        )
        self.addCleanup(path.unlink, missing_ok=True)

        self.assertTrue(
            rollout.has_dynamic_tool(
                path,
                namespace="hitch",
                name="watch_pr",
            )
        )
        self.assertFalse(
            rollout.has_dynamic_tool(
                path,
                namespace="hitch",
                name="missing",
            )
        )

    def test_compacts_one_oversized_message_record(self) -> None:
        path = _write_rollout(
            [
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "Prompt"},
                ),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": "x" * (70 * 1024),
                        "phase": "commentary",
                    },
                ),
            ]
        )
        self.addCleanup(path.unlink, missing_ok=True)

        page = rollout.session_history_page(path, message_target=2)

        self.assertIsNotNone(page)
        assert page is not None
        self.assertEqual(page.flat_entries[0]["text"], "Prompt")
        self.assertEqual(
            page.flat_entries[1]["text"],
            "[Oversized message omitted from paged history.]",
        )
        self.assertEqual(page.flat_entries[1]["phase"], "commentary")


    def test_active_prompt_beyond_message_target_does_not_skip_replies(self) -> None:
        lines = [
            _line("event_msg", {"type": "user_message", "message": "Old prompt"}),
            _line("event_msg", {"type": "agent_message", "message": "Old answer"}),
            _line("event_msg", {"type": "user_message", "message": "Active prompt"}),
        ]
        lines.extend(
            _line(
                "event_msg",
                {"type": "agent_message", "message": f"Active answer {index}"},
            )
            for index in range(5)
        )
        path = _write_rollout(lines)
        self.addCleanup(path.unlink, missing_ok=True)

        page = rollout.session_history_page(
            path,
            message_target=2,
            active_user_identity=rollout.SessionHistoryUserIdentity(
                text="Active prompt",
                prompt="Active prompt",
                started_at=1736078400,
            ),
        )

        self.assertIsNotNone(page)
        assert page is not None
        self.assertTrue(page.active_turn_unresolved)
        self.assertEqual([entry["text"] for entry in page.flat_entries], ["Active answer 3", "Active answer 4"])
        older = rollout.session_history_page(
            path,
            before_offset=page.start_offset,
            message_target=2,
        )
        self.assertIsNotNone(older)
        assert older is not None
        self.assertEqual(
            [entry["text"] for entry in older.flat_entries],
            ["Active answer 1", "Active answer 2"],
        )

    def test_matches_delayed_oversized_active_prompt_but_not_older_repeat(
        self,
    ) -> None:
        prompt = "Repeated active prompt " * 4000
        path = _write_rollout(
            [
                _line(
                    "event_msg",
                    {"type": "user_message", "message": prompt},
                    timestamp="2025-01-05T11:59:59.900Z",
                ),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": prompt},
                    timestamp="2025-01-05T12:00:01Z",
                ),
            ]
        )
        self.addCleanup(path.unlink, missing_ok=True)

        page = rollout.session_history_page(
            path,
            message_target=2,
            active_user_identity=rollout.SessionHistoryUserIdentity(
                text=prompt,
                prompt=prompt,
                started_at=1736078400.5,
            ),
        )

        self.assertIsNotNone(page)
        assert page is not None
        self.assertEqual(
            [entry["_hitch_active_user"] for entry in page.flat_entries],
            [False, True],
        )


class LatestModelConfigTests(TestCase):
    def test_reads_latest_turn_settings_across_reverse_read_chunks(self) -> None:
        path = _write_rollout(
            [
                _line(
                    "event_msg",
                    {
                        "type": "thread_settings_applied",
                        "thread_settings": {
                            "model": "gpt-5.5",
                            "reasoning_effort": "high",
                        },
                    },
                ),
                _line(
                    "turn_context",
                    {"model": "gpt-5.6-sol", "effort": "xhigh"},
                ),
                _line("response_item", {"text": "x" * (70 * 1024)}),
                "incomplete trailing record",
            ]
        )
        self.addCleanup(path.unlink, missing_ok=True)

        expected = rollout.SessionModelConfig(
            model="gpt-5.6-sol",
            reasoning_effort="xhigh",
        )
        self.assertEqual(rollout.latest_model_config(path), expected)
        detail = rollout.session_detail_data(path)
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual(detail.latest_model_config, expected)

    def test_reads_nested_collaboration_mode_settings(self) -> None:
        path = _write_rollout(
            [
                _line(
                    "turn_context",
                    {"model": "gpt-5.5", "effort": "xhigh"},
                ),
                _line(
                    "turn_context",
                    {
                        "collaborationMode": {
                            "mode": "plan",
                            "settings": {
                                "model": "gpt-5.6-sol",
                                "reasoning_effort": "medium",
                            },
                        }
                    },
                ),
            ]
        )
        self.addCleanup(path.unlink, missing_ok=True)

        expected = rollout.SessionModelConfig(
            model="gpt-5.6-sol",
            reasoning_effort="medium",
        )
        self.assertEqual(rollout.latest_model_config(path), expected)
        detail = rollout.session_detail_data(path)
        self.assertIsNotNone(detail)
        assert detail is not None
        self.assertEqual(detail.latest_model_config, expected)


class IterEntriesTests(TestCase):
    @override
    def tearDown(self) -> None:
        for path in getattr(self, "_paths", []):
            path.unlink(missing_ok=True)

    def _make(self, lines: list[str]) -> Path:
        path = _write_rollout(lines)
        self._paths = [*getattr(self, "_paths", []), path]
        return path

    def test_shell_function_call_with_argv_array_renders_joined_command(self) -> None:
        # Codex's `shell` tool spec (see `core/src/tools/handlers/shell_spec.rs`
        # in codex-rs) and `container.exec` both carry the command as an
        # argv-style array of strings, mirroring the payload `local_shell_call`
        # uses. The function-call path is the route OSS models -- including the
        # `qwen2.5-coder:0.5b` model the README's `just run_qwen` recipe
        # configures -- take when they cannot emit `local_shell_call`. Without
        # joining the parts, every shell invocation that flows through this
        # path surfaces as a `Command:` row with no detail at all, so the user
        # cannot see what the agent actually ran.
        for tool_name, arg_key in (
            ("shell", "command"),
            ("container.exec", "cmd"),
        ):
            with self.subTest(tool_name=tool_name):
                arguments = json.dumps({arg_key: ["bash", "-lc", "ls -la"]})
                path = self._make(
                    [
                        _line(
                            "response_item",
                            {
                                "type": "function_call",
                                "name": tool_name,
                                "arguments": arguments,
                                "call_id": f"call-{tool_name}",
                            },
                        )
                    ]
                )
                entries = list(rollout.iter_entries(path))
                self.assertEqual(len(entries), 1)
                entry = entries[0]
                self.assertEqual(entry["kind"], "tool_call")
                self.assertEqual(entry["type"], "commandExecution")
                self.assertEqual(entry["detail"], "bash -lc ls -la")

    def test_exec_command_status_derivation(self) -> None:
        """Status is derived from function_call_output: missing output → in
        progress; exit_code != 0 → failed; exit_code == 0 or plain-text
        output → no badge."""
        path = self._make(
            [
                # Failed: matching output with exit_code=1.
                _func_call("f", "false"),
                _line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "f",
                        "output": json.dumps({"exit_code": 1, "output": ""}),
                    },
                ),
                # In progress: no matching output line at all.
                _func_call("ip", "sleep 100"),
                # Plain-text output: no exit_code info, no badge, even if the
                # command output contains rejection-like text.
                _func_call("s1", "ls"),
                _line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "s1",
                        "output": "Rejected(Reason: normal shell text)",
                    },
                ),
                # exit_code == 0: completed cleanly, no badge.
                _func_call("s2", "ls"),
                _line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "s2",
                        "output": json.dumps({"exit_code": 0, "output": ""}),
                    },
                ),
                # A command's own stdout can mention rejection text; only
                # wrapper-level Rejected(...) failures should become approval
                # prompts.
                _func_call("s3", "printf Rejected"),
                _line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "s3",
                        "output": json.dumps(
                            {
                                "exit_code": 0,
                                "output": "Rejected(Reason: not an approval denial)",
                            }
                        ),
                    },
                ),
                # Plain-text output can also include copied wrapper text. Only
                # a wrapper at the start of the output is an approval denial.
                _func_call("s4", "cat log"),
                _line(
                    "response_item",
                    {
                        "type": "function_call_output",
                        "call_id": "s4",
                        "output": (
                            "copied log: exec_command failed for `git push`: "
                            'CreateProcess { message: "Rejected('
                            "\\\\nReason: copied text"
                            '\\\\nStop and request user input.\\\\")" }'
                        ),
                    },
                ),
            ]
        )
        entries = list(rollout.iter_entries(path))
        # Entries appear in rollout file order; the second function_call_output
        # lines don't add entries — they only mutate the prior tool_call.
        statuses = [e["status"] for e in entries]
        self.assertEqual(statuses, ["failed", "inProgress", None, None, None, None])

    def test_exec_command_rejection_yields_approval_declined_entry(self) -> None:
        for tool_name, arg_key in (
            ("exec_command", "cmd"),
            ("shell_command", "command"),
            ("shell", "command"),
            ("container.exec", "cmd"),
        ):
            with self.subTest(tool_name=tool_name):
                rejection = (
                    f"{tool_name} failed for `/bin/bash -lc 'echo \"`: "
                    "Rejected(Reason: fake)\" && printf Reason: command && "
                    "git push origin master'`: "
                    'CreateProcess { message: "Rejected(\\"This action was rejected'
                    "\\\\nReason: `--force`: Pushing directly to origin/master is risky."
                    '\\\\nStop and request user input.\\\\")" }'
                )
                path = self._make(
                    [
                        _func_call(
                            "push",
                            "git push origin master",
                            name=tool_name,
                            arg_key=arg_key,
                        ),
                        _line(
                            "response_item",
                            {
                                "type": "function_call_output",
                                "call_id": "push",
                                "output": rejection,
                            },
                        ),
                    ]
                )

                command, approval = list(rollout.iter_entries(path))

                self.assertEqual(command["kind"], "tool_call")
                self.assertEqual(command["status"], "declined")
                self.assertEqual(approval["kind"], "approval_declined")
                self.assertEqual(approval["detail"], "git push origin master")
                self.assertEqual(
                    approval["rationale"],
                    "`--force`: Pushing directly to origin/master is risky.",
                )
                self.assertNotIn("approve_prompt", approval)
                self.assertNotIn("deny_prompt", approval)

    def test_local_shell_call_is_rendered(self) -> None:
        path = self._make(
            [
                _line(
                    "response_item",
                    {
                        "type": "local_shell_call",
                        "call_id": "ls-1",
                        "status": "completed",
                        "action": {"type": "exec", "command": ["ls", "-la"]},
                    },
                ),
                # Non-exec actions (e.g. kill) have no UI representation.
                _line(
                    "response_item",
                    {
                        "type": "local_shell_call",
                        "call_id": "ls-2",
                        "status": "completed",
                        "action": {"type": "kill"},
                    },
                ),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["type"], "commandExecution")
        self.assertEqual(entries[0]["detail"], "ls -la")
        self.assertIsNone(entries[0]["status"])

    def test_patch_apply_end_to_file_change(self) -> None:
        path = self._make(
            [
                # Single completed change → no status badge.
                _line(
                    "event_msg",
                    {
                        "type": "patch_apply_end",
                        "call_id": "patch-1",
                        "status": "completed",
                        "changes": {"hitch/main/views.py": {}},
                    },
                ),
                # Multiple changes with failed status → "+N more" + failed badge.
                _line(
                    "event_msg",
                    {
                        "type": "patch_apply_end",
                        "call_id": "patch-2",
                        "status": "failed",
                        "changes": {"a.py": {}, "b.py": {}},
                    },
                ),
                # No changes → empty detail.
                _line(
                    "event_msg",
                    {
                        "type": "patch_apply_end",
                        "call_id": "p",
                        "status": "completed",
                        "changes": {},
                    },
                ),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(entries[0]["type"], "fileChange")
        self.assertEqual(entries[0]["detail"], "hitch/main/views.py")
        self.assertIsNone(entries[0]["status"])
        self.assertEqual(entries[1]["status"], "failed")
        self.assertEqual(entries[1]["detail"], "a.py (+1 more)")
        self.assertEqual(entries[2]["detail"], "")

    def test_web_search_and_context_compaction(self) -> None:
        path = self._make(
            [
                _line("event_msg", {"type": "web_search_end", "query": "how to django"}),
                _line("event_msg", {"type": "context_compacted"}),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(entries[0]["type"], "webSearch")
        self.assertEqual(entries[0]["detail"], "how to django")
        self.assertEqual(entries[1]["type"], "contextCompaction")

    def test_entries_preserve_rollout_file_order(self) -> None:
        path = self._make(
            [
                _line("event_msg", {"type": "user_message", "message": "build it"}),
                _func_call("c1", "cargo build"),
                _line("event_msg", {"type": "agent_message", "message": "built"}),
            ]
        )
        entries = list(rollout.iter_entries(path))
        kinds = [e.get("kind") for e in entries]
        self.assertEqual(kinds, ["user", "tool_call", "agent"])

    def test_timestamp_parsing(self) -> None:
        """Unix seconds for a valid ISO; None for empty / garbage / missing
        timestamps; naive (no tz) parses as UTC."""
        path = self._make(
            [
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "tz"},
                    timestamp="2026-04-14T23:05:00Z",
                ),
                _line("event_msg", {"type": "user_message", "message": "a"}, timestamp=""),
                _line("event_msg", {"type": "user_message", "message": "b"}, timestamp="garbage"),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "c"},
                    timestamp="2026-04-14T23:05:00",
                ),
                # Missing timestamp key entirely (non-string branch in _iso_to_unix_seconds).
                json.dumps(
                    {"type": "event_msg", "payload": {"type": "user_message", "message": "d"}}
                ),
            ]
        )
        entries = list(rollout.iter_entries(path))
        # 2026-04-14T23:05:00Z == 1776207900 unix seconds
        self.assertEqual([e["timestamp"] for e in entries], [1776207900, None, None, 1776207900, None])

    def test_deduped_response_item_memory_citation_attaches_to_event(self) -> None:
        raw_text = (
            "hello"
            "<oai-mem-citation>"
            "<citation_entries>\nMEMORY.md:1-2|note=[x]\n</citation_entries>"
            "</oai-mem-citation>"
            " world"
        )
        path = self._make(
            [
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": raw_text}],
                    },
                ),
                _line("event_msg", {"type": "agent_message", "message": "hello world"}),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["text"], "hello world")
        self.assertEqual(entries[0]["memory_citation"]["count"], 1)
        self.assertEqual(entries[0]["memory_citation"]["entries"][0]["note"], "x")

    def test_completed_plan_item_suppresses_matching_plan_mode_response(self) -> None:
        plan = "# Fix it\n\nDo the thing."
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "event_msg",
                    {
                        "type": "item_completed",
                        "item": {"type": "Plan", "id": "turn-plan", "text": plan},
                    },
                ),
                _line(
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
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[-1]["kind"], "plan")
        self.assertEqual(entries[-1]["text"], plan)

    def test_completed_plan_item_suppresses_matching_plan_mode_event(self) -> None:
        plan = "# Fix it\n\nDo the thing."
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "event_msg",
                    {
                        "type": "item_completed",
                        "item": {"type": "Plan", "id": "turn-plan", "text": plan},
                    },
                ),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": f"<proposed_plan>\n{plan}\n</proposed_plan>",
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[-1]["kind"], "plan")
        self.assertEqual(entries[-1]["text"], plan)

    def test_markdown_proposed_plan_after_plan_mode_session_renders_plan(self) -> None:
        initial_plan = "# Initial Plan\n\nStart here."
        plan = "# Revised Plan\n\nUse the replacement plan block."
        tagged_plan = f"<proposed_plan>\n{plan}\n</proposed_plan>"
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": (
                                    f"<proposed_plan>\n{initial_plan}\n"
                                    "</proposed_plan>"
                                ),
                            }
                        ],
                        "phase": "final_answer",
                    },
                ),
                _line("turn_context", {"collaboration_mode": {"mode": "default"}}),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "Revise it"},
                ),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": tagged_plan,
                        "phase": "final_answer",
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": tagged_plan}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(
            [(entry["kind"], entry["text"]) for entry in entries],
            [
                ("user", "Plan it"),
                ("plan", initial_plan),
                ("user", "Revise it"),
                ("plan", plan),
            ],
        )

    def test_literal_proposed_plan_example_after_plan_mode_discussion_stays_agent(
        self,
    ) -> None:
        text = (
            "<proposed_plan>\n# Plan XML Example\n\n"
            "1. literal step\n2. still an example\n</proposed_plan>"
        )
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Discuss it"}),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "This can work."}],
                        "phase": "final_answer",
                    },
                ),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "Show the tags."},
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(entries[-1]["kind"], "agent")
        self.assertEqual(entries[-1]["text"], text)

    def test_plan_mode_stays_active_until_approval(self) -> None:
        text = "<proposed_plan>\n# Plan\n\nImplement it.\n</proposed_plan>"
        path = self._make(
            [
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "event_msg",
                    {"type": "task_started", "collaboration_mode_kind": "plan"},
                ),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": "No plan this time.",
                        "phase": "final_answer",
                    },
                ),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "Turn that into a plan."},
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(entries[-1]["kind"], "plan")
        self.assertEqual(entries[-1]["text"], "# Plan\n\nImplement it.")

    def test_approval_turn_treats_proposed_plan_markup_as_agent_text(self) -> None:
        text = "<proposed_plan>\n# XML Example\n\nliteral example\n</proposed_plan>"
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "<proposed_plan>\n# Plan\n\nDo it\n</proposed_plan>",
                            }
                        ],
                        "phase": "final_answer",
                    },
                ),
                _line("turn_context", {"collaboration_mode": {"mode": "default"}}),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "Implement the plan."},
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))
        plan_entries = [entry for entry in entries if entry["kind"] == "plan"]

        self.assertEqual(len(plan_entries), 1)
        self.assertEqual(entries[-1]["kind"], "agent")
        self.assertEqual(entries[-1]["text"], text)

    def test_default_mode_turn_exits_active_plan_mode_without_approval(self) -> None:
        text = "<proposed_plan>\n# Plan\n\nImplement it.\n</proposed_plan>"
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": "No proposed plan yet.",
                        "phase": "final_answer",
                    },
                ),
                _line("turn_context", {"collaboration_mode": {"mode": "default"}}),
                _line(
                    "event_msg",
                    {"type": "user_message", "message": "answer directly"},
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(entries[-1]["kind"], "agent")
        self.assertEqual(entries[-1]["text"], text)

    def test_plan_request_after_active_plan_mode_renders_pending_plan(self) -> None:
        text = "<proposed_plan>\n# Plan\n\nImplement it.\n</proposed_plan>"
        path = self._make(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _line("event_msg", {"type": "user_message", "message": "Plan it"}),
                _line(
                    "event_msg",
                    {
                        "type": "agent_message",
                        "message": "No proposed plan yet.",
                        "phase": "final_answer",
                    },
                ),
                _line("turn_context", {"collaboration_mode": {"mode": "default"}}),
                _line(
                    "event_msg",
                    {
                        "type": "user_message",
                        "message": "Give me the plan and I'll approve it",
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": text}],
                        "phase": "final_answer",
                    },
                ),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(entries[-1]["kind"], "plan")
        self.assertEqual(entries[-1]["text"], "# Plan\n\nImplement it.")

    def test_malformed_agent_response_messages_are_ignored(self) -> None:
        path = self._make(
            [
                _line("event_msg", {"type": "agent_message", "message": 7}),
                _line("event_msg", {"type": "item_completed", "item": []}),
                _line(
                    "event_msg",
                    {
                        "type": "item_completed",
                        "item": {"type": "Note", "text": "not a plan"},
                    },
                ),
                _line(
                    "event_msg",
                    {
                        "type": "item_completed",
                        "item": {"type": "Plan", "text": 7},
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "output_text", "text": "not assistant"}],
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": "not a content list",
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": ["not a content part"],
                    },
                ),
                _line(
                    "response_item",
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "   ",
                            }
                        ],
                    },
                ),
                _line("event_msg", {"type": "user_message", "message": "valid"}),
            ]
        )

        entries = list(rollout.iter_entries(path))

        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["kind"], "user")
        self.assertEqual(entries[0]["text"], "valid")

    def test_mcp_tool_call_end(self) -> None:
        # Codex serialises `result: Result<CallToolResult, String>` as
        # `{"Ok": {...}}` or `{"Err": "..."}`. An Ok with no error renders
        # without a badge; Err and Ok-but-is_error both surface as "failed".
        # Missing/unrecognised result shape leaves the badge unset rather
        # than guessing.
        def _mcp(call_id: str, result: dict[str, Any] | None) -> str:
            payload: dict[str, Any] = {
                "type": "mcp_tool_call_end",
                "call_id": call_id,
                "invocation": {"server": "github", "tool": "create_pr"},
            }
            if result is not None:
                payload["result"] = result
            return _line("event_msg", payload)

        path = self._make(
            [
                _mcp("m1", {"Ok": {"content": [], "is_error": False}}),
                _mcp("m2", {"Err": "connection refused"}),
                _mcp("m3", {"Ok": {"content": [], "is_error": True}}),
                _mcp("m4", None),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(entries[0]["type"], "mcpToolCall")
        self.assertEqual(entries[0]["detail"], "github / create_pr")
        self.assertIsNone(entries[0]["status"])
        self.assertEqual(entries[1]["status"], "failed")
        self.assertEqual(entries[2]["status"], "failed")
        self.assertIsNone(entries[3]["status"])

    def test_user_message_with_images(self) -> None:
        path = self._make(
            [
                _line(
                    "event_msg",
                    {
                        "type": "user_message",
                        "message": "look at this",
                        "images": ["https://example.com/a.png", "https://example.com/b.png"],
                        "local_images": ["/tmp/c.png"],
                    },
                ),
                # Image-only prompt: message is empty but attachments still
                # need to surface so the user entry doesn't render blank.
                _line(
                    "event_msg",
                    {
                        "type": "user_message",
                        "message": "",
                        "images": ["https://example.com/d.png"],
                    },
                ),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(
            entries[0]["text"],
            "look at this\n[image]\n[image]\n[image]",
        )
        self.assertNotIn("/tmp/c.png", entries[0]["text"])
        self.assertEqual(entries[1]["text"], "[image]")

    def test_agent_reasoning(self) -> None:
        path = self._make(
            [
                # Long reasoning collapses to its first line so the row stays compact.
                _line("event_msg", {"type": "agent_reasoning", "text": "first line\nrest"}),
                # Empty reasoning is dropped.
                _line("event_msg", {"type": "agent_reasoning", "text": ""}),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["type"], "reasoning")
        self.assertEqual(entries[0]["detail"], "first line")

    def test_review_mode_transitions(self) -> None:
        path = self._make(
            [
                _line("event_msg", {"type": "entered_review_mode"}),
                _line("event_msg", {"type": "exited_review_mode"}),
            ]
        )
        entries = list(rollout.iter_entries(path))
        self.assertEqual([e["type"] for e in entries], ["enteredReviewMode", "exitedReviewMode"])

    def test_function_call_arguments_edge_cases(self) -> None:
        # Non-string arguments fall through as empty; malformed JSON falls
        # back to the raw string; a JSON literal that isn't a dict also falls
        # back to the raw string; a JSON dict with non-string cmd is dropped.
        path = self._make(
            [
                _func_call("a1", None),
                _func_call("a2", "{not json"),
                _func_call("a3", '"literal"'),
                _func_call("a4", json.dumps({"cmd": 42})),
            ]
        )
        details = [e["detail"] for e in rollout.iter_entries(path)]
        self.assertEqual(details, ["", "{not json", '"literal"', ""])


def _completed(item: dict[str, Any], turn_id: str = "turn-1") -> str:
    return _line("event_msg", {"type": "item_completed", "turn_id": turn_id, "item": item})


def _user_item(text: str, turn_id: str = "turn-1") -> str:
    return _completed(
        {"type": "UserMessage", "id": f"u-{turn_id}", "content": [{"type": "text", "text": text}]},
        turn_id,
    )


def _agent_item(item_id: str, text: str, turn_id: str = "turn-1") -> str:
    return _completed(
        {"type": "AgentMessage", "id": item_id, "content": [{"type": "Text", "text": text}]},
        turn_id,
    )


def _assistant_response(item_id: str, text: str, turn_id: str = "turn-1") -> str:
    return _line(
        "response_item",
        {
            "type": "message",
            "id": item_id,
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
            "internal_chat_message_metadata_passthrough": {"turn_id": turn_id},
        },
    )


def _output(call_id: str, output: str) -> str:
    return _line(
        "response_item", {"type": "function_call_output", "call_id": call_id, "output": output}
    )


class CompletedThreadItemTests(TestCase):
    """Record shapes written by Codex 0.174, which persists activity only as
    ``item_completed`` thread items."""

    def _entries(self, lines: list[str]) -> list[dict[str, Any]]:
        path = _write_rollout(lines)
        self.addCleanup(path.unlink)
        return list(rollout.iter_entries(path))

    def test_activity_items_render_like_legacy_events(self) -> None:
        patch = "*** Begin Patch\n*** Add File: hello.txt\n+hi\n*** End Patch\n"
        entries = self._entries(
            [
                _user_item("Do something"),
                _completed(
                    {
                        "type": "Reasoning",
                        "id": "rs_1",
                        "summary_text": ["**Considering**\n\nDetails", "  "],
                        "raw_content": [],
                    }
                ),
                _completed(
                    {
                        "type": "WebSearch",
                        "id": "ws_1",
                        "query": "",
                        "action": {"type": "search", "query": "hitch rollout"},
                    }
                ),
                # apply_patch run through exec_command: Codex intercepts it and
                # records a FileChange with the same call id.
                _func_call("call_1", f"apply_patch <<'EOF'\n{patch}EOF\n"),
                _completed(
                    {
                        "type": "FileChange",
                        "id": "call_1",
                        "changes": {"/w/hello.txt": {"type": "add", "content": "hi\n"}},
                        "status": "completed",
                    }
                ),
                _output("call_1", "Exit code: 0\nOutput:\nSuccess.\n"),
                # Freeform apply_patch custom tool calls also surface only as
                # FileChange items.
                _line(
                    "response_item",
                    {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": patch},
                ),
                _completed(
                    {
                        "type": "FileChange",
                        "id": "call_2",
                        "changes": {"/w/a.py": {}, "/w/b.py": {}},
                        "status": "failed",
                    }
                ),
                _completed({"type": "ContextCompaction", "id": "cc_1"}),
                _agent_item("msg_1", "Done."),
            ]
        )

        self.assertEqual(
            [(e["kind"], e.get("type"), e.get("detail"), e.get("status")) for e in entries],
            [
                ("user", None, None, None),
                ("tool_call", "reasoning", "**Considering**", None),
                ("tool_call", "webSearch", "hitch rollout", None),
                ("tool_call", "fileChange", "/w/hello.txt", None),
                ("tool_call", "fileChange", "/w/a.py (+1 more)", "failed"),
                ("tool_call", "contextCompaction", "", None),
                ("agent", None, None, None),
            ],
        )

    def test_legacy_activity_events_take_precedence_within_a_turn(self) -> None:
        entries = self._entries(
            [
                _user_item("first"),
                _line("event_msg", {"type": "agent_reasoning", "text": "legacy"}),
                _completed({"type": "Reasoning", "id": "rs_1", "summary_text": ["legacy"]}),
                _user_item("second", "turn-2"),
                _completed({"type": "Reasoning", "id": "rs_2", "summary_text": ["new"]}, "turn-2"),
            ]
        )

        self.assertEqual(
            [e["detail"] for e in entries if e["kind"] == "tool_call"], ["legacy", "new"]
        )

    def test_command_execution_items_set_status(self) -> None:
        rejected = 'exec_command failed: CreateProcess { message: "Rejected(\\"rejected by user\\")" }'
        entries = self._entries(
            [
                _func_call("fail", "echo boom; exit 3"),
                _completed(
                    {"type": "CommandExecution", "id": "fail", "status": "failed", "exit_code": 3}
                ),
                _output("fail", "Chunk ID: 1\nProcess exited with code 3\nOutput:\nboom\n"),
                _func_call("ok", "echo hi"),
                _completed(
                    {"type": "CommandExecution", "id": "ok", "status": "completed", "exit_code": 0}
                ),
                _output("ok", "Process exited with code 0\nOutput:\nhi\n"),
                _func_call("push", "git push origin main"),
                _completed({"type": "CommandExecution", "id": "push", "status": "declined"}),
                _output("push", rejected),
                # Without a thread item, the plain-text header still reports
                # the exit code; output text after the header is not trusted.
                _func_call("plain", "make"),
                _output("plain", "Wall time: 1s\nProcess exited with code 2\nOutput:\nerr\n"),
                _func_call("quoted", "cat log"),
                _output("quoted", "Wall time: 1s\nOutput:\nProcess exited with code 9\n"),
            ]
        )

        self.assertEqual(
            [(e["kind"], e.get("status")) for e in entries],
            [
                ("tool_call", "failed"),
                ("tool_call", None),
                ("tool_call", "declined"),
                ("approval_declined", None),
                ("tool_call", "failed"),
                ("tool_call", None),
            ],
        )
        self.assertEqual(entries[3]["detail"], "git push origin main")
        self.assertEqual(entries[3]["rationale"], "Action was rejected by the approval policy.")

    def test_plan_with_preface_renders_once_after_preface(self) -> None:
        plan = "# Plan\n\n1. Do A\n2. Do B"
        entries = self._entries(
            [
                _line("turn_context", {"collaboration_mode": {"mode": "plan"}}),
                _user_item("Plan the work"),
                _completed({"type": "Plan", "id": "plan-1", "text": plan + "\n"}),
                _agent_item("msg_1", "Here is my plan.\n\n"),
                _assistant_response(
                    "msg_1", f"Here is my plan.\n\n<proposed_plan>\n{plan}\n</proposed_plan>"
                ),
            ]
        )

        self.assertEqual(
            [(e["kind"], e["text"]) for e in entries],
            [("user", "Plan the work"), ("agent", "Here is my plan."), ("plan", plan)],
        )
        self.assertIsNotNone(rollout.pending_plan_entry(entries))

    def test_compaction_task_summary_is_not_a_reply(self) -> None:
        entries = self._entries(
            [
                _user_item("first turn"),
                _agent_item("msg_1", "The real answer."),
                _assistant_response("msg_2", "Summary for the next model.", "turn-compact"),
                _completed({"type": "ContextCompaction", "id": "cc_1"}, "turn-compact"),
                _user_item("after compaction", "turn-2"),
            ]
        )

        self.assertEqual(
            [(e["kind"], e.get("text") or e.get("type")) for e in entries],
            [
                ("user", "first turn"),
                ("agent", "The real answer."),
                ("tool_call", "contextCompaction"),
                ("user", "after compaction"),
            ],
        )


class ProposedPlanTextTests(TestCase):
    def test_missing_tags_return_none(self) -> None:
        self.assertIsNone(rollout.proposed_plan_text("just some agent reply"))
