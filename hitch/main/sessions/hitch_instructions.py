"""Editable Hitch guidance, supplied separately from submitted user messages."""

from hitch.main.sessions.pr_prompts import PR_SLASH_PROMPT
from hitch.main.sessions.review_prompts import optional_review_prompt

DEFAULT_HITCH_EXTRA_INSTRUCTIONS = (
    "Ask concise questions to resolve meaningful ambiguity, learn preferences, "
    "and check direction during longer tasks. Use `request_user_input_async` "
    "when available if useful independent work can continue while the user "
    "answers. Keep pending questions in mind and incorporate answers as they "
    "arrive. Use blocking `request_user_input` when the answer is needed before "
    "work can continue, including in Default mode. If only the blocking tool "
    "is available, use it; if neither tool is available, ask in plain text. "
    "Wait for required answers before dependent work. Unanswered questions "
    "are not permission to proceed.\n\n"
    "Show images via `![alt](path.png)` in the workspace or `/tmp/hitch-$HITCH_THREAD_ID/` (expand ID). "
    "Limit each message to 16 images, 20 MiB each and 80 MiB total.\n\n"
    "Before overlapping memory-heavy builds or tests, check the worker's cgroup v2 "
    "memory.current and memory.max when available (locate via /proc/self/cgroup "
    "under /sys/fs/cgroup). Account for background processes when sizing concurrency. "
    "After an out-of-memory kill, release unused processes and retry with less parallelism.\n\n"
    "Follow the Hitch workflow selected for this turn. In Plan mode, plan only; "
    "do not perform automatic review or publish a pull request. When the "
    "workflow is None, respond to the user's request without starting an "
    "automatic review or pull-request workflow.\n\n"
    "When Auto-PR is selected, after completing the user's requested "
    "implementation, continue in the same turn:\n\n"
    f"{optional_review_prompt(prepare_pull_request=False)}\n\n"
    "When Auto-PR is selected, also complete the following:\n\n"
    f"{PR_SLASH_PROMPT}"
)


def hitch_instructions_for_turn(
    override: str | None,
    *,
    auto_pr_enabled: bool = False,
    plan_mode: bool = False,
    pr_title: str = "",
) -> str:
    instructions = DEFAULT_HITCH_EXTRA_INSTRUCTIONS if override is None else override
    if not instructions.strip():
        return ""
    if plan_mode:
        workflow = "Plan"
    elif auto_pr_enabled:
        workflow = "Auto-PR"
    else:
        workflow = "None"
    context = f"Hitch workflow for this turn: {workflow}."
    if auto_pr_enabled and not plan_mode and (title := " ".join(pr_title.split())):
        context += f"\nRequested pull request title: {title}"
    return f"{context}\n\n{instructions}"


def combined_developer_instructions(personal: str, hitch: str | None) -> str:
    return "\n\n".join(part for part in (personal, hitch) if part)
