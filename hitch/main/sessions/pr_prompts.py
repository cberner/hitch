"""Instructions for agent-owned PR turns."""

_PR_PUBLISH_INSTRUCTIONS = (
    "Rebase on the default branch, polish it, get it ready, "
    "run the relevant tests, and commit the final changes. Use Codex's built-in "
    "PR publishing tool to push the branch and open or update the pull request "
    "with a clear title and description. Then call `hitch.watch_pr` with the "
    "full PR URL; that registers the PR with Hitch and polls its checks and "
    "reviews. Assess any feedback, fix valid issues, test, commit, and publish "
    "follow-up changes, then call `hitch.watch_pr` again. If there are changes "
    "to publish, do not finish without calling `hitch.watch_pr`."
)
PR_WATCH_FOLLOW_UP_INSTRUCTIONS = (
    "Registration keeps watching after an invocation returns, including after "
    "`ready` or `timed_out`. Assess `attention` or `action_required` feedback, "
    "address valid issues, and call `hitch.watch_pr` again even when no code "
    "changes are needed. Hitch resumes the visible session for new feedback "
    "while it is idle. Watching stops only when the PR is merged or closed, "
    "or you explicitly call `hitch.unwatch_pr` with its URL. Report unresolved "
    "blockers or tool failures clearly; use `unwatch_pr` if you decide to stop."
)
PR_PUBLISH_PROMPT = (
    f"{_PR_PUBLISH_INSTRUCTIONS} {PR_WATCH_FOLLOW_UP_INSTRUCTIONS}"
)
