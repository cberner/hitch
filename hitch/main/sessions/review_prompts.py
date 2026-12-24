"""Review guidance that leaves delegation to the coding agent."""

REVIEW_PROMPT = (
    "Inspect the complete current change set relative to an appropriate "
    "merge base, including committed, staged, unstaged, and untracked "
    "changes plus relevant surrounding code and tests. Improve the changes "
    "as needed. "
    "Delegate review to Codex subagents as you see fit, and assess their "
    "findings yourself. Fix valid issues and run the relevant tests before "
    "finishing."
)
