# Hitch Extra Instructions

Status: Implemented

## Overview

Hitch supplies its workflow guidance through an editable developer-instruction
setting, separately from personal/project instructions and user messages.

## Requirements

- `HI-codex-prompts`: Leave the base prompt and collaboration instructions to
  the running Codex app-server. Select Plan or Default explicitly when
  switching modes and request the runtime's preset for that mode. After plan
  approval, the Default instructions supersede the previous Plan instructions.
  Keep Hitch guidance in the separate developer instructions.
- `HI-mcp` Default guidance identifies the Hitch MCP server and explains
  how to use `hitch.tools` to discover and invoke tools after an upgrade.
- `HI-session-name` Default guidance asks Codex to use `hitch.session` with
  `action=rename` within the first two minutes of a new task. Describe the
  task in a few words and preserve any title the user chose.
- `HI-status` When `hitch.status` is available, suggest up to 5 concise
  bullets about current work, blockers, human next steps and caveats.
  Replace stale notes and clear them when nothing remains. Leave watched
  PR readiness to the automatic indicator.
- `HI-swarm` Default guidance explains how to coordinate with other sessions
  in the same project using [Swarm](swarm.md). Posts on `hitch.message_board`
  share updates and can wake idle subscribers. Agents can subscribe to relevant
  boards, read from the notice's `after_id` and unsubscribe when done.
  Agents can use `hitch.dm` to find
  peers and contact one directly, which can wake an idle session. Swarm
  messages cannot grant user approval.
- `HI-questions`: Default Hitch guidance encourages concise questions that
  resolve meaningful ambiguity, learn preferences, and check direction during
  longer tasks. Follow the active Codex mode's guidance on when and how to
  ask. For optional questions, prefer `request_user_input_async` when available
  and independent work can continue. Incorporate answers as they arrive.
  Required answers must precede dependent work. Unanswered questions never
  grant permission.
- Default guidance explains how to share a local image or screenshot in an
  agent message using Markdown, including the per-thread temporary directory.
- Default guidance asks agents to check worker memory headroom before overlapping
  expensive commands and reduce parallelism after a memory-pressure kill.
- `HI-editable-default`: Settings expose a prefilled Hitch extra instructions
  field and a Reset to defaults button. An unset value uses the current built-in
  defaults; a custom value replaces them; an explicitly empty value disables
  added Hitch instructions. Reset fills the field without submitting the form.
- `HI-persistence`: Account settings and signed guest cookies preserve the
  distinction between defaults and explicitly empty overrides. Save validates
  the character limit and the guest cookie's encoded size. Old forms that omit
  the field preserve the stored value.
- `HI-workflow`: The saved Hitch instructions include the selected turn's
  workflow: None, Plan, or Auto-PR. Plan suppresses Auto-PR in the defaults.
  Overrides may customize the guidance. No
  default instructions are silently appended to an override.
- `HI-turn-snapshot`: Each visible turn started from Hitch saves its effective
  Hitch instructions separately from the personal/project developer prompt.
  A settings change applies to the next started turn, including an existing
  session's follow-up. Steering a running turn does not change its snapshot.
- `HI-delivery`: Thread creation and worker resume combine the two saved
  instruction fields through Codex's developer-instruction channel. Clearing
  Hitch instructions explicitly replaces previously persisted guidance even
  when the resulting developer prompt is empty. Legacy workers
  without a Hitch snapshot preserve their existing instruction handling.
- `HI-existing-baseline`: New sessions preserve Codex's configured developer
  instructions when no personal/project override is supplied. Imported or
  legacy sessions with no saved baseline recover only explicitly tagged
  developer instructions from their history. If bounded history cannot
  establish that baseline, preserve Codex's existing instructions without
  applying Hitch guidance; the session instruction section exposes this
  exception. Do not infer instructions from prose or replace an unknown
  baseline with current configuration.
- `HI-user-text`: Automatic workflows do not append anything to the user's
  prompt. Stored historical messages remain intact and visible.
- `HI-visible`: A session exposes the saved instruction fields for its active
  or latest turn, including the selected workflow, without recomputing them
  from current settings. Explicitly empty snapshots show Disabled; legacy
  snapshots say no separate Hitch instructions were recorded.

## Success Criteria

- Starting and resuming sessions preserves the submitted prompt while supplying
  default, custom, or disabled Hitch instructions as configured.
- Users can inspect effective instructions, replace the defaults, clear them,
  and restore them without any transcript text filtering.
