# Session Tools Spec

Status: Implemented

## 1. Overview

Hitch provides session-scoped tools through the `hitch` MCP server. Each
detached worker configures it before resuming Codex, including when a
thread predates the tool. Hitch does not edit persisted Codex registrations.

## 2. Requirements

- `SESSIONTOOLS-mcp` Serve the current tool catalog and calls on the
  execution host. Bind each call to the active worker and its thread.
  Resolve the role, checkout and project from trusted state. Reject calls
  from a different thread, interrupted worker or finished turn. Keep
  deployment credentials out of MCP configuration. A failed connection
  must never replay a tool call.
- `SESSIONTOOLS-refresh` After the local service restarts, an existing MCP
  connection reaches the upgraded handlers and receives a tool list change
  notification. `hitch.tools` with no arguments returns the current catalog.
  To use a changed tool during a turn with a cached catalog, pass its
  `name` and `arguments` to `hitch.tools`. Enforce the same permissions,
  argument checks and delivery semantics as a direct invocation. Each new
  turn discovers the current named tools. Keep old dynamic tools working
  for threads that have them. Do not register new dynamic tools.
- `SESSIONTOOLS-status` Sessions expose `hitch.status` with a required
  `bullets` list of plain-text strings. Trim outer whitespace and reject blank
  entries, nonstrings and extra arguments. Accept any number of bullets.
  Each call replaces the entire list for the calling session on its host.
  An empty list clears it. Persist the list across turns and restarts.

- `SESSIONTOOLS-swarm` Sessions expose `hitch.message_board` and
  `hitch.dm` as described in the [Swarm spec](swarm.md).

- `SESSIONTOOLS-quota-registration`: Coding sessions expose `hitch.quota`
  with a single required `action` of `get`, `watch` or `unwatch`. Existing
  threads retain their no-argument `hitch.get_codex_quota` as a fresh `get`.
- `SESSIONTOOLS-quota-fresh`: Each `get` and initial or repeated `watch` synchronously requests
  `account/rateLimits/read` through a separate app-server transport. It must
  bypass Hitch's quota caches, background refresh, and refresh throttles, and
  must never fall back to cached data after an error.
- `SESSIONTOOLS-quota-result`: The tool returns JSON containing `fetched_at`
  (UTC response receipt time) and `rate_limits` with the account's primary and
  secondary windows. Each available window includes `used_percent`,
  `remaining_percent` (clamped to 0–100), `window_duration_mins`, and `resets_at`
  (Unix seconds). Missing windows and reset times remain null, never inferred
  as unlimited quota. Missing both windows or a failed request returns an error.
- `SESSIONTOOLS-quota-watch`: A successful `watch` returns the fresh result
  with `watching: true` and sets the current session's baseline. Repeating it
  replaces the baseline. The subscription persists across turns and restarts.
  `unwatch` is idempotent, cancels queued notices, and returns `watching: false`
  without a quota read. `get` leaves subscriptions unchanged.
- `SESSIONTOOLS-quota-poll`: Each host samples its own account once every
  60 seconds while any subscribed sessions are running. Share that read
  across projects and workers. Skip idle, stopping and archived sessions.
  Only steer running turns. Never start a turn to deliver a quota notice.
- `SESSIONTOOLS-quota-recovery`: A failed poll or database connection cleanup
  must leave later checks scheduled. Each host's maintenance loop checks the
  quota thread on every tick and replaces it if it exited. Recovery uses the
  saved subscriptions and the existing per-host polling budget.
- `SESSIONTOOLS-quota-notice`: Send one notice when either remaining percentage
  falls by at least one point, combining changes to both windows and any
  multi-point drop since the previous observation. On resume compare with
  the last baseline, without replaying intermediate changes. Increases
  silently reset the baseline. Report missing or restored windows and warn
  once per outage when a read fails. Retry rejected notices against the latest
  observation without duplicating outstanding steering requests.
- `SESSIONTOOLS-quota-stopping`: The tool description guides agents to watch
  quota during quota-bounded work, stop at the user's threshold and unwatch
  when done. Missing data leaves quota unknown. An agent can cross a threshold
  between checks. Hitch does not automatically interrupt the turn.
- `SESSIONTOOLS-session` Coding sessions expose `hitch.session` with
  `list`, `read`, `get_worktree`, and `rename` actions. Older threads retain
  their standalone `hitch.rename_session` registration and can still rename.
- `SESSIONTOOLS-scope` Inspection requires an unarchived caller assigned to a
  project on the calling host. Only visible sessions in that project across
  all hosts are eligible. Exclude archived sessions and hidden subagents.
  Resolve the project and host from Hitch metadata. Never accept a host, path,
  project or caller override from an agent.
- `SESSIONTOOLS-list` List session IDs, names and hosts in most recently
  updated order. Include the caller and identify it by `current_session_id`.
  Discovery uses the shared index even when a host is offline.
- `SESSIONTOOLS-read` Read the persisted conversation for `session_id`
  (defaulting to the caller) in chronological order. Include user messages,
  agent replies and plans. Omit raw tool output, reasoning and instructions.
  Use image placeholders.
- `SESSIONTOOLS-pages` For list and read, `offset` counts from zero or from
  the end if negative. `limit` selects up to 100 results. Pass the fields of
  `next` with the same action and target to continue until it is null.
  Long messages and patches can span pages using `char_offset`.
- `SESSIONTOOLS-worktree` Inspect the selected session's checkout on its owner.
  Return branch, HEAD, base, commit history with patches, and separate staged,
  unstaged and nonignored untracked changes. Show commits since the default
  branch merge base or all local history if there is no base or `all_commits`
  is true. Limit untracked previews to 200,000 bytes per file. Include notices for
  large, binary or symlinked untracked files. Never change either checkout.
- `SESSIONTOOLS-rename-current` Rename only the invoking session, even when
  unassigned. Reject target IDs.
- `SESSIONTOOLS-rename-input` Require a `name` string, trim outer whitespace,
  reject an empty result and limit names to 200 characters.
- `SESSIONTOOLS-rename-persistence`: A successful call persists the name through
  Codex and then updates Hitch's cached session-list title.
- `SESSIONTOOLS-rename-failure`: If Codex rejects the rename because the thread
  is archived or unknown, the tool returns an error and does not update Hitch's
  cached title.

## 3. Success Criteria

- `SESSIONTOOLS-quota-success`: Consecutive `get` calls issue separate backend
  requests and reflect changed quota even when Hitch has cached a different
  value. A subsequent failed fetch returns an error without the earlier quota.
- `SESSIONTOOLS-quota-sharing`: Two running subscribers on a host share one
  background read per minute. A decline reaches both, unchanged values are
  silent, and unsubscribing one leaves the other active.
- `SESSIONTOOLS-rename-success`: Calling `hitch.session` with `action=rename`
  and a valid name changes the invoking session's persisted and cached names.
- `SESSIONTOOLS-rename-validation`: Invalid names fail without attempting a
  rename.
