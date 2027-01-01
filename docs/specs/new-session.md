# New Session

Status: Implemented

## Requirements

- `NS-btw`: The only slash command in an existing chat is `/btw`. Selecting
  it from the slash menu or submitting it with an optional question opens the
  new-session form without sending a message or steering the main chat. Keep
  the main chat's project or bare repository selected when available. Prefill
  the editable prompt with a link to the main chat, instructions for reading
  its transcript as context, and space for the question. Focus the end of
  the prompt. Default Auto-PR off. Cancel returns to the main chat.
- `NS-commands`: The new-session form has no slash commands. Former slash commands
  are ordinary text.
- `NS-plan-retired`: Hitch no longer starts Plan mode turns. Reject stale Plan
  submissions before steering or starting work. Historical plan items remain
  readable without approval or revision controls. Follow-ups use ordinary
  turn settings regardless of the previous mode.
- `NS-prompt-history`: A small history icon beside the prompt field opens a
  scrollable list of the 20 most recent nonblank initial session prompts saved by Hitch,
  newest first, from the project currently selected in the new-session form.
  Changing the project immediately updates the list. Include archived sessions;
  exclude follow-up prompts, steering messages, automated turns, and native subagents.
- `NS-history-storage`: Save accepted browser submissions that start new sessions,
  before adding worker instructions. Keep only the last
  20 nonblank initial prompts per project. Bare-repo sessions and legacy history
  without a recorded project share the bare-repo history; deleting a project
  deletes its history. Reset legacy history when upgrading to initial-prompt-only
  history because existing entries do not identify their session or turn. Collect new
  initial prompts going forward, without importing old worker prompts. History bookkeeping
  failures must not reject input already accepted by a worker.
- `NS-prompt-reuse`: Selecting a history entry replaces the prompt box with its
  complete saved text, closes the list, and focuses the box for editing without
  submitting the form or changing session options. Long entries have compact
  previews. An empty history displays an explanatory message.
- `NS-history-keyboard`: The history icon and entries support keyboard use.
  Escape closes the list and returns focus to the icon; clicking outside closes
  it without changing the prompt.
- `NS-host` In [multi-host deployments](multiple-hosts.md), preselect the least
  loaded eligible host and let the user override it in an Execution host
  dropdown directly below Project, with matching styling. Discover bare
  repositories, models and worktrees on that host. Side questions stay on
  the main chat's host.
- `NS-version` The central server renders the form for every host. Show a
  warning beside Execution host when the selected daemon runs a different
  Git revision. Identify the host and both revisions. Warn if the version
  cannot be verified. A revision difference alone does not block Start.
  If the daemon lacks the required operations, keep the host picker
  available, disable Start and explain how to upgrade.
- `NS-sync` List all projects across execution hosts. For a project without a
  checkout on the selected host, show a red **Sync** button to the right of
  Project and disable Start session. Sync clones and links the checkout without
  submitting or resetting the form. On success hide Sync and enable Start.
  On failure show the error and keep Start disabled for that project.
