# Pull Request Watch Spec

Status: Implemented

## 1. Overview

### 1.1 Purpose

Define the agent-invoked pull-request watch tool and the minimal durable state
that keeps following a session's registered PR until merged, closed, or
explicitly unwatched.

### 1.2 Definitions

- PR watch tool: The visible coding-agent tool named `hitch.pr`.
- Observation: One bounded read of GitHub metadata, reviews and checks.
- Persistent watch: A durable subscription registered by `action=watch` and
  stopped by a terminal PR observation or `action=unwatch`.
- Registered PR: The PR identity and latest observation stored for a session by
  an eligible watch invocation.
- Actionable result: A watch result that reports a merge conflict, requested
  review change, failed CI check, or newly observed review/PR feedback.
- Ready result: A watch result whose mergeability, review, and CI gates pass.

## 2. Goals and Non-Goals

### 2.1 Goals

- Let the coding agent publish with Codex's built-in capability and decide how
  to respond to watch results.
- Return structured evidence inside a bounded tool call, then continue polling
  during and between visible turns using the durable registration.
- Retain only the durable PR identity, gate/result snapshot, ownership, and
  post-merge Auto-pull state, plus subscription and delivered-evidence state.
- Preserve ordinary steering, stopping, and session settings without a PR/QA
  state machine.

### 2.2 Non-Goals

- Hitch does not push branches, create or update PRs, decide whether feedback is
  valid, or perform repairs itself. New evidence may resume the visible session.
- The watch tool does not edit files, commit, push, comment, resolve threads,
  merge, or otherwise mutate local or GitHub state.
- Hitch does not keep a hidden monitor or feedback agent. A lightweight poller
  retries reads and resumes ordinary visible watch turns for fresh evidence.

## 3. Requirements

### 3.1 Tool Availability and Contract

- `PRWATCH-tool-registration`: Visible coding sessions register `hitch.pr` with
  required `action` and `url` arguments.
  - `get` returns a fresh observation without registering, changing delivery
    cursors, updating the display or triggering Auto-pull.
  - `cached` returns the latest stored snapshot and current subscription flag
    for this session's current PR, matching by case-insensitive repository
    name and PR number as in `watch`. It makes no GitHub request, changes
    no state and fails if no matching snapshot exists. The snapshot may have
    advanced since the notification. Earlier tool schemas can still use `get`.
  - `watch` registers the session and returns one fresh observation with
    `watching` indicating whether the subscription remains active.
  - `unwatch` cancels the subscription without reading GitHub and returns
    `watching: false`.
- `PRWATCH-upgrade-capability` Every Hitch worker provides `hitch.pr` through
  MCP, including Auto-PR follow-ups on threads without persisted PR tools.
  Older threads keep their bounded blocking `hitch.watch_pr` and separate
  `hitch.unwatch_pr` contract, including idle follow-up. Historical
  registrations stay inactive.
- `PRWATCH-url-input`: Require a full GitHub pull-request URL and an existing
  working directory for GitHub reads. Cached reads and cancellation work even
  after checkout removal.
- `PRWATCH-read-only`: Use non-interactive GitHub reads for PR metadata,
  review threads and status checks.
- `PRWATCH-bounded`: Both GitHub reads return after one observation even when
  gates are pending. Each GitHub command and the entire observation are bounded.
  Watch calls leave the transport reader free to receive request
  cancellation and turn completion. Cancelled calls do not acknowledge feedback
  that was never returned to the agent.
  Feedback acknowledgement runs after the transport writes the response, so
  cancellation while preparing the response or a failed write leaves evidence
  available for background delivery.
  Acknowledgement failures do not disable the transport or later tool calls.
  The MCP deadline covers observation, local Git checks and post-merge
  Auto-pull. These finish before the response is sent. The post-send callback
  only advances delivery cursors.
  Normal worker shutdown cancels reads and waits for already-started tool
  operations, including Auto-pull, to finish cleanup before exiting. This
  applies even if a different service process now accepts new calls.
- `PRWATCH-results`: JSON snapshots contain `status`, `summary`, `feedback`,
  `feedback_fingerprint`, `pr`, `gates` and `blockers`. The model chooses
  what to do with the evidence.
- `PRWATCH-return-conditions`: Report `ready`, `terminal`, `action_required`,
  `attention` or `pending`. A failed read returns a tool error.
- `PRWATCH-timeout-diagnostics`: Only the legacy blocking tool can return
  `timed_out` with the time limit and any last observed pending gates.
- `PRWATCH-untrusted-input`: PR comments, review bodies, thread text, and CI
  details are identified as untrusted data. The coding agent assesses them
  before acting.
- `PRWATCH-repeat-suppression`: Background notifications compare review feedback,
  head commit, gates and terminal outcome with the last delivered evidence.
  Compare all fetched unresolved threads and failed checks, including those
  beyond the compact PR display's five-item limit. Pending job progress and
  check ordering alone do not generate notices. The full snapshot retains
  pending jobs in `pr` and details of every fetched failure in the CI gate.

### 3.2 Registration and Ownership

- `PRWATCH-task-registration`: PR publication and PR watch tasks register
  durable UI state. An ordinary visible coding turn may also register when the
  requested PR is already the session's current registration or passes
  publication validation. Calls from review-guidance turns still return
  observations without claiming or altering the session's registered PR.
- `PRWATCH-publication-validation`: A publication task, or an ordinary coding
  turn establishing, replacing, or reviving a historical registered PR,
  verifies that the PR is open and that its head repository, branch, and commit
  match the publishing checkout, including configured SSH host aliases, before
  registration.
- `PRWATCH-validation-snapshot`: An ordinary coding turn binds publication
  validation to the exact registration snapshot observed before validation. If
  another invocation changes that record, or a newer visible turn is recorded
  after an absent-record snapshot, the older call fails safely and asks the
  agent to retry instead of replacing newer state.
- `PRWATCH-follow-up-identity`: A PR watch/fix turn may update only the PR
  already registered to its session while it is open. After a terminal observation,
  it may register the next PR through the same checkout validation and exact
  registration snapshot checks as an ordinary coding turn.
  A publication turn or validated ordinary
  coding turn may replace an older identity after passing checkout validation.
- `PRWATCH-register-before-poll`: The eligible invocation atomically records
  the PR URL and number for the Hitch UI before reading the first snapshot.
- `PRWATCH-exact-owner`: Each registration records the invoking instance and
  message index. An older instance cannot displace a newer owner or superseding
  turn, and a late result is discarded if a newer invocation has taken
  ownership, so stale polling cannot overwrite a newer PR or result.
- `PRWATCH-publishing-display`: While a new publication turn is active, Hitch
  hides an older registered PR from that session's current UI until that exact
  turn calls `hitch.pr` with `action=watch`. Registration then reveals the new or validated
  identity.

### 3.3 Agent-Driven Follow-Up

- `PRWATCH-agent-owner`: One ordinary visible coding turn publishes through
  Codex's built-in PR capability, invokes `hitch.pr` with `action=watch`, and owns the
  resulting watch/fix cycle.
- `PRWATCH-agent-decisions`: The coding agent decides whether feedback is
  valid, makes warranted changes, runs tests, commits and publishes follow-up
  changes, and chooses when to invoke the tool again.
- `PRWATCH-continue-after-feedback`: The agent can finish the turn or continue
  working without polling or re-registering after feedback or a push. Ready,
  pending, feedback, read failures and turn completion leave the watch active.
- `PRWATCH-persistent-poll`: A dedicated scheduler polls active registrations
  at most once every two minutes per PR. Failed reads are retried. GitHub reads
  do not block worker reconciliation, disk cleanup or throttle retention.
  Changed evidence, including readiness, sends a compact notice to the running
  turn or starts an ordinary visible follow-up if idle. Notices carry the PR URL,
  status and brief Hitch-generated changes. Omit raw feedback and job metadata.
  Distinguish merge from closure without merging. The agent decides whether
  to retrieve details with `cached` or `get`. A queued notice is acknowledged
  only after worker delivery. A rejected notice can be retried.
- `PRWATCH-recovery`: On startup and every maintenance tick, start the PR
  scheduler if its thread is absent or has exited. Keep a single live poller
  per serving process. Recovery reuses stored subscriptions, delivery cursors
  and the shared polling budget without requiring browser traffic.
- `PRWATCH-explicit-unwatch`: `action=unwatch` takes the registered full PR URL,
  disables watching, and invalidates in-flight observations and queued notices. It retains the PR
  display. Review-guidance turns and stale owners cannot unwatch another turn's
  registration. `action=watch` can reactivate a stopped registration. Replacing an
  active PR with a different identity requires explicit unwatch first.
- `PRWATCH-terminal-stop`: Only merged/closed observations or explicit unwatch
  disable an active subscription. Archived sessions continue observation but
  do not launch visible turns until unarchived. Active watches protect their
  managed worktrees from disk cleanup until terminal or explicitly unwatched. User Stop interrupts the active
  turn; the subscription remains active.
- `PRWATCH-terminal-delivery`: A merged/closed observation stops GitHub polling
  but durably retains an undelivered terminal notification. The scheduler sends
  the outcome to the running turn or resumes an idle session. The agent may
  continue any work already requested by the user, including the next PR in a
  requested sequence after merge. Closure without merge does not satisfy a
  merge-dependent step. The agent decides what work remains from the conversation.
  Tool delivery, worker acknowledgement or notification startup confirms delivery.
  Subsequent ticks do not repeat it. Archived sessions, unavailable checkouts,
  and startup failures defer notification without another GitHub read. Pending
  notifications protect managed worktrees. Explicit unwatch, a replacement
  registration, or superseding user activity cancels stale notifications.
  Notification startup and completion supersession share the session lifecycle
  lock. A notification turn retains the terminal PR display when it finishes
  without registering another PR.
  Terminal observations retain the latest user-turn identity. Delivery checks
  for newer superseding turns even if their completion hook has not run yet;
  delayed hooks from turns preceding the observation do not retire its result.
  Historical stopped watches are not reactivated on upgrade.
- `PRWATCH-no-framework-loop`: Follow-ups use ordinary visible coding turns;
  no hidden monitor, verdict parser, or PR/QA wrapper is created.
- `PRWATCH-setting-inheritance`: Publication/watch turns retain the coding
  session's model, reasoning effort, developer instructions, sandbox, approval,
  memory, and web-search settings.
  Background follow-ups resolve the current session approval override at startup;
  an override changed while idle takes precedence over the previous worker's mode.
  Clearing an override records the requesting user's effective global mode for
  the next background turn, including when the watch is registered afterward.
  This snapshot is session-local; unrelated account/browser settings changes do
  not rewrite idle watches. A newer user turn supplies fresh inherited settings.
  Historical worker modes remain unchanged. Approval snapshots belong to session
  metadata and use the shared `PERM-approval-resolution` policy; PR records contain
  no execution-setting snapshots.
- `PRWATCH-user-control`: Steering and Stop use normal visible-turn behavior;
  no durable framework steering queue is created.

### 3.4 Durable Display

- `PRWATCH-session-record`: Hitch stores at most one `SessionPullRequest` row
  per thread. It contains the registered handoff, latest gates/result,
  ownership, optional Auto-pull result, persistent watch flag, invocation token,
  and last delivered evidence fingerprint. Background reads share a durable
  throttle keyed by PR URL and one observation across duplicate registrations.
- `PRWATCH-display-source`: The current URL and PR stage come only from the
  current `SessionPullRequest`; Hitch does not infer them from rollout text or
  historical MCP calls.
- `PRWATCH-lifecycle`: Unrelated visible turns preserve an active subscription.
  Once unwatched, unrelated activity may mark the PR historical. A later
  successful registration makes its validated identity current again.
- `PRWATCH-stage`: A registered open PR displays the PR stage. A watch-observed
  merged/closed PR displays Done: Merged or Done: Closed. An active tagged turn
  takes precedence as the QA or PR stage.
- `PRWATCH-stage-authority`: Eligible watch invocations and the persistent
  poller update the displayed PR state. Every write is bound to the registration's
  unique invocation token, so replaced watches and unwatch invalidate stale
  observations. Rendering never polls GitHub.
- `PRWATCH-neutral-turn-end`: Finishing a visible task without a ready or
  terminal result does not claim that deterministic gates passed; the durable
  snapshot and later watch observations remain authoritative.
- `PRWATCH-auto-pull`: If the tool observes a merged PR, an enabled project may
  run post-merge Auto-pull against its separately verified default repository
  checkout. Failure or skip is recorded without altering the PR result.

### 3.5 Upgrade

- `PRWATCH-wrapper-retirement`: Upgrade copies the latest valid PR handoff for
  each thread from legacy PR/QA wrapper state into `SessionPullRequest` and
  retires every running or blocked wrapper.
- `PRWATCH-in-flight-upgrade`: Active user-visible wrapper turns are detached,
  tagged as review, publication, or watch tasks, and allowed to settle as
  ordinary turns. Obsolete hidden wrapper workers and their pending prompts are
  made terminal so removed routing cannot resume them.
- `PRWATCH-steering-upgrade`: Queued legacy steering text is discarded without
  replay. Retired wrapper records and the legacy steering model are removed.

## 4. Success Criteria

- `PRWATCH-accept-tool-driven`: The visible coding turn publishes the PR,
  registers it using `hitch.pr` with `action=watch` and receives updates,
  with no Hitch publication path, hidden monitor, or feedback agent.
- `PRWATCH-accept-bounded`: Pending gates return a snapshot without waiting
  for a second observation.
- `PRWATCH-accept-agent-fix`: The agent can inspect actionable changes, fix,
  test and publish without renewing the subscription.
- `PRWATCH-accept-safe-state`: Only the exact owning invocation updates its
  session record; review-guidance calls and stale results cannot overwrite it,
  and an ordinary coding turn cannot establish a PR without validating the
  publishing checkout.
- `PRWATCH-accept-stage-authority`: Background maintenance polls only active
  subscriptions; rendering never polls GitHub.
  Only the current invocation or its persistent poller updates the snapshot.
- `PRWATCH-accept-no-wrapper`: PR follow-ups create ordinary turns and
  no `pr_qa` workflow or framework steering row.
- `PRWATCH-accept-persistent`: After the first comments and after readiness,
  later feedback is delivered without another manual watch call. Repeated
  evidence does not launch duplicate turns. Terminal observation and explicit
  unwatch stop polling, including across process restarts.

## Multiple hosts

- `PRWATCH-hosts` In [multi-host deployments](multiple-hosts.md), share the
  persistent polling budget per PR and publish observations to the other
  daemons. The session owner checks the registration, delivers follow-ups
  and performs any eligible Auto-pull on its local project checkout.
