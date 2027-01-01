# Multiple hosts

Status: Implemented

## Overview

One Hitch installation can span several trusted machines. Each runs one
Hitch daemon with its own Codex account configuration, workers, local state
and Git checkouts. The central server runs the local daemon and owns
SQLite. Browsers use its origin. Remote daemons and detached workers use
only the authenticated central HTTP API. Remote daemons need no inbound port.

## Requirements

- `HOST-identity` Each daemon has a stable operator-assigned ID. Upgrading
  assigns existing rows and project checkouts to the migrating host. An
  unconfigured installation keeps SQLite and the ID `local`. Pin the ID
  locally before migration or serving. A mismatch blocks startup and
  worktree cleanup. Reversing the checkout migration restores the migrating
  host's paths and requires a checkout on that host for every project.
- `HOST-api` Shared state operations use authenticated, versioned JSON
  requests with named arguments. Validate arguments on the server and
  derive the calling host from the authenticated connection. Only the
  central server executes database queries and owns transactions. Never
  accept caller-supplied SQL or replay a write on a lost response. Keep
  browser login sessions and preference cookies on the server. Forward
  identity and server-resolved settings to the session owner. Poll and reply
  may carry binary attachments and session traffic.
- `HOST-ui` The server renders every page except individual sessions. It
  handles forms, authentication, settings and redirects. Only session routes
  with a thread ID may reach a daemon as browser requests. For other pages
  use named operations with validated arguments over the v1 long poll.
  Daemons advertise their operation protocol and running Git revision.
  [New session](new-session.md) warns on version differences.
- `HOST-project` A project may have one default checkout on each host. Link
  each checkout explicitly. Project settings, visibility, prompt history and
  Swarm follow the project ID. Matching filesystem paths alone confer no
  relationship between hosts.
- `HOST-placement` New session, project setup, account quota and process
  cleanup offer a host dropdown. New session preselects the online host
  with the fewest starting and running turns among linked checkouts for a
  selected project. Honor the account selection for signed-in users and the
  signed cookie for guests. If no linked host is online, return 503 with an
  option to choose another project. Prefer the server on ties. Exclude a daemon after ten
  seconds without a poll. Pin submission to the displayed host even when
  load changes. Switching hosts keeps the selected project. Require
  [Sync](new-session.md) before starting with an unlinked project.
  The server validates options against the target's repositories and models
  and supplies the launch settings and instructions. The chosen daemon
  pulls, creates worktrees and starts workers locally.
  Side questions and debug links open on the originating host.
- `HOST-sync` On explicit Sync, the target daemon clones the project's Git
  origin using its own access and links the new checkout to the same project.
  Always clone into `~/.hitch/projects/<name>` under the target Hitch user's
  home directory, using the Hitch project name. Prefer the central server's
  Git origin when available, otherwise use an online linked host's origin.
  Include synced checkouts in repository discovery. Never replace an existing path.
- `HOST-owner` A thread belongs to its original host. Its daemon handles
  transcript and image reads, session actions, streaming, steering,
  approval and model changes, PR follow-ups, worker recovery and cleanup.
  Browser approval and structured input responses update shared rows.
  Daemons claim operations and session requests once by HTTP long polling. If no work is
  queued, wait up to five seconds and wake the owning daemon as soon as
  work arrives. Reconnecting replaces an older poll for the same host.
  Bound waiting polls to preserve server capacity for streams, replies
  and ordinary requests. At capacity, continue checking for queued work
  with short polls. Only event streams may send SSE reconnect frames.
  Reject forwarded files with HTTP 503 when all streaming slots are busy.
  An unreachable owner returns 503. Hitch never starts a replacement turn
  elsewhere or automatically resubmits a browser POST.
- `HOST-session-tool` The [session tool](session-tools.md) reads conversations
  and worktrees on their owner. Detached workers send cross-host reads to
  the authenticated central API. The server and owner both check the calling
  host, session visibility and shared project. An offline host fails the
  read without opening any local path on the caller.
- `HOST-index` The session list merges all hosts, shows host IDs and uses
  shared live state plus the latest owner-published stage for remote rows.
  Each host independently refreshes its active and archived indexes, rollout
  stages and token counts. Usage totals aggregate cached counts from all
  hosts. A stale remote cache can leave totals partial until the owner refreshes.
- `HOST-background` Only the owner delivers queued DMs and acts on PR
  observations for its sessions. Registrations for the same PR share a
  polling budget and can reuse the same observation. An offline recipient's
  DMs remain pending in order until that daemon resumes and rechecks eligibility.

## Success criteria

A session on one host can discover, read and message sessions in the same
project on a second host. Its owner can be offline and return without losing
the queue. A full scan, dead PID, identical checkout path or expired worktree
on one host cannot invalidate another host's sessions or trigger local actions
on their behalf.
