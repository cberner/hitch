# Run Hitch across multiple hosts

One Hitch server owns the browser origin and the existing SQLite database.
It also runs the local execution daemon. Each additional machine runs
`just daemon` and makes outbound requests to the server. Keep Codex homes,
worker logs, Git clones and worktrees on the machine that runs them.

The central server renders New session, project setup, Profile, Usage,
Swarm and the session list. It reads account settings and browser preferences,
validates form choices and sends the selected host a launch request with
resolved settings, instructions and attachments. The host supplies its
repository and model catalog, runs Git and Codex, and tracks its sessions.
Only an individual session page and its associated actions, files and
streams use the owning host's web views. This keeps transcript rendering
and live updates next to the rollout files.

## Prepare the installation

Use this configuration for **mutually trusted machines under one operator**.
Each daemon handles session requests, receives resolved user preferences,
CSRF and message cookies and can read and change shared Hitch data. Treat a daemon token like server credentials.
Use a private network or access proxy for the browser UI. Allow authenticated
daemon POSTs at `/_hitch/v1/` through the proxy, preserve the public Host,
allow image uploads plus framing overhead and disable buffering for event
streams. Use HTTPS. Plain HTTP is supported only on loopback.

Install the same Hitch revision, runtime dependencies, Git and Codex on each
machine. Configure local Git and Codex access on each one. Keep clocks in sync.
Set the **same** production `DJANGO_SECRET_KEY` and `ADDITIONAL_ALLOWED_HOSTS`
on all machines so signed cookies, browser Host and CSRF checks agree.
Include the server's hostname in the allowed hosts. Keep secrets in private
service configuration. Generate a different random token for each daemon with
`python -c 'import secrets; print(secrets.token_urlsafe(32))'`.

## Start the central server

Stop all daemons, the server and detached workers and back up SQLite before
upgrading. Update the proxy and all installations together. The v1 API
replaces the old SQL endpoint and does not support mixed versions. Start
the central server before restarting remote daemons.

New session warns when the target daemon reports a different Git revision
or either revision is unknown. Compatible daemons can still start sessions.
A daemon predating the host operations protocol must be updated and
restarted first. A pull alone does not update a running daemon. Ensure the
proxy passes `X-Hitch-Tasks` and `X-Hitch-Revision` on the poll endpoint.

Existing sessions and repository paths take the server's ID at migration time. Keep the
default `local` if already migrated. Host IDs are stable, case sensitive and
unique. Run migrations **only on the server**. For example, with a token
already stored in `LAB_TOKEN` and production settings exported, run

```sh
export HITCH_HOST_ID=local
export HITCH_DAEMONS="$(printf '{"lab":"%s"}' "$LAB_TOKEN")"
uv run --locked python manage.py migrate --settings hitch.settings.prod
just server
```

The server binds to `127.0.0.1:8000` by default. Set `HITCH_BIND` to change
it. Use one threaded Gunicorn worker as in the recipe. The routing queue
lives in that process. To add machines, extend the JSON map and restart
the server. Leave all host variables unset for a single-machine deployment.
Detached workers on the central machine use the same `HITCH_BIND` address
for authenticated session reads on remote hosts. If you launch Gunicorn
directly on a custom TCP address, export `HITCH_BIND` with that address.

### Host identity and rollback

Before the first migration or startup with this version, verify the ID on
each machine. Keep the original ID if the machine already has sessions.
Hitch records it in `$HITCH_HOME_DIR/worktrees/.hitch-host-id` (by default
`~/.hitch/worktrees/.hitch-host-id`). A different ID blocks migration, startup
and worktree cleanup. Restore the configured ID if the check fails.

For a full rollback, stop all daemons and workers, disable automatic updates,
and restore the pre-upgrade database and matching code. Reversing migration
0091 keeps only the central host's checkout for each project. Link any
remote-only projects to a local checkout first. Reversing the migrations
cannot recover deleted Inbox history.

## Start a remote host

On the machine called `lab`, export the shared production settings, then run

```sh
export HITCH_HOST_ID=lab
export HITCH_SERVER_URL=https://hitch.example.org
export HITCH_DAEMON_TOKEN="$LAB_TOKEN"
just daemon
```

Run one daemon for that ID. Use a service supervisor to restart it on failure.
Leave `HITCH_DAEMONS` unset on remote machines. A daemon needs no inbound
port, database file, database credentials or network filesystem.

## Use the hosts

1. Open the central UI. In Create project choose the execution host. Create
   a project on one host. On another host choose **Link to** that project and
   select its local checkout. This shares the project's settings, prompt
   history and Swarm. Matching names or paths alone never link projects.
2. Open New session. Hitch preselects the online host with the fewest starting
   and running turns, preferring the server on a tie. A preselected project
   narrows placement to its linked checkouts. The **Execution host** dropdown
   overrides the choice and reloads the machine's repositories and models.
   The form submits to the displayed host even if loads change. If all
   linked hosts are offline, choose another project or wait for a host to
   return. You can select any project on the displayed host. If it has no
   checkout there, click **Sync** beside Project before starting the session.
   The target host needs Git access to the project's SSH or HTTPS origin.
   Sync clones into `~/.hitch/projects/<name>` under the target Hitch account
   and links the new checkout. The directory name is the Hitch project name,
   regardless of where the source checkout lives. If that path already exists,
   use **Link to** in Create project to link the checkout explicitly.
3. Open any session from the combined list. Its original daemon handles
   worktrees, streaming, follow-ups, recovery and cleanup. Profile and Usage
   offer a host selector for local operations and account information.

New sessions can use `hitch.session` to list visible sessions across hosts in
their project. Use `read` or `get_worktree` with a session ID to inspect a
conversation or Git changes. Only the owning host opens files. The [tool
specification](specs/session-tools.md) describes pagination and visibility.

Workers can use `hitch.status` to replace or clear their session's handoff
notes. The server stores them for the owning host. Swarm and the session
pane show the same notes, along with any automatic PR readiness indicator.

## Failure behavior and limits

Each daemon keeps an outbound HTTP long poll open for host operations and session requests. The
server returns queued work immediately or waits up to five seconds for it.
Set the proxy read timeout above five seconds. Daemons renew idle polls
immediately. A host operation carries a task name and named JSON arguments
and returns JSON. Session starts can append binary images. For session
requests the daemon posts response headers, cookies and stream chunks.
On the standard 64-thread server, up to 32 polls can wait within a shared
limit of 48 waiting polls and active streams. At capacity, daemons fall back
to short polling with at least 250 ms between idle poll starts. Remote images
share this budget and return HTTP 503 when full. Retry after a slot opens.

After ten seconds without a poll the server excludes that
daemon. An unavailable owner returns HTTP 503. The server never replays a
claimed operation or session request. If a connection fails during submission, check the
session list before resubmitting. Swarm conversations and queued DMs remain
in SQLite. Delivery resumes on the recipient host when it reconnects.

## Shared state API

Daemons and detached workers send authenticated JSON POSTs to named
operations. For example, `POST /_hitch/v1/workers/claim/` takes
`{"instance_id":42,"pid":1234}`. It returns `{"result":1}` when the
worker is active on the calling host or `{"result":0}` if no row matched.
The server checks the bearer token against `X-Hitch-Host`, validates the
arguments and applies host ownership rules. Browser login sessions stay
on the central server. The owner receives the authenticated user ID and
username with the forwarded session request.

The server owns queries and transaction boundaries. A client cannot submit
SQL or hold a transaction open across requests. A lost response can still
mean a write committed. Hitch does not automatically retry it. Only the
poll and reply routes use binary framing to carry browser uploads, files
and stream chunks. Plan for network round trips per operation and SQLite's
single writer. Prefer low-latency links.

Run `just test-hosts` for the isolated two-installation check. It uses a
temporary SQLite database and two Codex homes inside a network-isolated
Podman container. No live deployment or model credentials are needed.
