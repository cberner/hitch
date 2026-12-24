# Run Hitch across multiple hosts

One Hitch server owns the browser origin and the existing SQLite database.
It also runs the local execution daemon. Each additional machine runs
`just daemon` and makes outbound requests to the server. Keep Codex homes,
worker logs, Git clones and worktrees on the machine that runs them.

## Prepare the installation

Use this configuration for **mutually trusted machines under one operator**.
Each daemon handles browser requests, receives cookies and has application-wide
read/write access to Hitch data. Treat a daemon token like server credentials.
Use a private network or access proxy for the browser UI. Allow authenticated
daemon POSTs at `/_hitch/daemon/` through the proxy, preserve the public Host,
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

Stop the old service and workers and back up SQLite before upgrading. Existing
sessions and repository paths take the server's ID at migration time. Keep the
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
it. Use one threaded Gunicorn worker as in the recipe. Routing and transaction
leases live in that process. To add machines, extend the JSON map and restart
the server. Leave all host variables unset for a single-machine deployment.
Detached workers on the central machine use the same `HITCH_BIND` address
for authenticated session reads on remote hosts. If you launch Gunicorn
directly on a custom TCP address, export `HITCH_BIND` with that address.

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
   The form submits to the displayed host even if loads change.
3. Open any session from the combined list. Its original daemon handles
   worktrees, streaming, follow-ups, recovery and cleanup. Profile and Usage
   offer a host selector for local operations and account information.

New sessions can use `hitch.session` to list visible sessions across hosts in
their project. Use `read` or `get_worktree` with a session ID to inspect a
conversation or Git changes. Only the owning host opens files. The [tool
specification](specs/session-tools.md) describes pagination and visibility.

## Failure behavior and limits

Each daemon keeps an outbound HTTP long poll open for browser work. The
server returns queued work immediately or waits up to five seconds for it.
Set the proxy read timeout above five seconds. Daemons renew idle polls
immediately and post response headers, cookies and stream chunks separately.
On the standard 64-thread server, up to 32 polls can wait within a shared
limit of 48 waiting polls and active streams. At capacity, daemons fall back
to short polling with at least 250 ms between idle poll starts.

After ten seconds without a poll the server excludes that
daemon. An unavailable owner returns HTTP 503. The server never replays a
claimed browser request. If a connection fails during submission, check the
session list before resubmitting. Swarm conversations and queued DMs remain
in SQLite. Delivery resumes on the recipient host when it reconnects.

The internal state endpoint accepts parameterized Django ORM statements over
HTTP from authenticated daemons and their detached workers. The server uses
SQLite's authorizer to restrict table access and functions and deny schema
changes. A host-bound transaction ID keeps nested savepoints and writes on one
server connection. Abandoned transactions roll back after 30 idle seconds.
The server is required for operation. Plan for network round trips per query
and SQLite's single writer. Prefer low-latency links.

Run `just test-hosts` for the isolated two-installation check. It uses a
temporary SQLite database and two Codex homes inside a network-isolated
Podman container. No live deployment or model credentials are needed.
