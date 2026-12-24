# hitch
Human Interface for Taming Coding Helpers

## Architecture

Hitch is a server-rendered Django application that provides a local browser UI
for Codex. The `hitch.main` app owns the page views, form endpoints, SSE
streaming endpoints, templates, and data model. Django's ORM stores durable
application state in SQLite by default, including spawned Codex workers,
approval and user-input handoffs, user settings, archived usage metadata, and
Hitch-managed system-agent workflows. Codex conversation history still lives in
Codex rollout files; Hitch reads those files directly when it needs details the
SDK does not expose in the normal thread view.

Runtime work is split between the Django request process and detached worker
subprocesses. When a user starts or resumes a session, the view layer uses the
`openai-codex` SDK to create or resume a Codex thread, then `codex_pool` starts
a `codex_worker` Django management command for a single turn. The worker talks
to the Codex app-server, writes raw SDK events to per-worker JSONL files,
updates its `CodexInstance` row as it progresses, and uses database rows to
bridge browser approvals and structured input requests. The browser follows
active turns through `EventSource`/Server-Sent Events, while optional managed
git worktrees isolate agent edits under `~/.hitch/worktrees`.

The `hitch.main` app is organized into four packages plus the web layer at
the top level:

- `runtime/` -- the Codex worker/app-server runtime: `codex_pool` (worker
  spawning, app-server pooling, reconciliation), `codex_tools` (dynamic Hitch
  tools), `streaming` (SSE),
  `rollout`/`rollout_state` (rollout-file reading), `codex_events`,
  `disk_cleanup`, periodic maintenance, and process/host infrastructure.
- `workflows/` -- agent-driven PR watch, `gh` CLI integration, PR handoff/stage
  bookkeeping, and historical system-session identification.
- `sessions/` -- session-page support: entry/metadata display, settings and
  signed settings cookies, session indexing, stage derivation, and token
  usage.
- `swarm.py` -- project message boards and direct messages between coding sessions.
- top level -- `views`, `models`, `caches`, `formatting`, and the
  git/repo utilities (`repos`, `worktrees`, `git_support`, `diffs`).

## Major frameworks and dependencies

- Python 3.13 or newer
- Django 6 for the web app, ORM, templates, auth, and tests
- Gunicorn for the installed systemd HTTP service
- SQLite via Django's built-in database backend
- `openai-codex` for Codex app-server and thread APIs
- `markdown-it-py` and Pygments for rendering formatted model output
- `uv` for dependency management and environment setup
- `just` for local development, test, and formatting tasks
- Ruff, mypy, `django-stubs`, and `django-stubs-ext` for linting and type checks
- Coverage.py and Django's test runner for test coverage
- Playwright for browser-oriented QA checks
- Ollama as the optional local model provider used by `just run_qwen`

## Local development

The fastest path to a working dev server — and the only one that does not
require a ChatGPT/OpenAI account — is to point Codex at a local
`qwen2.5-coder:0.5b` running under `ollama`:

```sh
just run_qwen
```

Prerequisites:

- [`uv`](https://docs.astral.sh/uv/) and [`just`](https://just.systems/) on PATH
- [`podman`](https://podman.io/) on PATH for `just test`, `just
  test-integration`, and `just coverage`
- [`ollama`](https://ollama.com) on PATH (the recipe will start `ollama serve`
  in the background if nothing is listening on `:11434`)

Codex and Node/npm do not need to be installed separately. `uv sync` installs
the runtime bundled with the pinned `openai-codex` package, keeping the Python
SDK and Codex executable on the same version. When a newer Astra-capable
`codex` executable is already on `PATH`, Hitch prefers it over the bundle so
new rollout-only models are available without waiting for the next Python SDK
release.

What the recipe does:

1. Starts `ollama serve` if it is not already running, then `ollama pull
   qwen2.5-coder:0.5b`.
2. Writes a Codex config to `${TMPDIR:-/tmp}/hitch-codex-home/config.toml`
   that sets `model = "qwen2.5-coder:0.5b"` and `model_provider =
   "ollama"`. Your real `~/.codex/config.toml` is untouched.
3. Runs `manage.py migrate` and `manage.py runserver` with `CODEX_HOME`
   pointed at that temp dir, so every Codex worker the app spawns uses
   the local model.

If you have a ChatGPT account and would rather use the model Codex picks
up from your own `~/.codex/config.toml`, run `just run` instead.

## Tests

`just test`, `just test-integration`, and `just coverage` run inside a Podman
container. The container uses an isolated `HOME`, `HITCH_HOME_DIR`, and
`CODEX_HOME`, keeps worker isolation set to `direct`, and does not mount the
host's Hitch state. Integration tests use host networking so they can reach the
local Ollama service on `127.0.0.1:11434`.

## Response compression

When proxying Hitch through nginx, enable gzip in Hitch's `server` block for
HTML and its text assets:

```nginx
gzip on;
gzip_comp_level 5;
gzip_min_length 256;
gzip_vary on;
gzip_proxied any;
gzip_types text/css text/javascript application/javascript application/json image/svg+xml text/plain;
```

HTML is included automatically. Keep `text/event-stream` out of the list so
compression does not buffer live session events. These settings compress the
current response without caching session data. Session CSS and JavaScript use
content ETags and `Cache-Control: no-cache` so browsers revalidate every reuse.
Validate with `nginx -t` before reloading nginx. See the
[nginx gzip directives](https://nginx.org/en/docs/http/ngx_http_gzip_module.html).
