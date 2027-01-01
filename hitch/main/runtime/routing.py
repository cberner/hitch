"""Route owner work through a single server process. Daemons only dial out."""

import json
import secrets
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from queue import Empty, Full, Queue
from threading import Condition
from typing import Any, override

from django.conf import settings
from django.contrib.auth.middleware import AuthenticationMiddleware
from django.db.models import Count
from django.http import HttpRequest, HttpResponse, HttpResponseBase, JsonResponse, StreamingHttpResponse
from django.urls import Resolver404, resolve, reverse
from django.utils.html import format_html
from django.views.decorators.csrf import csrf_exempt

from hitch.main import repos
from hitch.main.models import CodexInstance, ProjectCheckout, SessionMetadata, UserSettings, current_host
from hitch.main.runtime import daemon_client, host_tasks, session_tool, streaming
from hitch.main.runtime.api import caller_host, dispatch, operation
from hitch.main.runtime.input_images import _INPUT_IMAGE_MAX_REQUEST_BYTES
from hitch.main.sessions.settings_cookies import _SELECTED_PROJECT_COOKIE, _read_cookie, _valid_selected_project_id

_REQUEST_HEADERS = (
    "Accept", "Content-Type", "Cookie", "Origin", "Referer", "Last-Event-ID", "If-None-Match",
    "X-CSRFToken", "X-Hitch-Refresh", "X-Requested-With",
)
_versions: dict[str, str] = {}
_PROJECT_ROUTES = {"new_session", "new_project", "sync_project"}
_HOST_ROUTES = _PROJECT_ROUTES | {"profile", "nuke_codex", "usage_refresh"}
_seen: dict[str, float] = {}
_lock = threading.Lock()
_pending = threading.BoundedSemaphore(8)
_waiters: dict[str, Condition] = {}
_OFFLINE_SECONDS = 10
_POLL_SECONDS = _OFFLINE_SECONDS / 2
# Keep at least 16 of the shared long-request slots available for browser streams.
_MAX_WAITERS = 32


def online(host: str) -> bool:
    last_poll = _seen.get(host)
    return host == settings.HITCH_HOST_ID or (last_poll is not None and time.monotonic() - last_poll < _OFFLINE_SECONDS)


def supports_tasks(host: str) -> bool:
    return host in settings.HITCH_DAEMONS and host in _versions and online(host)


def _placement(request: HttpRequest) -> str:
    hosts = [host for host in settings.HITCH_HOSTS if online(host)]
    project_id = _valid_selected_project_id(request.GET.get("project"))
    if "project" not in request.GET and "cwd" not in request.GET:
        if request.user.is_authenticated:
            project_id = UserSettings.objects.filter(user=request.user).values_list(
                "selected_project_id", flat=True,
            ).first()
        else:
            project_id = _valid_selected_project_id(_read_cookie(request, _SELECTED_PROJECT_COOKIE))
    if project_id:
        linked = set(ProjectCheckout.objects.filter(project_id=project_id).values_list("host_id", flat=True))
        hosts = [host for host in hosts if host in linked]
        if not hosts:
            return ""
    loads = dict(CodexInstance.all_hosts.filter(
        status__in=CodexInstance.ACTIVE_STATUSES,
    ).values_list("host_id").annotate(total=Count("pk")))
    return min(hosts, key=lambda host: loads.get(host, 0), default=current_host())


def _owner(request: HttpRequest) -> str:
    try:
        match = resolve(request.path_info)
    except Resolver404:
        return current_host()
    if match.url_name == "new_session" and "host" not in request.GET:
        return _placement(request)
    if match.url_name in _HOST_ROUTES:
        return request.GET.get("host", current_host())
    thread = match.kwargs.get("session_id")
    if not thread:
        return current_host()
    return (
        SessionMetadata.all_hosts.filter(thread_id=thread).values_list("host_id", flat=True).first()
        or CodexInstance.all_hosts.filter(thread_id=thread).order_by("-pk").values_list("host_id", flat=True).first()
        or current_host()
    )


@dataclass
class Job:
    host: str
    payload: bytes
    key: str = field(default_factory=secrets.token_urlsafe)
    replies: Queue[tuple[dict[str, Any], bytes]] = field(default_factory=lambda: Queue(maxsize=8))
    file_slot: bool = False

    def close(self) -> None:
        with _lock:
            _jobs.pop(self.key, None)
            if self.file_slot:
                self.file_slot = False
                streaming.LONG_REQUEST_SLOTS.release()

    def receive(self) -> tuple[dict[str, Any], bytes]:
        deadline = time.monotonic() + 300
        while True:
            try:
                return self.replies.get(timeout=1)
            except Empty:
                if not online(self.host) or time.monotonic() >= deadline:
                    raise

    def __iter__(self) -> Iterator[bytes]:
        try:
            while True:
                info, chunk = self.receive()
                if info["done"]:
                    return
                yield chunk
        except Empty:
            return
        finally:
            self.close()


_jobs: dict[str, Job] = {}


def _enqueue(job: Job) -> None:
    with _lock:
        _jobs[job.key] = job
        if waiter := _waiters.get(job.host):
            waiter.notify()


def _claim(host: str) -> bytes:
    for job in _jobs.values():
        if job.host == host and job.payload:
            payload, job.payload = job.payload, b""
            return payload
    return b""


def _poll(host: str) -> bytes:
    with _lock:
        _seen[host] = time.monotonic()
        # A reconnect supersedes a poll whose socket may already be gone.
        if previous := _waiters.pop(host, None):
            previous.notify()
        if payload := _claim(host):
            return payload
        if len(_waiters) >= _MAX_WAITERS or not streaming.LONG_REQUEST_SLOTS.acquire(blocking=False):
            return b""
        waiter = _waiters[host] = Condition(_lock)
        try:
            # Release the queue lock while waiting, atomically with registration.
            waiter.wait(timeout=_POLL_SECONDS)
            return _claim(host) if _waiters.get(host) is waiter else b""
        finally:
            if _waiters.get(host) is waiter:
                del _waiters[host]
            streaming.LONG_REQUEST_SLOTS.release()


@operation("projects/clone-origin")
def project_clone_origin(project_id: int) -> str:
    # The server's own checkout takes precedence, even during a remote API call.
    checkouts = ProjectCheckout.objects.filter(project_id=project_id)
    master = checkouts.filter(host_id=settings.HITCH_HOST_ID).first()
    if master and (origin := repos.clone_origin(master.repo_path)):
        return origin
    for checkout in checkouts.exclude(host_id=current_host()).order_by("pk"):
        if checkout.host_id not in settings.HITCH_DAEMONS or not online(checkout.host_id):
            continue
        job = Job(checkout.host_id, b"")
        header = {"id": job.key, "hosts": settings.HITCH_HOSTS, "source_checkout": checkout.repo_path}
        job.payload = json.dumps(header).encode() + b"\n"
        _enqueue(job)
        try:
            _, data = job.replies.get(timeout=5)
            if data:
                return data.decode(errors="replace")
        except Empty:
            continue
        finally:
            job.close()
    return ""


def forward_session(caller_host: str, owner: str, body: bytes) -> bytes:
    if owner not in settings.HITCH_DAEMONS or not online(owner):
        raise session_tool.SessionError("Session host unavailable.")
    job = Job(owner, b"")
    header = {"id": job.key, "hosts": settings.HITCH_HOSTS, "session_caller_host": caller_host}
    job.payload = json.dumps(header).encode() + b"\n" + body
    _enqueue(job)
    try:
        _, data = job.replies.get(timeout=12)
        return data
    except Empty as exc:
        raise session_tool.SessionError("Session host timed out.") from exc
    finally:
        job.close()


@csrf_exempt
def daemon_api(request: HttpRequest, operation: str) -> HttpResponse:
    host = request.headers.get("X-Hitch-Host", "")
    token = settings.HITCH_DAEMONS.get(host)
    if operation == "session" and host == current_host():
        token = daemon_client.local_session_token()
    authorization = request.headers.get("Authorization", "").encode()
    if request.method != "POST" or not token or not secrets.compare_digest(authorization, f"Bearer {token}".encode()):
        return HttpResponse(status=403)
    if operation not in {"poll", "reply"} and request.content_type != "application/json":
        return JsonResponse({"error": "expected JSON"}, status=415)
    if operation == "session":
        if not _pending.acquire(blocking=False):
            return HttpResponse(status=503)
        try:
            return HttpResponse(session_tool.owner_request(host, request.read(8192), route=True),
                                content_type="application/json")
        finally:
            _pending.release()
    if operation == "poll":
        if request.headers.get("X-Hitch-Tasks") == "1":
            _versions[host] = request.headers.get("X-Hitch-Revision", "")[:64]
        else:
            _versions.pop(host, None)
        return HttpResponse(_poll(host), content_type="application/octet-stream")
    if operation == "reply":
        header, _, chunk = request.read().partition(b"\n")
        try:
            info = json.loads(header)
        except ValueError:
            return HttpResponse(status=400)
        if not isinstance(info, dict) or not isinstance(info.get("id"), str) or not isinstance(info.get("done"), bool):
            return HttpResponse(status=400)
        with _lock:
            target = _jobs.get(info["id"])
            if not target or target.host != host or target.payload:
                return HttpResponse(status=410)
        try:
            target.replies.put((info, chunk), timeout=5)
        except Full:
            return HttpResponse(status=503)
        return HttpResponse()
    return dispatch(host, operation, request.read())


class HostRouter:
    def __init__(self, get_response: Callable[[HttpRequest], HttpResponseBase]):
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponseBase:
        if settings.HITCH_SERVER_URL or not settings.HITCH_HOSTS or request.path_info.startswith("/_hitch/v1/"):
            return self.get_response(request)
        owner = _owner(request)
        if owner == current_host():
            return self.get_response(request)
        if not owner and request.method == "GET" and request.path_info == reverse("new_session"):
            return HttpResponse(format_html(
                'No host for this project is online. <a href="{}?host={}">Choose another project</a>.',
                reverse("new_session"), current_host(),
            ), status=503)
        if owner not in settings.HITCH_HOSTS or not online(owner):
            return HttpResponse("Hitch host unavailable", status=503)
        if not _pending.acquire(blocking=False):
            return HttpResponse("Hitch busy", status=503)
        try:
            route = resolve(request.path_info).url_name
            if route in _HOST_ROUTES:
                request.META["hitch.target"] = owner
                if route == "new_session":
                    request.META["hitch.revision"] = _versions.get(owner, "")
                # Scope checkout and session metadata queries to the selected host.
                # Profile aggregation still runs in the server's own index context.
                token = caller_host.set(owner if route in _PROJECT_ROUTES else None)
                try:
                    return self.get_response(request)
                finally:
                    caller_host.reset(token)
            return _forward(request, owner)
        finally:
            _pending.release()

    def process_exception(self, request: HttpRequest, exception: Exception) -> HttpResponse | None:
        if isinstance(exception, host_tasks.HostUnavailableError):
            return JsonResponse({"error": str(exception)}, status=503)
        return None


def _forward(request: HttpRequest, owner: str) -> HttpResponseBase:
    from hitch.main.sessions.hitch_instructions import DEFAULT_HITCH_EXTRA_INSTRUCTIONS
    from hitch.main.sessions.session_settings import (
        _guest_model_preferences_are_missing,
        _stored_settings_with_local_defaults,
    )

    defaults = _stored_settings_with_local_defaults(request)
    if defaults.hitch_extra_instructions is None:
        defaults = defaults._replace(hitch_extra_instructions=DEFAULT_HITCH_EXTRA_INSTRUCTIONS)
    headers = {key: request.headers[key] for key in _REQUEST_HEADERS if key in request.headers}
    headers["Cookie"] = "; ".join(
        item for item in headers.get("Cookie", "").split(";")
        if item.partition("=")[0].strip() in {settings.CSRF_COOKIE_NAME, "messages"}
    )
    headers["Host"] = request.get_host()
    body = request.read(_INPUT_IMAGE_MAX_REQUEST_BYTES + 1)
    if len(body) > _INPUT_IMAGE_MAX_REQUEST_BYTES:
        return HttpResponse("Request too large", status=413)
    job = Job(owner, b"")
    header = json.dumps({
        "user": [request.user.pk, request.user.get_username()] if request.user.is_authenticated else None,
        "settings": defaults._asdict(),
        "guest_model_unset": _guest_model_preferences_are_missing(request),
        "id": job.key, "headers": headers, "path": request.get_full_path(), "method": request.method,
        "scheme": request.scheme, "hosts": settings.HITCH_HOSTS,
        "offline": [host for host in settings.HITCH_HOSTS if not online(host)],
    })
    job.payload = header.encode() + b"\n" + body
    _enqueue(job)
    try:
        info, chunk = job.receive()
    except Empty:
        job.close()
        return HttpResponse("Hitch host timed out", status=503)
    response: HttpResponseBase
    if info["done"]:
        job.close()
        response = HttpResponse(chunk, status=info["status"])
    else:
        response = StreamingHttpResponse(job, status=info["status"])
    for key, value in info["headers"]:
        response[key] = value
    if isinstance(response, StreamingHttpResponse):
        if response["Content-Type"].partition(";")[0] == "text/event-stream":
            response.streaming_content = streaming.capacity_limited_stream(iter(job))
        else:
            # A file must keep its declared length and content type. Reject it before sending headers.
            job.file_slot = streaming.LONG_REQUEST_SLOTS.acquire(blocking=False)
            if not job.file_slot:
                response.close()
                return HttpResponse("Hitch busy", status=503)
    for cookie in info["cookies"]:
        response.cookies.load(cookie)
    return response


class ForwardedUser(AuthenticationMiddleware):
    """Authenticate browser requests once at the central origin."""

    @override
    def process_request(self, request: HttpRequest) -> None:
        from django.contrib.auth.models import AnonymousUser, User

        user = request.META.get("hitch.user")
        request.user = User(pk=user[0], username=user[1]) if user else AnonymousUser()
