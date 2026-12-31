"""Database models for the main hitch app.

CodexInstance tracks a detached ``codex app-server`` worker subprocess that
runs exactly one turn for a Codex thread and then exits. The row outlives the
Django process that spawned it so the running turn can be reconciled (status,
events file location) after a server restart.

ApprovalRequest and UserInputRequest are the cross-process handoffs for
interactive browser prompts: the worker creates a pending row when codex's
app-server asks the client for a decision or structured user input, the
Django view records the user's pick on a POST, and the worker's polling loop
picks the answer up and responds to the JSON-RPC request. The rows outlive
both sides so the SSE stream and the request handler can race freely without
losing the answer.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any, ClassVar, NamedTuple, override

from django.conf import settings
from django.db import models, transaction

from hitch.main.runtime.api import caller_host


class ProjectManager(models.Manager["Project"]):
    @override
    def get_queryset(self) -> models.QuerySet[Project]:
        return super().get_queryset().prefetch_related("checkouts")


class Project(models.Model):
    """A git repository grouping for visible Codex sessions."""

    AUTO_PR_FOLLOW_GLOBAL: ClassVar[str] = "follow_global"
    AUTO_PR_ON: ClassVar[str] = "on"
    AUTO_PR_OFF: ClassVar[str] = "off"
    AUTO_PR_CHOICES: ClassVar[tuple[tuple[str, str], ...]] = (
        (AUTO_PR_FOLLOW_GLOBAL, "Follow global"),
        (AUTO_PR_ON, "On"),
        (AUTO_PR_OFF, "Off"),
    )

    name = models.CharField(max_length=200)
    extra_system_prompt = models.TextField(blank=True, default="")
    auto_pr_mode = models.CharField(
        max_length=16,
        choices=AUTO_PR_CHOICES,
        default=AUTO_PR_FOLLOW_GLOBAL,
    )
    auto_pull_enabled = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = ProjectManager()

    class Meta:
        ordering = ["name", "pk"]

    @override
    def __str__(self) -> str:
        return self.name

    @classmethod
    @transaction.atomic
    def create_with_checkout(cls, *, repo_path: str, git_common_dir: str = "", **kwargs: Any) -> Project:
        project = cls.objects.create(**kwargs)
        ProjectCheckout.objects.create(project=project, repo_path=repo_path, git_common_dir=git_common_dir)
        return project

    remote_checkouts: list[ProjectCheckout] | None = None

    @property
    def local_checkout(self) -> ProjectCheckout | None:
        rows = self.checkouts.all() if self.remote_checkouts is None else self.remote_checkouts
        return next((row for row in rows if row.host_id == current_host()), None)

    @property
    def repo_path(self) -> str:
        checkout = self.local_checkout
        return checkout.repo_path if checkout else ""

    @property
    def git_common_dir(self) -> str:
        checkout = self.local_checkout
        return checkout.git_common_dir if checkout else ""


class RecentPrompt(models.Model):
    """Initial session prompt, before worker instructions are appended."""

    prompt = models.TextField()
    project = models.ForeignKey(Project, null=True, blank=True, on_delete=models.CASCADE)

    @override
    def __str__(self) -> str:
        return f"RecentPrompt(id={self.pk})"


def current_host() -> str:
    return caller_host.get() or str(settings.HITCH_HOST_ID)


class LocalManager[T: models.Model](models.Manager[T]):
    """Keep filesystem and process operations local unless explicitly aggregating."""

    @override
    def get_queryset(self) -> models.QuerySet[T]:
        return super().get_queryset().filter(host_id=current_host())


class HostOwned(models.Model):
    host_id = models.CharField(max_length=64, default=current_host, editable=False)

    class Meta:
        abstract = True


class ProjectCheckout(HostOwned):
    project = models.ForeignKey(Project, related_name="checkouts", on_delete=models.CASCADE)
    repo_path = models.CharField(max_length=4096)
    git_common_dir = models.CharField(max_length=4096, blank=True, default="")

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["host_id", "project"], name="host_project"),
            models.UniqueConstraint(fields=["host_id", "repo_path"], name="host_checkout"),
        ]

    @override
    def __str__(self) -> str:
        return f"{self.host_id}: {self.repo_path}"


class SessionMetadata(HostOwned):
    """Local metadata for a Codex thread that Hitch does not own on disk."""

    thread_id = models.CharField(max_length=128, unique=True)
    cwd = models.CharField(max_length=4096, blank=True, default="")
    project = models.ForeignKey(
        Project,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="sessions",
    )
    project_cleared = models.BooleanField(default=False)
    auto_pr_enabled = models.BooleanField(default=False)
    approval_mode = models.CharField(max_length=32, blank=True, default="")
    approval_snapshot_mode = models.CharField(max_length=32, blank=True, default="")
    approval_snapshot_instance_id = models.PositiveBigIntegerField(null=True, blank=True)
    model = models.CharField(max_length=256, blank=True, default="")
    reasoning_effort = models.CharField(max_length=32, blank=True, default="")
    codex_display_title = models.CharField(max_length=200, blank=True, default="")
    codex_name = models.CharField(max_length=200, blank=True, default="")
    codex_preview = models.TextField(blank=True, default="")
    codex_created_at = models.DateTimeField(null=True, blank=True, db_index=True)
    codex_updated_at = models.DateTimeField(null=True, blank=True, db_index=True)
    codex_archived = models.BooleanField(default=False, db_index=True)
    archive_local_only = models.BooleanField(default=False)
    codex_archived_at = models.DateTimeField(null=True, blank=True, db_index=True)
    codex_path = models.CharField(max_length=4096, blank=True, default="")
    promoted = models.BooleanField(default=False)
    codex_thread_source = models.CharField(max_length=64, blank=True, default="")
    codex_last_synced_at = models.DateTimeField(null=True, blank=True, db_index=True)
    quota_watch = models.JSONField(null=True, blank=True)
    status_bullets = models.JSONField(default=list, blank=True)
    usage_last_checked_at = models.DateTimeField(null=True, blank=True, db_index=True)
    derived_stage = models.CharField(max_length=32, blank=True, default="", db_index=True)
    derived_stage_source_mtime_ns = models.PositiveBigIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = LocalManager["SessionMetadata"]()
    all_hosts = models.Manager["SessionMetadata"]()

    class Meta:
        indexes = [
            # The global session list (``indexed_sessions``) orders the whole
            # table by ``-codex_updated_at, -id`` with no project filter; this
            # composite lets SQLite satisfy that ordering from the index instead
            # of a full-table filesort that grows with every Codex thread. The
            # leading column also covers the ``codex_updated_at__isnull`` filter.
            models.Index(
                fields=["-codex_updated_at", "-id"],
                name="main_sessio_codex_updated_idx",
            ),
            models.Index(fields=["cwd"], name="main_session_cwd_idx"),
            models.Index(fields=["updated_at"], name="main_session_updated_idx"),
            # Project-scoped, archive-filtered session list (see views). The
            # former ``["project", "-updated_at"]`` index was dropped: it sorted
            # on the local bookkeeping ``updated_at`` that no query orders by, so
            # it only added write amplification.
            models.Index(
                fields=["project", "codex_archived", "-codex_updated_at"],
                name="main_sessio_project_18730c_idx",
            ),
        ]

    @override
    def __str__(self) -> str:
        return f"SessionMetadata(thread_id={self.thread_id}, project={self.project_id})"

    @property
    def display_name(self) -> str:
        title = self.codex_name or self.codex_display_title or self.thread_id
        return " ".join(title.split())[:200]


class SessionIndexSyncState(HostOwned):
    """Last successful refresh timestamps for Codex session-list sources."""

    SOURCE_ACTIVE = "active"
    SOURCE_ARCHIVED = "archived"

    source = models.CharField(max_length=32)
    last_synced_at = models.DateTimeField(null=True, blank=True, db_index=True)
    is_complete = models.BooleanField(default=False)
    next_cursor = models.CharField(max_length=256, blank=True, default="")
    updated_at = models.DateTimeField(auto_now=True)

    objects = LocalManager["SessionIndexSyncState"]()
    all_hosts = models.Manager["SessionIndexSyncState"]()

    class Meta:
        constraints = [models.UniqueConstraint(fields=["host_id", "source"], name="host_index_source")]

    @override
    def __str__(self) -> str:
        return f"SessionIndexSyncState(source={self.source})"


class SessionPullRequest(HostOwned):
    """Durable PR state registered by a visible session's watch tool."""

    WATCH_OWNER_INSTANCE_STATE_KEY: ClassVar[str] = "watch_owner_instance_id"
    SUPERSEDED_BY_INSTANCE_STATE_KEY: ClassVar[str] = "superseded_by_instance_id"

    thread_id = models.CharField(max_length=128, unique=True)
    cwd = models.CharField(max_length=4096)
    state = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = LocalManager["SessionPullRequest"]()
    all_hosts = models.Manager["SessionPullRequest"]()

    class Meta:
        indexes = [
            models.Index(fields=["cwd"], name="main_watch_cwd_idx"),
            models.Index(fields=["updated_at"], name="main_watch_updated_idx"),
        ]

    @override
    def __str__(self) -> str:
        return f"SessionPullRequest(thread_id={self.thread_id})"

    @property
    def is_current(self) -> bool:
        superseded_by = self.state.get(self.SUPERSEDED_BY_INSTANCE_STATE_KEY)
        return not (
            isinstance(superseded_by, int)
            and not isinstance(superseded_by, bool)
            and superseded_by > 0
        )


class RefreshThrottle(models.Model):
    """Central debounce ledger: the last time any path pinged an external resource.

    Backs ``hitch.main.runtime.rate_limit``. Keys are opaque strings naming "the same
    thing" -- a GitHub PR (its URL) or the Codex account rate-limit endpoint --
    so the floor on how often that resource is hit is shared across web renders,
    both background schedulers, and detached worker subprocesses. Module-level
    in-memory caches cannot coordinate across processes; this table can.
    """

    key = models.CharField(max_length=255, unique=True)
    attempted_at = models.DateTimeField(db_index=True)
    pr_observation = models.JSONField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    @override
    def __str__(self) -> str:
        return f"RefreshThrottle(key={self.key})"


class CodexInstance(HostOwned):
    """One row per spawned Codex worker subprocess.

    A worker is detached from the Django parent so it survives a server
    restart. We identify a worker by ``pid`` plus ``started_at`` — PIDs alone
    are recycled, but the pair is effectively unique on the host for the
    lifetime of the worker.
    """

    STATUS_STARTING = "starting"
    STATUS_RUNNING = "running"
    STATUS_COMPLETED = "completed"
    STATUS_FAILED = "failed"

    STATUS_CHOICES = (
        (STATUS_STARTING, "starting"),
        (STATUS_RUNNING, "running"),
        (STATUS_COMPLETED, "completed"),
        (STATUS_FAILED, "failed"),
    )
    CODEX_ERROR_SERVER_OVERLOADED: ClassVar[str] = "serverOverloaded"
    # Single source of truth for "this worker is live": a worker is active while
    # STARTING or RUNNING and terminal once COMPLETED or FAILED. Every "is this
    # instance active?" check (queryset filters and ``is_active``) reads this so
    # the definition can never drift between callers.
    ACTIVE_STATUSES: ClassVar[tuple[str, ...]] = (STATUS_STARTING, STATUS_RUNNING)
    APPROVAL_MODE_PROMPT_USER = "prompt_user"
    APPROVAL_MODE_APPROVE_ALL = "approve_all"
    LIVE_EDITABLE_APPROVAL_MODES: ClassVar[frozenset[str]] = frozenset(
        {APPROVAL_MODE_PROMPT_USER, APPROVAL_MODE_APPROVE_ALL}
    )

    pid = models.IntegerField()
    systemd_scope_unit = models.CharField(max_length=128, blank=True, default="")
    thread_id = models.CharField(max_length=128, db_index=True)
    cwd = models.CharField(max_length=4096)
    # Stored on the row instead of passed as a CLI argument so prompts
    # beginning with a dash can't be reinterpreted as argparse options and
    # so a worker can be re-spawned from this row alone if needed.
    prompt = models.TextField(blank=True, default="")
    input_image_paths = models.JSONField(default=list, blank=True)
    input_attachment_paths = models.JSONField(default=list, blank=True)
    input_attachment_cleanup_requested = models.BooleanField(default=False)
    # Thread-scoped developer instructions from the settings dialog. Each
    # detached worker re-supplies them on resume so the turn does not rely on
    # app-server in-memory state from the request process that created the
    # thread.
    developer_instructions = models.TextField(blank=True, default="")
    # A string snapshot, or null for turns predating separate Hitch guidance.
    hitch_extra_instructions = models.JSONField(blank=True, null=True, default=None)
    enable_memories = models.BooleanField(default=False)
    model = models.CharField(max_length=256, blank=True, default="")
    reasoning_effort = models.CharField(max_length=32, blank=True, default="")
    sandbox_policy = models.CharField(max_length=32, blank=True, default="")
    approval_mode = models.CharField(max_length=32, blank=True, default="")
    # True only for turns launched through the browser approval handler.
    approval_mode_live_editable = models.BooleanField(default=False)
    web_search_mode = models.CharField(max_length=16, blank=True, default="")
    plan_mode = models.BooleanField(default=False)
    events_path = models.CharField(max_length=4096)
    status = models.CharField(max_length=32, choices=STATUS_CHOICES, default=STATUS_STARTING)
    started_at = models.DateTimeField(auto_now_add=True)
    ended_at = models.DateTimeField(null=True, blank=True)
    # Set the first time a Stop click delivers SIGTERM to the worker so a
    # second click on the still-active row knows to escalate from "polite
    # SDK interrupt" to SIGKILL. Null means no Stop has been issued yet.
    interrupt_requested_at = models.DateTimeField(null=True, blank=True)
    error = models.TextField(blank=True, default="")
    pane_events = models.JSONField(default=dict, blank=True)
    # Preserve the SDK's machine-readable terminal error alongside the message
    # rendered to users. Depending on the Codex error variant this is either a
    # string discriminator or an object with structured details.
    codex_error_info = models.JSONField(default=None, blank=True, null=True)
    agent_kind = models.CharField(max_length=64, blank=True, default="")
    user_message_index = models.PositiveIntegerField(null=True, blank=True, db_index=True)

    objects = LocalManager["CodexInstance"]()
    all_hosts = models.Manager["CodexInstance"]()

    class Meta:
        indexes = [
            models.Index(fields=["thread_id", "-started_at"]),
            models.Index(fields=["status"]),
        ]

    @override
    def __str__(self) -> str:
        return f"CodexInstance(pid={self.pid}, thread_id={self.thread_id}, status={self.status})"

    @property
    def is_active(self) -> bool:
        """Whether this worker is still live (STARTING or RUNNING)."""
        return self.status in CodexInstance.ACTIVE_STATUSES


class ApprovalRequest(models.Model):
    """Interactive approvals and automatic MCP tool decision audit records.

    The worker subprocess receives the JSON-RPC request on its SDK reader
    thread, creates this row in the ``pending`` state, and then blocks
    polling the row until the Django view records a decision via
    ``POST /approval/<id>/``. Storing the request in the database (rather
    than in the worker's memory) is what makes the cross-process race
    safe: the SSE stream surfaces the row id to the browser, the user
    POSTs a decision, and the worker's polling loop wakes up and answers
    the SDK call with the recorded value.

    ``decision`` carries the app-server wire string — ``accept`` /
    ``decline`` / ``cancel`` — rather than a UI label, so the worker can
    splat it straight into the JSON-RPC reply without an extra lookup.
    """

    DECISION_PENDING = ""
    DECISION_ACCEPT = "accept"
    DECISION_DECLINE = "decline"
    DECISION_CANCEL = "cancel"
    # Backwards-compatible names for call sites that still talk in UI-ish terms.
    DECISION_APPROVED = DECISION_ACCEPT
    DECISION_DENIED = DECISION_DECLINE
    DECISION_ABORT = DECISION_CANCEL
    LEGACY_DECISION_ALIASES: ClassVar[dict[str, str]] = {
        "approved": DECISION_ACCEPT,
        "denied": DECISION_DECLINE,
        "abort": DECISION_CANCEL,
    }

    DECISION_CHOICES = (
        (DECISION_PENDING, "pending"),
        (DECISION_ACCEPT, "accept"),
        (DECISION_DECLINE, "decline"),
        (DECISION_CANCEL, "cancel"),
    )

    instance = models.ForeignKey(
        CodexInstance, on_delete=models.CASCADE, related_name="approvals"
    )
    # The full JSON-RPC method name (``item/commandExecution/requestApproval``
    # or ``item/fileChange/requestApproval``) — kept as the raw wire string
    # so a future SDK extension that adds a third approval kind doesn't have
    # to teach us a new enum, just opt in by name.
    method = models.CharField(max_length=128)
    params = models.JSONField(default=dict, blank=True)
    decision = models.CharField(
        max_length=32, choices=DECISION_CHOICES, default=DECISION_PENDING, blank=True
    )
    # Exact JSON-RPC decision value to return when the selected option is
    # structured, such as acceptWithExecpolicyAmendment.
    decision_payload = models.JSONField(default=None, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["instance", "-created_at"]),
        ]

    @override
    def __str__(self) -> str:
        decision = self.decision or "pending"
        return (
            f"ApprovalRequest(pk={self.pk}, instance={self.instance_id}, "
            f"method={self.method}, decision={decision})"
        )

    @classmethod
    def normalize_decision(cls, decision: str) -> str:
        return cls.LEGACY_DECISION_ALIASES.get(decision, decision)


class UserInputRequest(models.Model):
    """One row per app-server ``request_user_input`` prompt.

    Each blocking or nonblocking request keeps its own browser response. The
    worker waits outside the SDK reader so progress and other questions remain
    available. Codex determines whether generation waits for the answer.
    """

    instance = models.ForeignKey(
        CodexInstance, on_delete=models.CASCADE, related_name="input_requests"
    )
    method = models.CharField(max_length=128)
    params = models.JSONField(default=dict, blank=True)
    response = models.JSONField(default=None, blank=True, null=True)
    created_at = models.DateTimeField(auto_now_add=True)
    responded_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        indexes = [
            models.Index(fields=["instance", "-created_at"]),
        ]

    @override
    def __str__(self) -> str:
        state = "answered" if self.response is not None else "pending"
        return (
            f"UserInputRequest(pk={self.pk}, instance={self.instance_id}, "
            f"method={self.method}, state={state})"
        )


class ArchivedSessionTokenUsage(models.Model):
    """Cached token usage for archived Codex sessions."""

    thread_id = models.CharField(max_length=128, unique=True)
    rollout_path = models.CharField(max_length=4096, blank=True, default="")
    rollout_mtime_ns = models.PositiveBigIntegerField(default=0)
    input_tokens = models.PositiveBigIntegerField(default=0)
    cached_input_tokens = models.PositiveBigIntegerField(default=0)
    output_tokens = models.PositiveBigIntegerField(default=0)
    total_tokens = models.PositiveBigIntegerField(default=0)
    context_tokens = models.PositiveBigIntegerField(default=0)
    model_context_window = models.PositiveBigIntegerField(default=0)
    daily_usage = models.JSONField(default=dict, blank=True)
    # Version of the rollout-parsing logic that produced these counts. Rows
    # whose version is below the current one are recomputed even when the
    # rollout file is byte-for-byte unchanged, so a counting-logic fix reaches
    # immutable archived sessions. Legacy rows default to 0.
    usage_logic_version = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    @override
    def __str__(self) -> str:
        return (
            f"ArchivedSessionTokenUsage(thread_id={self.thread_id}, "
            f"total_tokens={self.total_tokens})"
        )


class UserSettings(models.Model):
    """Per-account mirror of the settings that guests keep in signed cookies."""

    DEFAULT_REASONING_EFFORT = "high"

    user = models.OneToOneField(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="hitch_settings"
    )
    model = models.CharField(max_length=256, blank=True, default="")
    reasoning_effort = models.CharField(
        max_length=32, blank=True, default=DEFAULT_REASONING_EFFORT
    )
    sandbox_policy = models.CharField(max_length=32, blank=True, default="")
    approval_mode = models.CharField(max_length=32, blank=True, default="auto_review")
    extra_system_prompt = models.TextField(blank=True, default="")
    # Null uses the built-in defaults; an empty string explicitly disables them.
    hitch_extra_instructions = models.JSONField(blank=True, null=True, default=None)
    use_worktrees = models.BooleanField(default=False)
    auto_pr_enabled = models.BooleanField(default=False)
    web_search_mode = models.CharField(max_length=16, blank=True, default="")
    show_archived_sessions = models.BooleanField(default=False)
    last_selected_repo = models.CharField(max_length=4096, blank=True, default="")
    selected_project = models.ForeignKey(
        Project,
        null=True,
        blank=True,
        on_delete=models.SET_NULL,
        related_name="selected_by_settings",
    )
    visible_session_project_ids = models.JSONField(null=True, blank=True, default=None)
    show_no_project_sessions = models.BooleanField(default=True)
    enable_memories = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    @override
    def __str__(self) -> str:
        return f"UserSettings(user={self.user_id})"


class GlobalSettings(models.Model):
    """Server-wide settings that background workers need without a request."""

    SINGLETON_PK: ClassVar[int] = 1

    disk_usage_max_percent = models.FloatField(null=True, blank=True)
    worker_memory_max = models.CharField(max_length=8, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    @override
    def __str__(self) -> str:
        return "GlobalSettings"


class SwarmParticipant(NamedTuple):
    thread_id: str
    name: str


class SwarmBoard(models.Model):
    project = models.ForeignKey(Project, on_delete=models.CASCADE)
    name = models.CharField(max_length=410)
    archived = models.BooleanField(default=False)
    # A DM is a private board keyed by the ordered pair of session IDs.
    first = models.ForeignKey(SessionMetadata, null=True, on_delete=models.CASCADE, related_name="+")
    second = models.ForeignKey(SessionMetadata, null=True, on_delete=models.CASCADE, related_name="+")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["project", "first", "second"], name="swarm_dm_pair"),
            models.CheckConstraint(
                condition=(
                    models.Q(first__isnull=True, second__isnull=True)
                    | models.Q(first__isnull=False, second__isnull=False, first__lt=models.F("second"))
                ),
                name="swarm_board_or_pair",
            ),
            models.UniqueConstraint(
                fields=["project", "name"], condition=models.Q(first__isnull=True, archived=False),
                name="swarm_active_board_name",
            ),
        ]

    @override
    def __str__(self) -> str:
        return self.display_name

    @property
    def can_archive_from_page(self) -> bool:
        if self.archived:
            return False
        if self.first and self.second:
            return self.first.codex_archived and self.second.codex_archived
        return not (
            self.messages.filter(sender__codex_archived=False).exists()
            or self.subscriptions.filter(recipient__codex_archived=False).exists()
        )

    def archive(self) -> None:
        self.subscriptions.all().delete()
        self.archived = True
        self.save(update_fields=["archived"])

    @classmethod
    def with_participants(cls) -> models.QuerySet[SwarmBoard]:
        # The pair is sorted for uniqueness, but the first message determines display order.
        opening = SwarmMessage.objects.filter(board_id=models.OuterRef("pk")).order_by("pk")
        return cls.objects.select_related("first", "second").only(
            "project", "name", "archived",
            "first__codex_archived", "second__codex_archived",
            "first__project", "first__thread_id", "first__codex_name", "first__codex_display_title",
            "second__project", "second__thread_id", "second__codex_name", "second__codex_display_title",
        ).annotate(
            opening_sender_id=models.Subquery(opening.values("sender_id")[:1]),
        )

    @cached_property
    def opening_sender_id(self) -> int | None:
        return self.messages.order_by("pk").values_list("sender_id", flat=True).first()

    @property
    def participants(self) -> tuple[SwarmParticipant, ...]:
        if not self.first or not self.second:
            return ()
        pair = (self.second, self.first) if self.opening_sender_id == self.second_id else (self.first, self.second)
        return tuple(
            SwarmParticipant(row.thread_id, row.display_name if row.project_id == self.project_id else row.thread_id)
            for row in pair
        )

    @property
    def display_name(self) -> str:
        return " to ".join(person.name for person in self.participants) or self.name


class SwarmMessage(models.Model):
    board = models.ForeignKey(SwarmBoard, on_delete=models.CASCADE, related_name="messages")
    sender = models.ForeignKey(SessionMetadata, on_delete=models.CASCADE, related_name="+")
    sender_name = models.CharField(max_length=200)
    body = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    recipient = models.ForeignKey(SessionMetadata, null=True, on_delete=models.CASCADE, related_name="+")
    delivered_at = models.DateTimeField(null=True)
    steer_instance = models.ForeignKey(CodexInstance, null=True, on_delete=models.SET_NULL, related_name="+")

    class Meta:
        indexes = [
            models.Index(fields=["recipient", "id"], condition=models.Q(
                recipient__isnull=False, delivered_at__isnull=True,
            ), name="swarm_pending_dm"),
        ]

    @override
    def __str__(self) -> str:
        return f"SwarmMessage(board={self.board_id}, sender={self.sender_id})"

    @property
    def display_sender(self) -> str:
        if self.sender.project_id != self.board.project_id:
            return self.sender_name
        return self.sender.display_name


class SwarmSubscription(models.Model):
    board = models.ForeignKey(SwarmBoard, on_delete=models.CASCADE, related_name="subscriptions")
    recipient = models.ForeignKey(SessionMetadata, on_delete=models.CASCADE, related_name="+")
    after_id = models.PositiveBigIntegerField()
    latest_id = models.PositiveBigIntegerField(default=0)
    # Freeze the batch while waiting for a worker acknowledgement. Later posts stay pending.
    steer_through_id = models.PositiveBigIntegerField(null=True)
    steer_instance = models.ForeignKey(CodexInstance, null=True, on_delete=models.SET_NULL, related_name="+")

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["board", "recipient"], name="swarm_board_subscriber"),
        ]

    @override
    def __str__(self) -> str:
        return f"SwarmSubscription(board={self.board_id}, recipient={self.recipient_id})"
