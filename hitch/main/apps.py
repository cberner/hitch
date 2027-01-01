from typing import Any, override

from django.apps import AppConfig
from django.conf import settings
from django.db.models.signals import pre_migrate

from hitch.main import checkouts


def _pin_migration_host(**kwargs: Any) -> None:
    checkouts.ensure_worktree_host()


class MainConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "hitch.main"

    @override
    def ready(self) -> None:
        from hitch.main.runtime import server_lifecycle
        from hitch.main.runtime.app_server_pool import start_codex_pool_keepalive
        from hitch.main.runtime.maintenance import (
            start_maintenance_scheduler,
        )

        if not settings.TESTING:
            pre_migrate.connect(_pin_migration_host, sender=self)
            if server_lifecycle.is_single_serving_process(include_wsgi_server_commands=True):
                from hitch.main.context_processors import server_git_hash
                from hitch.main.runtime import mcp_server

                # Pin the running revision before an in-place upgrade can change HEAD.
                server_git_hash()
                checkouts.ensure_worktree_host()
                mcp_server.start()

        # The keepalive self-gates to real server processes (where the shared
        # app-server pool is used), independent of whether the maintenance
        # scheduler is enabled -- a server that runs maintenance elsewhere still
        # needs its request-path pool kept warm.
        start_maintenance_scheduler()
        start_codex_pool_keepalive()
