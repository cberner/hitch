import threading
from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase

from hitch.main.runtime import maintenance, quota_watch, server_lifecycle


class SchedulerHandleTests(SimpleTestCase):
    @patch("hitch.main.runtime.server_lifecycle.threading.Thread")
    def test_failed_thread_start_is_retryable_and_success_starts_once(
        self, mock_thread: MagicMock
    ) -> None:
        handle = server_lifecycle.SchedulerHandle(thread_name="hitch-test")
        target = MagicMock()
        mock_thread.return_value.start.side_effect = [RuntimeError("unavailable"), None]

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            handle.start(target)
        self.assertTrue(handle.start(target))
        self.assertFalse(handle.start(target))
        self.assertEqual(mock_thread.call_count, 2)
        mock_thread.assert_called_with(target=target, name="hitch-test", daemon=True)

    @patch("hitch.main.runtime.server_lifecycle.close_old_connections")
    def test_ticks_clean_up_connections_and_recover_from_errors(
        self, mock_close: MagicMock
    ) -> None:
        handle = server_lifecycle.SchedulerHandle(thread_name="hitch-test")
        tick = MagicMock(side_effect=[RuntimeError("unavailable"), 42])

        with self.assertLogs(server_lifecycle.logger, level="ERROR"):
            self.assertIsNone(handle.run_tick(tick))
        self.assertEqual(mock_close.call_count, 2)
        self.assertEqual(handle.run_tick(tick), 42)
        self.assertEqual(mock_close.call_count, 4)

    @patch("hitch.main.runtime.server_lifecycle.close_old_connections")
    def test_connection_cleanup_failure_does_not_kill_scheduler(self, close: MagicMock) -> None:
        handle = server_lifecycle.SchedulerHandle(thread_name="hitch-test")
        close.side_effect = [RuntimeError("before"), None, None, RuntimeError("after"), None, None]
        tick = MagicMock(return_value=42)
        with self.assertLogs(server_lifecycle.logger, level="ERROR"):
            self.assertIsNone(handle.run_tick(tick))
            tick.assert_not_called()
            self.assertEqual(handle.run_tick(tick), 42)
        self.assertEqual(handle.run_tick(tick), 42)

    def test_maintenance_replaces_exited_quota_thread_once(self) -> None:
        handle = server_lifecycle.SchedulerHandle(thread_name="hitch-test-quota")
        started = threading.Event()
        release = threading.Event()

        def loop() -> None:
            started.set()
            release.wait(5)

        with (
            patch.object(quota_watch, "_scheduler", handle),
            patch.object(quota_watch, "_loop", side_effect=loop) as target,
            patch.object(maintenance, "_maintenance_tick"),
        ):
            for attempt in (1, 2):
                try:
                    maintenance._run_maintenance_scheduler_tick()
                    self.assertTrue(started.wait(2))
                    maintenance._run_maintenance_scheduler_tick()
                    self.assertEqual(target.call_count, attempt)
                finally:
                    release.set()
                    assert handle._thread is not None
                    handle._thread.join(2)
                    self.assertFalse(handle._thread.is_alive())
                started.clear()
                release.clear()
