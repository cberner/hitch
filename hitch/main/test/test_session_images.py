import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from django.http import FileResponse
from django.test import TestCase
from django.urls import reverse

from hitch.main.management.commands.codex_worker import _serialize_event
from hitch.main.models import CodexInstance, SessionMetadata
from hitch.main.sessions.session_images import render_shared_images
from hitch.main.test.support import _rollout_line
from hitch.main.test.views_helpers import _GIF_BYTES, _JPEG_BYTES, _PNG_BYTES, _WEBP_BYTES, _make_rollout


class SessionImageTests(TestCase):
    @patch("hitch.main.caches._start_models_refresh_thread")
    def test_live_and_saved_images_survive_checkout_removal(self, _refresh: MagicMock) -> None:
        with TemporaryDirectory() as home, self.settings(HITCH_HOME_DIR=Path(home)):
            with TemporaryDirectory() as cwd:
                image = Path(cwd) / "first shot.png"
                image.write_bytes(_PNG_BYTES)
                instance = CodexInstance(thread_id="demo", cwd=cwd)
                text = f'![Mobile "view" <script>](<{image}>)'
                item = {"type": "agentMessage", "text": text, "id": "item", "phase": "commentary"}
                payload = {"threadId": "demo", "item": item}
                event = json.loads(_serialize_event("item/completed", payload, instance=instance))
                html = event["imageHtml"]
                self.assertIn('alt="Mobile &quot;view&quot; &lt;script&gt;"', html)
                url, = re.findall(r'src="([^"]+)"', html)
                self.assertIn(f'href="{url}"', html)
                self.assertNotIn(cwd, html)
                for method in ("item/started", "item/agentMessage/delta"):
                    self.assertNotIn("imageHtml", json.loads(_serialize_event(method, payload, instance=instance)))

            response = self.client.get(url)
            self.assertEqual(response["Content-Type"], "image/png")
            self.assertEqual(response["X-Content-Type-Options"], "nosniff")
            assert isinstance(response, FileResponse)
            self.assertEqual(b"".join(response), _PNG_BYTES)
            self.assertEqual(self.client.get(url.replace("/demo/", "/other/")).status_code, 404)
            path = _make_rollout(self, [
                _rollout_line("event_msg", {"type": "user_message", "message": text}),
                _rollout_line("event_msg", {"type": "item_completed", "item": {
                    "type": "AgentMessage", "id": "item", "phase": "commentary",
                    "content": [{"type": "Text", "text": text}],
                }}),
            ])
            SessionMetadata.objects.create(thread_id="demo", cwd=cwd, codex_path=str(path))
            for route, params in (("session", {}), ("session_history", {"before": path.stat().st_size})):
                page = self.client.get(reverse(route, args=["demo"]), params)
                self.assertContains(page, html, count=1)

    def test_temporary_screenshots_belong_to_one_thread_and_message(self) -> None:
        with (
            TemporaryDirectory(prefix="hitch-", dir="/tmp") as tmp,
            TemporaryDirectory() as home,
            self.settings(HITCH_HOME_DIR=Path(home)),
        ):
            session = Path(tmp).name.removeprefix("hitch-")
            path = Path(tmp) / "view.png"
            text = f"![Preview]({path})"
            path.write_bytes(_PNG_BYTES)
            self.assertIsNone(render_shared_images(text, "other", "a", capture_cwd=home))
            first = render_shared_images(text, session, "a", capture_cwd=home)
            path.write_bytes(_JPEG_BYTES)
            second = render_shared_images(text, session, "b", capture_cwd=home)
            self.assertTrue(first and second)
            self.assertNotEqual(first, second)
            self.assertEqual(first, render_shared_images(text, session, "a"))

    def test_shared_files_are_bounded_and_local(self) -> None:
        with TemporaryDirectory() as home, self.settings(HITCH_HOME_DIR=Path(home)):
            root = Path(home) / "repo"
            root.mkdir()
            outside = Path(home) / "outside.png"
            outside.write_bytes(_PNG_BYTES)
            (root / "link.png").symlink_to(outside)
            (root / "alias").symlink_to(Path(home))
            (root / "invalid.png").write_bytes(b"<svg onload='evil()'>")
            (root / "large.png").write_bytes(_PNG_BYTES)
            with (root / "large.png").open("ab") as large:
                large.truncate(21 * 1024 * 1024)
            for src in (outside, "../outside.png", "alias/outside.png", "link.png", "invalid.png", "large.png",
                        "missing.png", "https://example.org/pixel.png", "//example.org/a.png", "data:image/png,foo"):
                with self.subTest(src=src):
                    self.assertIsNone(render_shared_images(f"![x]({src})", "demo", "id", capture_cwd=str(root)))
            for i, data in enumerate((_GIF_BYTES, _JPEG_BYTES, _WEBP_BYTES, _PNG_BYTES, _PNG_BYTES)):
                (root / f"{i}.png").write_bytes(data)
            text = " ".join(f"![image {i}]({i}.png)" for i in range(5))
            self.assertIsNone(render_shared_images(f"`{text}`", "demo", "id", capture_cwd=str(root)))
            text += " ![track](https://test.co/a.png)"
            html = render_shared_images(text, "demo", "id", capture_cwd=str(root))
            assert html
            self.assertEqual(html.count("<img "), 5)
            self.assertIn('alt="image 4"', html)
            self.assertEqual(html, render_shared_images(text, "demo", "id"))
            self.assertNotIn('src="https:', html)
            self.assertIn('href="https://test.co/a.png"', html)
            self.assertIsNone(render_shared_images(text, "demo", "other"))

    def test_gallery_limits_count_distinct_sources_and_reuse_snapshots(self) -> None:
        with TemporaryDirectory() as home, self.settings(HITCH_HOME_DIR=Path(home)):
            for i in range(17):
                (Path(home) / f"{i}.png").write_bytes(_PNG_BYTES)
            text = " ".join(f"![image {i}]({i}.png)" for i in range(17)) + " ![again](0.png)"
            html = render_shared_images(text, "demo", "id", capture_cwd=home)
            assert html
            self.assertEqual(html.count("<img "), 17)
            self.assertNotIn('alt="image 16"', html)
            self.assertEqual(html, render_shared_images(text, "demo", "id"))

    @patch("hitch.main.sessions.session_images._MAX_SHARED_IMAGE_BYTES_TOTAL", 2 * len(_PNG_BYTES))
    def test_gallery_byte_budget_includes_existing_snapshots(self) -> None:
        with TemporaryDirectory() as home, self.settings(HITCH_HOME_DIR=Path(home)):
            for name in ("a", "b", "c"):
                (Path(home) / f"{name}.png").write_bytes(_PNG_BYTES)
            (Path(home) / "large.png").write_bytes(_PNG_BYTES + b"x")
            text = "![a](a.png) ![again](a.png) ![large](large.png) ![b](b.png) ![c](c.png)"
            html = render_shared_images(text, "demo", "id", capture_cwd=home)
            assert html
            self.assertEqual(re.findall(r'alt="([^"]+)"', html), ["a", "again", "b"])
            self.assertEqual(html, render_shared_images(text, "demo", "id", capture_cwd=home))
            self.assertEqual(html, render_shared_images(text, "demo", "id"))
