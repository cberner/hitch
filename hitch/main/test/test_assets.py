from unittest.mock import patch

from django.template.loader import render_to_string
from django.test import SimpleTestCase
from django.urls import reverse


class SessionAssetTests(SimpleTestCase):
    def test_assets_revalidate_current_contents_including_shared_snippets(self) -> None:
        for name, content_type, included in (
            ("session.css", "text/css", "--text-muted"),
            ("session.js", "text/javascript", "applySupportedEffortFilter"),
        ):
            with self.subTest(asset=name):
                url = reverse("session_asset", args=[name])
                first = self.client.get(url)
                self.assertContains(first, included)
                self.assertNotContains(first, "<script>")
                self.assertNotContains(first, "{%")
                self.assertNotContains(first, "{{")
                self.assertTrue(first["Content-Type"].startswith(content_type))
                self.assertEqual(first["Cache-Control"], "no-cache")
                unchanged = self.client.get(url, HTTP_IF_NONE_MATCH="W/" + first["ETag"])
                self.assertEqual(unchanged.status_code, 304)
                self.assertEqual(unchanged.content, b"")
                self.assertEqual(unchanged["Cache-Control"], "no-cache")
                self.assertEqual(unchanged["ETag"], first["ETag"])
                with patch("hitch.main.views.assets.render_to_string", return_value="/* Updated shared snippet */"):
                    changed = self.client.get(url, HTTP_IF_NONE_MATCH=first["ETag"])
                self.assertContains(changed, "Updated shared snippet")
                self.assertNotEqual(changed["ETag"], first["ETag"])
                self.assertEqual(self.client.head(url).status_code, 200)
                self.assertEqual(self.client.post(url).status_code, 405)
        self.assertEqual(self.client.get(reverse("session_asset", args=["unknown.js"])).status_code, 404)

    def test_jump_to_latest_during_earlier_page_load(self) -> None:
        from playwright.sync_api import Error as PlaywrightError
        from playwright.sync_api import sync_playwright

        script = self.client.get(reverse("session_asset", args=["session.js"])).content.decode()
        styles = self.client.get(reverse("session_asset", args=["session.css"])).content.decode()
        with sync_playwright() as playwright:
            try:
                browser = playwright.chromium.launch(headless=True)
            except PlaywrightError as exc:
                self.skipTest(f"playwright browser unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
                page.set_default_timeout(3000)
                page.set_content("""
                    <!doctype html>
                    <html class="js">
                    <meta name="viewport" content="width=device-width, initial-scale=1">
                    <script>
                        window.hitch = {};
                        window.EventSource = class { addEventListener() {} };
                        window.fetch = () => new Promise(resolve => {
                            window.finishHistory = () => resolve({ok: true, text: () =>
                                '<div data-history-page><p style="height: 500px">Older</p></div>'});
                        });
                    </script>
                    <header class="topbar"><div class="topbar-inner"><!-- nav --></div></header>
                    <main data-session-main data-stream-url="/events">
                        <aside class="task-plan">Current task</aside>
                        <span data-live-status></span>
                        <button data-history-loader data-next-url="/earlier">Earlier</button>
                        <div style="height: 3000px">Recent</div>
                        <div data-live-root></div>
                    </main>
                    <button style="position: fixed; bottom: 10px" data-jump-latest hidden>Latest</button>
                """.replace("<!-- nav -->", render_to_string("_primary_nav.html")))
                page.add_style_tag(content=styles)
                topbar = page.locator(".topbar")
                header_bottom = topbar.evaluate("el => el.getBoundingClientRect().bottom")
                self.assertGreaterEqual(
                    page.locator("main").evaluate("el => el.getBoundingClientRect().top"), header_bottom
                )
                page.add_script_tag(content=script)
                bottom = """() => {
                    const main = document.querySelector("main");
                    return main.scrollTop > 0 && main.scrollTop + main.clientHeight >= main.scrollHeight - 1;
                }"""
                page.wait_for_function(bottom)
                self.assertEqual(page.evaluate("window.scrollY"), 0)
                self.assertTrue(page.evaluate("document.scrollingElement.scrollHeight <= window.innerHeight"))
                self.assertGreaterEqual(
                    page.locator(".task-plan").evaluate("el => el.getBoundingClientRect().top"), header_bottom
                )
                # Tap without letting Playwright scroll the menu into view.
                page.touchscreen.tap(32, 28)
                self.assertTrue(page.locator("[data-nav-menu-panel]").is_visible())
                page.touchscreen.tap(32, 28)
                page.set_viewport_size({"width": 390, "height": 700})
                page.wait_for_function(bottom)
                page.locator("main").evaluate("el => el.scrollTo(0, 0)")
                page.wait_for_function("!!window.finishHistory")
                page.get_by_text("Latest").click()
                page.evaluate("window.finishHistory()")
                page.get_by_text("Older").wait_for()
                page.wait_for_function(bottom)
                self.assertTrue(page.locator("[data-jump-latest]").is_hidden())
                self.assertEqual(page.evaluate("window.scrollY"), 0)
                self.assertEqual(topbar.evaluate("el => el.getBoundingClientRect().top"), 0)
                page.touchscreen.tap(32, 28)
                self.assertTrue(page.locator("[data-nav-menu-panel]").is_visible())
            finally:
                browser.close()
