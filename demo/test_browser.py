"""Browser acceptance checks against an already-running demo server.

Uses an included reference video as a simulated camera, never a real webcam.
Requires network access for the actual MediaPipe assets and accelerated WebGL.
"""

import os
from pathlib import Path
import sys
import unittest

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
URL = os.environ.get("SGSL_DEMO_URL", "http://127.0.0.1:8000")


class BrowserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.playwright = sync_playwright().start()
        # Chromium's default headless SwiftShader is too slow for this real-time
        # vision graph. Use the Mac's actual GPU; other systems use their default.
        args = ["--use-angle=metal"] if sys.platform == "darwin" else []
        cls.browser = cls.playwright.chromium.launch(args=args)

    @classmethod
    def tearDownClass(cls):
        cls.browser.close()
        cls.playwright.stop()

    def setUp(self):
        self.page = self.browser.new_page(viewport={"width": 1440, "height": 1000})
        self.errors = []
        self.page.on("pageerror", lambda error: self.errors.append(str(error)))

    def tearDown(self):
        self.page.close()
        self.assertEqual(self.errors, [])

    def test_layout_and_landmark_contract(self):
        page = self.page
        page.goto(URL)
        page.get_by_text("35-sign baseline ready").wait_for()
        self.assertEqual(page.locator(".sign-chip").count(), 35)
        self.assertTrue(page.locator("#start").is_enabled())
        for width in (390, 768, 1440):
            page.set_viewport_size({"width": width, "height": 900})
            self.assertFalse(page.evaluate("document.documentElement.scrollWidth > innerWidth"))
        packed = page.evaluate("""async () => {
          const {packLandmarks} = await import('/static/landmarks.js');
          return packLandmarks({
            poseLandmarks: [{x: .2, y: .3, z: -.1, visibility: .7}],
            leftHandLandmarks: [{x: .25, y: .4, z: .01}],
            rightHandLandmarks: [{x: .75, y: .5, z: -.02}],
            faceLandmarks: [{x: .9, y: .9, z: .9}],
          });
        }""")
        self.assertEqual(len(packed), 75)
        self.assertEqual(packed[0], [.2, .3, -.1, .7])
        self.assertEqual(packed[33], [.25, .4, .01, 1])
        self.assertEqual(packed[54], [.75, .5, -.02, 1])
        self.assertEqual(packed[74], [0, 0, 0, 0])

    def test_real_tracker_live_capture_and_stop(self):
        page = self.page
        clip = ROOT / "baseline/asl_to_signbank_module_v3/notebook_media/apple__sgsl_target__apple.mp4"
        page.route("**/fixture.mp4", lambda route: route.fulfill(path=str(clip), content_type="video/mp4"))
        page.add_init_script("""navigator.mediaDevices.getUserMedia = async () => {
          const video = document.createElement('video');
          video.src = '/fixture.mp4'; video.muted = true; video.loop = true;
          video.playsInline = true; video.style.display = 'none';
          document.body.append(video); await video.play();
          const stream = video.captureStream(); window.testCameraStream = stream;
          return stream;
        };""")
        requests = []
        page.on("request", lambda request: requests.append(request.post_data_json)
                if request.url.endswith("/api/predict") else None)
        page.goto(URL)
        page.locator("#start").click()
        page.wait_for_function("document.querySelectorAll('.score-row').length === 3", timeout=60000)
        self.assertIn("Tracked", page.locator("#track-face").inner_text())
        self.assertIn("Tracked", page.locator("#track-body").inner_text())
        self.assertIn("Tracked", page.locator("#track-right").inner_text())
        self.assertTrue(requests)
        self.assertEqual(set(requests[0]), {"frames"})
        self.assertEqual(len(requests[0]["frames"][0]), 75)
        page.locator("#show-face").uncheck()
        page.locator("#show-hands").uncheck()
        page.locator("#capture").click()
        self.assertFalse(page.locator("#live").is_checked())
        page.wait_for_function("document.getElementById('inference-info').textContent.startsWith('Captured sign')", timeout=15000)
        self.assertEqual(page.locator(".score-row").count(), 3)
        page.locator("#stop").click()
        self.assertEqual(page.locator("#camera-status").inner_text(), "Camera off")
        self.assertEqual(page.locator(".score-row").count(), 0)
        self.assertTrue(page.evaluate("testCameraStream.getTracks().every(track => track.readyState === 'ended')"))
        # Restart must reset the detector and not reuse the previous sign window.
        page.locator("#live").check()
        page.locator("#start").click()
        page.wait_for_function("document.querySelectorAll('.score-row').length === 3", timeout=30000)
        page.evaluate("""() => {
          Object.defineProperty(document, 'hidden', {get: () => true, configurable: true});
          document.dispatchEvent(new Event('visibilitychange'));
        }""")
        self.assertEqual(page.locator("#camera-status").inner_text(), "Camera off")
        self.assertIn("tab was hidden", page.locator("#notice").inner_text())

    def test_camera_denial_and_model_failure(self):
        page = self.page
        page.add_init_script("""
          window.Holistic = class {
            setOptions() {} onResults() {} async initialize() {} async close() {}
          };
          navigator.mediaDevices.getUserMedia = async () => {
            throw new DOMException('Denied for test', 'NotAllowedError');
          };
        """)
        page.goto(URL)
        page.locator("#start").click()
        page.get_by_text("Camera permission was denied.", exact=False).wait_for()
        self.assertTrue(page.locator("#start").is_enabled())
        self.assertTrue(page.locator("#stop").is_disabled())
        page.route("**/api/model", lambda route: route.fulfill(status=503, body="unavailable"))
        page.reload()
        page.get_by_text("Baseline unavailable", exact=True).wait_for()
        self.assertTrue(page.locator("#start").is_disabled())


if __name__ == "__main__":
    unittest.main()
