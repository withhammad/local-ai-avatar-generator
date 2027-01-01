"""The local service, asked the way the screens ask it. No training runs here."""
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("SECOND_TAKE_DATA", tempfile.mkdtemp(prefix="second-take-test-"))

from fastapi.testclient import TestClient

from second_take import api
from tests.test_engine import film

HOME = {"headers": {"host": "localhost:4310"}}


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = TestClient(api.app, base_url="http://localhost:4310")
        cls.web.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.web.__exit__(None, None, None)

    def new(self, **change):
        return self.web.post("/api/avatars", json={"name": "Alex", "consent": {"who": "me", "person": "Alex Example", "agreed": True} | change})

    def test_consent_is_needed(self):
        self.assertGreaterEqual(self.new(agreed=False).status_code, 400)

    def test_other_sites_are_refused(self):
        self.assertEqual(self.web.get("/api/state", headers={"host": "example.com"}).status_code, 403)
        self.assertEqual(self.web.get("/api/state", headers={"origin": "https://example.com"}).status_code, 403)

    def test_paths_cannot_leave_the_folder(self):
        for path in ("/..%2f..%2fconfig.toml", "/%2e%2e/%2e%2e/pyproject.toml"):
            self.assertEqual(self.web.get(path).status_code, 404)

    def test_a_film_without_a_face_is_refused_in_words(self):
        from second_take import models
        if not models.BY_ID["face"].ready():
            self.skipTest("the face model is not here")
        avatar = self.new().json()
        key, look = avatar["id"], avatar["looks"][0]["id"]
        with tempfile.TemporaryDirectory() as folder, film(Path(folder) / "a.mp4", 6).open("rb") as handle:
            clip = self.web.post(f"/api/avatars/{key}/clips", data={"role": "video", "look": look}, files={"file": ("holiday.mp4", handle)}).json()
        for _ in range(600):
            found = [c for c in self.web.get(f"/api/avatars/{key}").json()["looks"][0]["clips"] if c["id"] == clip["id"]][0]
            if found["report"]:
                break
            time.sleep(0.1)
        self.assertIn("face", " ".join(found["report"]["errors"]).lower())
        self.assertGreaterEqual(self.web.post(f"/api/looks/{look}/train", json={"quality": "quick"}).status_code, 400)
        self.assertEqual(self.web.delete(f"/api/avatars/{key}").status_code, 200)
        self.assertEqual(self.web.get(f"/api/avatars/{key}").status_code, 404)

    def test_no_video_without_training(self):
        avatar = self.new().json()
        answer = self.web.post("/api/videos", json={"avatar": avatar["id"], "look": avatar["looks"][0]["id"], "script": "Hello there."})
        self.assertEqual(answer.status_code, 409)


if __name__ == "__main__":
    unittest.main()
