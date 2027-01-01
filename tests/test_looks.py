"""One person, several looks, and faces or voices that were trained in another folder. Nothing heavy runs here."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("SECOND_TAKE_DATA", tempfile.mkdtemp(prefix="second-take-test-"))

import numpy as np
import soundfile
import torch
from fastapi.testclient import TestClient

from second_take import api, models
from second_take.engine import label, movement, person, plan
from second_take.engine.voice import sound
from tests.test_engine import film


def trained_face(folder: Path, motion: bool = True) -> Path:
    """The files of a trained face, as small as they can be."""
    for name in ("clips", "crops", "audio", "renderer", "cache/landmarks"):
        (folder / name).mkdir(parents=True)
    film(folder / "clips" / "one.mp4", 3)
    np.save(folder / "crops" / "one.npy", np.zeros(3))
    np.savez(folder / "crops" / "one.npz", a=1)
    np.savez(folder / "shape_model.npz", a=1)
    (folder / "manifest.json").write_text(json.dumps({"x": {"file": "one.mp4", "pieces": [{"clip": "one", "start": 0, "length": 90.0}]}}))
    (folder / "holdout.json").write_text('["one"]')
    torch.save({"step": 15000}, folder / "renderer" / "last.pt")
    if motion:
        torch.save({}, folder / "motion_s0.pt")
    return folder


def trained_voice(folder: Path) -> Path:
    time = np.arange(6 * sound.RATE) / sound.RATE
    soundfile.write(folder / "me.wav", 0.3 * np.sin(2 * np.pi * (140 + 20 * np.sin(time)) * time), sound.RATE)
    torch.save({"tfmr.a.A": torch.zeros(1), "tfmr.a.B": torch.zeros(1)}, folder / "me.pt")
    return folder / "me.pt"


def everything(folder: Path) -> dict:
    return {str(f.relative_to(folder)): (f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(folder.rglob("*")) if f.is_file()}


class Looks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.web = TestClient(api.app, base_url="http://localhost:4310")
        cls.web.__enter__()
        cls.home = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.home.name).resolve()
        trained_face(cls.folder / "my-white")
        trained_face(cls.folder / "my-blue", motion=False)
        trained_voice(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.web.__exit__(None, None, None)
        cls.home.cleanup()

    def person(self) -> dict:
        return self.web.post("/api/avatars", json={"name": "Alex", "consent": {"who": "me", "person": "Alex Example", "agreed": True}}).json()

    def test_a_person_starts_with_one_look_and_can_get_more(self):
        avatar = self.person()
        self.assertEqual(len(avatar["looks"]), 1)
        self.assertEqual(self.web.delete(f"/api/looks/{avatar['looks'][0]['id']}").status_code, 409)     # one has to stay
        look = self.web.post(f"/api/avatars/{avatar['id']}/looks", json={"name": "Dark suit"}).json()
        self.assertEqual(look["step"], "videos")
        self.assertEqual([x["name"] for x in self.web.get(f"/api/avatars/{avatar['id']}").json()["looks"]], ["First look", "Dark suit"])
        self.assertEqual(self.web.delete(f"/api/looks/{look['id']}").status_code, 200)

    def test_what_is_in_a_folder(self):
        found = self.web.post("/api/trained/find", json={"folder": str(self.folder)}).json()
        self.assertEqual({f["name"]: f["motion"] for f in found["faces"]}, {"my-white": True, "my-blue": False})
        self.assertEqual([v["name"] for v in found["voices"]], ["me"])
        self.assertEqual(self.web.post("/api/trained/find", json={"folder": "/not/there"}).status_code, 400)

    def test_linked_files_are_used_and_never_changed(self):
        avatar, before = self.person(), everything(self.folder)
        with mock.patch.object(models, "missing", return_value=[]), mock.patch.object(api.runner, "add", return_value={}) as jobs:
            answer = self.web.post(f"/api/avatars/{avatar['id']}/trained", json={
                "faces": [{"folder": str(self.folder / "my-blue"), "name": "Blue", "motion": str(self.folder / "my-white")}], "voice": str(self.folder / "me.pt")})
            self.assertEqual(answer.status_code, 200, answer.text)
            self.assertEqual(jobs.call_count, 1)                                     # it still has to be tried
        got = answer.json()
        self.assertEqual([x["name"] for x in got["looks"]], ["Blue"])                # the empty first look was used
        self.assertEqual(got["looks"][0]["linked"]["steps"], 15000)
        self.assertTrue(got["voice"]["ready"])
        face = person.project_of(avatar["id"], got["looks"][0]["id"])
        self.assertTrue(face.renderer_file.is_symlink())
        self.assertEqual(person.mouth_of(avatar["id"], got["looks"][0]["id"], []).root.name, "mouth")
        self.assertEqual(self.web.delete(f"/api/avatars/{avatar['id']}").status_code, 200)
        self.assertEqual(everything(self.folder), before)                            # deleted from the app, untouched in the folder

    def test_a_voice_that_is_learned_again_never_writes_into_the_linked_one(self):
        from second_take.engine.voice import learn
        with tempfile.TemporaryDirectory() as folder:
            home, before = Path(folder) / "voice", everything(self.folder)
            person.link_voice(str(self.folder / "me.pt"), home, [])
            (home / "ready.json").unlink()
            with mock.patch.object(learn, "_pieces", side_effect=ValueError("far enough")), self.assertRaises(ValueError):
                learn.learn([self.folder / "me.wav"], home, "Alex", "cpu", lambda share: None)
            self.assertFalse((home / "sample.wav").is_symlink() or (home / "voice.pt").is_symlink())
            self.assertEqual(everything(self.folder), before)

    def test_a_new_voice_says_the_name_of_its_person(self):
        from second_take.engine.voice import learn
        greeted = []
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(learn, "_pieces", return_value=[{"seconds": 10}]), \
                mock.patch.object(learn, "_sample"), mock.patch.object(learn, "_greet", side_effect=lambda home, name, device: greeted.append(name)):
            got = learn.learn([self.folder / "me.wav"], Path(folder) / "voice", "Alex", "cpu", lambda share: None)
        self.assertEqual((greeted, got["kind"]), (["Alex"], "copied"))

    def test_a_face_without_mouth_movement_says_what_is_missing(self):
        avatar = self.person()
        with mock.patch.object(models, "missing", return_value=[]):
            answer = self.web.post(f"/api/avatars/{avatar['id']}/trained", json={"faces": [{"folder": str(self.folder / "my-blue"), "name": "Blue"}]})
        self.assertEqual(answer.status_code, 400)
        self.assertIn("mouth movement", answer.json()["detail"].lower())
        self.assertEqual(len(self.web.get(f"/api/avatars/{avatar['id']}").json()["looks"]), 1)


class Pictures(unittest.TestCase):
    def test_full_hd_for_every_shape(self):
        size = lambda w, h: label.full_hd(mock.Mock(width=w, height=h))
        self.assertEqual(size(720, 1280), (1080, 1920))
        self.assertEqual(size(404, 720), (1080, 1920))
        self.assertEqual(size(1280, 720), (1920, 1080))
        self.assertEqual(size(2160, 3840), (2160, 3840))

    def test_4k_is_a_job_of_its_own(self):
        self.assertNotIn("sharpen", [s["id"] for s in plan.video(10, {})])
        self.assertEqual([s["id"] for s in plan.bigger(10)], ["sharpen", "label"])


class Movement(unittest.TestCase):
    """Movement for a voice, chosen from made-up clips in which a hand swings and comes back to the same place."""

    @classmethod
    def setUpClass(cls):
        from second_take.engine.face.project import Project
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        cls.project, entries, random = Project.at(root, root), {}, np.random.default_rng(1)
        for name in ("clips", "study"):
            (root / name).mkdir()
        for c in range(3):
            (root / "clips" / f"c{c}.mp4").touch()
            count, time = 900, np.arange(900) / 25
            loud = np.clip(np.sin(time * (1.1 + 0.2 * c)) + 0.3 * random.normal(size=count), 0.01, None).astype(np.float32)
            swing = (20 + 20 * np.sin(time * 0.9 + c)).clip(12)                       # it rests at 12 for a while and then swings out
            small = np.full((count, 64, 36, 3), 60, np.uint8)
            for i, x in enumerate(swing):
                small[i, 44:52, int(x) - 8:int(x)] = 220
            np.savez(root / "study" / f"c{c}.npz", small=small, pose=np.zeros((count, 8), np.float32), loud=loud, valid=np.ones(count, bool),
                     collar=np.float64(0.5), size=np.array([720, 1280]))
            entries[f"c{c}"] = {"file": f"c{c}.mp4", "pieces": [{"clip": f"c{c}", "start": 0, "length": count / 25}]}
        (root / "manifest.json").write_text(json.dumps(entries))
        time = np.arange(24 * 16000) / 16000
        soundfile.write(root / "voice.wav", 0.3 * np.sin(2 * np.pi * 150 * time) * (np.sin(time * 1.7) > -0.3), 16000)
        cls.voice = root / "voice.wav"

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def pictures(self, runs):
        return [(r["pieces"][0], r["start"] + i) for r in runs for i in range(r["count"])]

    def test_no_movement_is_shown_twice_and_the_next_video_looks_different(self):
        one = movement.choose(self.project, self.voice, "one", True, [0, 6, 12, 18])
        two = movement.choose(self.project, self.voice, "two", True, [0, 6, 12, 18], one)
        for runs in (one, two):
            shown = self.pictures(runs)
            self.assertEqual(len(shown), 600)
            self.assertEqual(len(set(shown)), 600)
            self.assertTrue(all(j["apart"] < 30 for j in movement.seams(self.project, runs)), movement.seams(self.project, runs))
        self.assertLess(len(set(self.pictures(one)) & set(self.pictures(two))), 60)

    def test_a_mouth_that_was_filmed_early_is_shown_later(self):
        from second_take.engine.train import _shift
        self.assertEqual(_shift({"confidence": 9.0, "late": -2}), 2)
        self.assertEqual(_shift({"confidence": 9.0, "late": 1}), -1)
        self.assertEqual(_shift({"confidence": 1.0, "late": -2}), 0)                  # not sure enough to change anything
        self.assertEqual(_shift(None), 0)

    def test_a_visible_change_is_found(self):
        rest, out = 84, 45                                                            # pictures of the first clip: hand at rest, hand far out
        with np.load(self.project.root / "study" / "c0.npz") as data:
            columns = data["small"][:, 48, :, 0].argmax(1)
        self.assertGreater(abs(int(columns[rest]) - int(columns[out])), 15)
        run = lambda start: {"pieces": ["c0"], "start": start, "count": 20}
        same, different = movement.seams(self.project, [run(rest), run(rest + 21), run(out)])
        self.assertEqual(same["at"], 0.8)
        self.assertLess(same["apart"], 30)
        self.assertGreater(different["apart"], 30)


if __name__ == "__main__":
    unittest.main()
