"""Fast checks that need no graphics chip and no models: python -m unittest"""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("SECOND_TAKE_DATA", tempfile.mkdtemp(prefix="second-take-test-"))

import numpy as np

from second_take import config, models
from second_take.engine import events, label, movement, plan
from second_take.engine.face import align, closure, footage, media, settings, shape
from second_take.engine.face.prepare import pick_holdout
from second_take.engine.voice import sound, words


def film(path: Path, seconds: float = 2.0, size: str = "320x568", sound_too: bool = True) -> Path:
    """A drawn test film, so the tests never need a real person."""
    tone = ["-f", "lavfi", "-i", f"sine=frequency=220:duration={seconds}"] if sound_too else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=25:duration={seconds}", *tone,
                    "-pix_fmt", "yuv420p", "-c:v", "libx264", *(["-c:a", "aac"] if sound_too else []), str(path)], check=True)
    return path


class Words(unittest.TestCase):
    def test_numbers_are_spoken(self):
        for written, said in (("1999", "nineteen ninety nine"), ("2027", "twenty twenty seven"), ("2005", "two thousand five"),
                              ("1,250", "one thousand two hundred fifty"), ("3.5", "three point five"), ("35%", "thirty five percent"),
                              ("$1,250", "one thousand two hundred fifty dollars"), ("12", "twelve")):
            self.assertEqual(words.spoken(written), said)

    def test_groups_keep_every_word_and_mark_paragraphs(self):
        script = "Hello there. My name is Sam!\n\n" + "This sentence goes on and on, " * 20 + "and then it ends."
        found = words.groups(script)
        self.assertEqual(" ".join(t for t, _ in found).split(), words.spoken(script.replace("\n", " ")).split())
        self.assertEqual([last for _, last in found].count(True), 2)
        self.assertTrue(all(len(t) <= 260 for t, _ in found))

    def test_empty_script_has_no_groups(self):
        self.assertEqual(words.groups(" \n ... \n"), [])

    def test_differences(self):
        self.assertEqual(words.differences("We met in 2027, OK?", "we met in twenty twenty-seven ok"), 0)
        self.assertEqual(words.differences("the web site", "the website"), 0)
        self.assertEqual(words.differences("one two three", "one three"), 1)
        self.assertEqual(words.differences("one two", "one two two two"), 2)


class Sound(unittest.TestCase):
    def test_cut_finds_the_pauses(self):
        rate, rng = sound.RATE, np.random.default_rng(0)
        talk = lambda s: rng.normal(0, 0.1, int(s * rate)).astype(np.float32)
        wave = np.concatenate([talk(6), np.zeros(rate), talk(4), np.zeros(rate), talk(1)])
        parts = [((b - a) / rate) for a, b in sound.cut(wave)]
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(parts[0], 6, delta=0.3)
        self.assertAlmostEqual(parts[1], 6, delta=0.4)      # four seconds, a pause, one second


class Mouth(unittest.TestCase):
    def test_lips_shut_and_big_openings_stay_in_range(self):
        gap = np.array([0.0, 1.0, 10.0, 80.0])
        out = closure.calm(closure.curve(gap), 8.0, 20.0)
        self.assertLess(out[0], 0.2)
        self.assertLess(out[3], 20.01)
        self.assertTrue((np.diff(out) > 0).all())

    def test_crop_matrix_goes_there_and_back(self):
        rng = np.random.default_rng(1)
        points = rng.uniform(100, 400, (5, 478, 2)).astype(np.float32)
        reference = align.mean_reference(points)
        matrix = align.matrices(points, reference, sigma=0)
        there = align.apply(matrix, points)
        back = np.stack([np.linalg.solve(m[:, :2], (p - m[:, 2]).T).T for m, p in zip(matrix, there)])
        np.testing.assert_allclose(back, points, atol=1e-2)

    def test_shape_model_describes_what_it_learned(self):
        rng = np.random.default_rng(2)
        base = rng.uniform(40, 210, (478, 2))
        moves = rng.normal(0, 1, (6, 478, 2)) * 4
        points = base + np.einsum("nk,kpd->npd", rng.normal(0, 1, (400, 6)), moves)
        points[:, shape.UPPER] = base[shape.UPPER] + rng.normal(0, 0.1, (400, len(shape.UPPER), 2))
        model = shape.fit(points, base[align.ANCHORS])
        again = model.decode(model.encode(points), points)
        self.assertLess(np.abs(again - points[:, shape.LOWER]).mean(), 0.2)


class Footage(unittest.TestCase):
    def test_cuts_cover_everything(self):
        for length in (5.0, 27.3, 119.9, 121.0, 600.0):
            parts = footage.cuts(length, 60)
            self.assertAlmostEqual(sum(n for _, n in parts), length, delta=0.05)
            self.assertTrue(all(n >= settings.MIN_CLIP_SECONDS - 0.05 for _, n in parts))

    def test_one_minute_gives_enough_pieces(self):
        length = footage.clip_length([60.0])
        self.assertGreaterEqual(len(footage.cuts(60.0, length)), settings.MIN_CLIPS)

    def test_short_footage_keeps_most_of_it_for_training(self):
        lengths = [58.4, 72.4]
        pieces = sum(len(footage.cuts(s, footage.clip_length(lengths))) for s in lengths)
        self.assertGreaterEqual(pieces, 10)

    def test_holdout_is_never_everything(self):
        names = [f"c{i}" for i in range(4)]
        self.assertEqual(len(pick_holdout(names)), 2)
        with self.assertRaises(ValueError):
            pick_holdout(names[:3])


class Movement(unittest.TestCase):
    def test_level_is_zero_to_one(self):
        level = movement._level(np.abs(np.random.default_rng(3).normal(0, 1, 500)))
        self.assertGreaterEqual(level.min(), 0)
        self.assertLessEqual(level.max(), 1)


class Label(unittest.TestCase):
    def test_every_video_says_that_it_is_ai(self):
        with tempfile.TemporaryDirectory() as folder:
            source, target = film(Path(folder) / "a.mp4"), Path(folder) / "b.mp4"
            label.add(source, target)
            info = json.loads(media.run(["ffprobe", "-v", "error", "-show_entries", "format_tags", "-of", "json", target]))
            self.assertIn("AI-generated", info["format"]["tags"]["comment"])
            before, after = (media.frame_at(p, 20).astype(int) for p in (source, target))
            changed = np.abs(before - after).max(2) > 40
            self.assertGreater(changed[:60, :140].mean(), 0.05)          # the tag is there
            self.assertLess(changed[100:].mean(), 0.01)                  # and the rest is untouched
            self.assertEqual(media.probe(target).frames, media.probe(source).frames)


class Plan(unittest.TestCase):
    def test_stages_match_the_options(self):
        names = lambda **o: [s["id"] for s in plan.video(20, o)]
        self.assertEqual(names(movement="natural"), ["voice", "movement", "lips", "check", "label"])
        self.assertEqual(names(movement="calm", polish=True), ["voice", "movement", "cutout", "polish", "lips", "check", "label"])

    def test_time_left_follows_the_real_speed(self):
        self.assertEqual(plan.left([(0, 0.0), (5, 0.1)], 100), 90)                  # too early to know better than the plan
        self.assertAlmostEqual(plan.left([(0, 0.2), (80, 0.3)], 100), 560)          # eight times slower than planned
        between = plan.left([(0, 0.2), (30, 0.3)], 100)
        self.assertTrue(70 < between < 210)

    def test_finished_parts_cost_nothing(self):
        full, rest = plan.training(120, 300, "good"), plan.training(120, 300, "good", 15000, ("clips", "voice", "motion"))
        self.assertLess(sum(s["seconds"] for s in rest), 0.2 * sum(s["seconds"] for s in full))


class Models(unittest.TestCase):
    def test_every_model_names_its_source_and_licence(self):
        for m in models.MODELS:
            self.assertTrue(m.licence and m.author and m.page.startswith("https://"))
            self.assertTrue(all(f.url.startswith("https://") and f.size for f in m.files))

    def test_a_ready_model_is_never_loaded_from_elsewhere(self):
        self.assertEqual(config.HOST, "127.0.0.1")


class Jobs(unittest.TestCase):
    """The real runner with a small stand-in for the engine."""

    def run_job(self, body: str, after=None):
        from second_take import jobs, store
        kept, runner = store.Store(Path(tempfile.mkdtemp()) / "app.db"), None
        script = Path(tempfile.mkdtemp()) / "fake.py"
        script.write_text("import json, signal, sys, time\nsay = lambda **e: print('@@' + json.dumps(e), flush=True)\n" + body)
        real = jobs.subprocess.Popen

        def popen(command, **options):
            return real([sys.executable, str(script)] if "second_take.engine.run" in command else command, **options)
        jobs.subprocess.Popen = popen
        try:
            runner = jobs.Runner(kept)
            job = runner.add("model", model="voice")
            until = time.time() + 15
            while time.time() < until:
                now = kept.get("jobs", job["id"])
                if after and now["stage"]:
                    after(runner, now)
                    after = None
                if now["state"] in ("done", "failed", "stopped"):
                    return now
                time.sleep(0.02)
            self.fail("the job did not end")
        finally:
            runner.close()
            jobs.subprocess.Popen = real

    def test_progress_and_result(self):
        job = self.run_job("say(stages=[{'id': 'a', 'title': 'A', 'seconds': 10, 'done': 0}]); say(stage='a', done=.5); say(result={'ready': True})")
        self.assertEqual((job["state"], job["progress"]), ("done", 1))

    def test_the_working_time_is_counted(self):
        job = self.run_job("time.sleep(.3); say(result={'ready': True})")
        self.assertGreater(job["worked"], 0.25)
        self.assertLess(job["worked"], 10)

    def test_an_older_database_is_brought_up_to_date(self):
        import sqlite3
        from second_take import store
        path = Path(tempfile.mkdtemp()) / "app.db"
        kept = store.Store(path)
        job = kept.add("jobs", kind="model", params={}, state="done")
        kept._db.close()
        old = sqlite3.connect(path)
        old.execute("alter table jobs drop column worked")
        old.commit()
        old.close()
        self.assertEqual(store.Store(path).get("jobs", job["id"])["worked"], 0)

    def test_a_problem_is_told_in_words(self):
        job = self.run_job("say(error='There is no face.'); sys.exit(1)")
        self.assertEqual((job["state"], job["error"]), ("failed", "There is no face."))

    def test_a_crash_still_has_a_message(self):
        job = self.run_job("raise SystemExit(3)")
        self.assertEqual(job["state"], "failed")
        self.assertIn("Try again", job["error"])

    def test_stop_saves_first(self):
        job = self.run_job("say(stages=[{'id': 'a', 'title': 'A', 'seconds': 10, 'done': 0}]); say(stage='a', done=.5)\n"
                           "try:\n    time.sleep(30)\nexcept KeyboardInterrupt:\n    sys.exit(130)", lambda runner, now: runner.stop(now))
        self.assertEqual(job["state"], "stopped")
        self.assertIn("saved", job["note"])


class Stop(unittest.TestCase):
    def test_stop_waits_for_a_safe_moment(self):
        events.listen()
        seen = []
        with self.assertRaises(KeyboardInterrupt):
            with events.patiently():
                os.kill(os.getpid(), 2)
                seen.append("the step was finished")
                events.pause_here()
                seen.append("never")
        self.assertEqual(seen, ["the step was finished"])


class Parts(unittest.TestCase):
    def test_the_voice_program_is_complete(self):
        import perth                                                     # without setuptools this part is silently missing and no voice can be made
        self.assertIsNotNone(perth.PerthImplicitWatermarker)


if __name__ == "__main__":
    unittest.main()
