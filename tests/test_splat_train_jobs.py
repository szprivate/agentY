"""Gaussian splats trained from a viewer Dataset (the 3D World menu): a background job polled by id, with a stop."""
import json
import time
import unittest

from src.utils.splat_train_jobs import SplatTrainJobs


class FakeCore:
    class SplatError(Exception):
        def __init__(self, message, kind="api"):
            super().__init__(message)
            self.kind = kind

    def __init__(self, statuses, start_error=None):
        self.statuses, self.start_error = list(statuses), start_error
        self.started, self.stopped, self.status_calls = None, [], []

    def start_training(self, *a, **kw):
        if self.start_error:
            raise self.SplatError(self.start_error, "dependency")
        self.started, self.started_kw = a, kw

    def splat_training_status(self, name, wait_s=0, open_in_viewer=True):
        self.status_calls.append((name, open_in_viewer))
        return json.dumps(self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0])

    def stop_training(self, name):
        self.stopped.append(name)


def wait(jobs, jid, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = jobs.get(jid)
        if j["state"] != "running":
            return jobs.public(j)
        time.sleep(0.01)
    raise AssertionError("job did not finish")


class SplatTrainJobTests(unittest.TestCase):
    def test_bad_requests(self):
        jobs = SplatTrainJobs(core=FakeCore([{}]), sleep=lambda s: None)
        for body in (None, {}, {"dataset": ""}, {"dataset": "!!!", "name": "///"}):
            with self.assertRaises(ValueError, msg=body):
                jobs.start(body)

    def test_posing_training_then_done(self):
        core = FakeCore([{"status": "running", "stage": "posing", "message": "Matching the pictures", "step": 0},
                         {"status": "running", "stage": "training", "step": 3500, "steps": 7000, "eta_s": 60},
                         {"status": "ok", "splat": "/s/hall.ply", "splat_lite": "/s/hall_lite.ply",
                          "preview": "/s/p.png", "splats": 12345}])
        phases = []
        jobs = SplatTrainJobs(core=core, sleep=lambda s: phases.append(jobs.public(next(iter(jobs._jobs.values())))["phase"]))
        out = jobs.start({"dataset": "hall", "name": "my hall!", "quality": "quick", "sh_degree": 9})
        done = wait(jobs, out["id"])
        self.assertEqual(done["state"], "done", done)
        self.assertEqual((done["splat_lite"], done["splats"]), ("/s/hall_lite.ply", 12345))
        self.assertEqual(core.started[:5], ("hall", "my_hall", 7000, 3000000, 3))
        self.assertEqual(phases, ["Matching the pictures", "Training: step 3,500 of 7,000"])
        self.assertTrue(all(not v for _n, v in core.status_calls))     # agentY never opens it: the viewer does

    def test_a_start_error_is_the_jobs_error(self):
        jobs = SplatTrainJobs(core=FakeCore([{}], start_error="pycolmap is not installed"), sleep=lambda s: None)
        done = wait(jobs, jobs.start({"dataset": "hall"})["id"])
        self.assertEqual((done["state"], done["error_kind"]), ("error", "dependency"))
        self.assertIn("pycolmap", done["message"])

    def test_stop(self):
        core = FakeCore([{"status": "running", "stage": "posing", "message": "x"}])
        jobs = SplatTrainJobs(core=core, sleep=lambda s: time.sleep(0.01))
        jid = jobs.start({"dataset": "hall"})["id"]
        with self.assertRaises(ValueError):
            jobs.start({"dataset": "hall"})                           # one training per name
        out = jobs.start({"action": "stop", "id": jid})
        self.assertEqual(out["state"], "stopped")
        self.assertEqual(core.stopped, ["hall"])
        time.sleep(0.05)
        self.assertEqual(jobs.public(jobs.get(jid))["state"], "stopped")

    def test_on_the_farm(self):
        core = FakeCore([{"status": "running", "stage": "uploading", "message": "Sending 40 MB of pictures to vast-1"},
                         {"status": "running", "stage": "training", "step": 700, "steps": 7000},
                         {"status": "ok", "splat": "/s/hall.ply"}])
        phases = []
        jobs = SplatTrainJobs(core=core, sleep=lambda s: phases.append(jobs.public(next(iter(jobs._jobs.values())))["phase"]))
        out = jobs.start({"dataset": "hall", "quality": "quick", "where": "farm", "machine": "m12;rm"})
        done = wait(jobs, out["id"])
        self.assertEqual((done["state"], done["where"]), ("done", "farm"))
        self.assertEqual(core.started_kw, {"where": "farm", "machine": "m12rm"})
        self.assertEqual(phases[:2], ["Sending 40 MB of pictures to vast-1", "Training on the Farm: step 700 of 7,000"])

    def test_local_by_default_and_an_old_core_is_named(self):
        core = FakeCore([{"status": "ok", "splat": "/s/hall.ply"}])
        jobs = SplatTrainJobs(core=core, sleep=lambda s: None)
        wait(jobs, jobs.start({"dataset": "hall"})["id"])
        self.assertEqual(core.started_kw, {})

        class OldCore(FakeCore):
            def start_training(self, *a):
                self.started = a
        jobs = SplatTrainJobs(core=OldCore([{}]), sleep=lambda s: None)
        done = wait(jobs, jobs.start({"dataset": "hall", "where": "farm"})["id"])
        self.assertEqual(done["state"], "error")
        self.assertIn("newer agentY", done["message"])


if __name__ == "__main__":
    unittest.main()
