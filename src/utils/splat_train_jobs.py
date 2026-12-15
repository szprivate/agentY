"""Gaussian splats the viewer's 3D space asked to train from a Dataset (its World menu "Train Gaussian splat…").

The ComfyUI Image Viewer runs inside ComfyUI's Python (no ``agenty_core``), so ComfyUI relays the request here.
The work is the core function the agent's ``train_splat`` runs: a Dataset's pictures get their cameras from
COLMAP, then Brush trains locally on the GPU (free, 10-40 minutes). The core job runs in its own child process;
this keeps one entry per request that the viewer polls by ``id`` and that finishes the core job (cleans the splat,
writes the lite copy and the preview) when Brush is done. The splat is NOT opened by agentY: the viewer puts it
into the open 3D scene itself.

POST {"dataset", "name", "steps", "max_splats", "sh_degree"} -> {"id", ...}; POST {"action": "stop", "id"};
GET ?id= -> {"state": "running" | "done" | "error" | "stopped", "phase", "stage", "step", "steps", "eta_s",
"splat", "splat_lite", "preview", "splats", "views", ...}.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MAX_JOBS = 20
POLL_S = 4.0
QUALITY = {"quick": 7000, "full": 30000}


def _clean(body) -> dict:
    if not isinstance(body, dict):
        raise ValueError("bad request")
    dataset = str(body.get("dataset") or "").strip()
    if not dataset:
        raise ValueError("name the Dataset with the pictures")
    name = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(body.get("name") or dataset)).strip("_")[:60]
    if not name:
        raise ValueError("give the splat a name")

    def num(key, default, lo, hi):
        try:
            return max(lo, min(hi, int(body.get(key, default))))
        except (TypeError, ValueError):
            return default
    steps = QUALITY.get(str(body.get("quality") or ""), None) or num("steps", 30000, 500, 100000)
    return {"dataset": dataset, "name": name, "steps": steps,
            "max_splats": num("max_splats", 3000000, 100000, 10000000), "sh_degree": num("sh_degree", 3, 0, 3),
            "free_vram": body.get("free_vram", True) is not False,
            "where": "farm" if str(body.get("where") or "").lower() == "farm" else "local",
            "machine": re.sub(r"[^A-Za-z0-9_\-]+", "", str(body.get("machine") or ""))[:40]}


class SplatTrainJobs:
    def __init__(self, core=None, sleep: Callable[[float], None] = time.sleep):
        self._core = core
        self._sleep = sleep
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def core(self):
        if self._core is None:
            from agenty_core.tools import splat_train
            self._core = splat_train
        return self._core

    def start(self, body) -> dict:
        if isinstance(body, dict) and body.get("action") == "stop":
            return self.stop(str(body.get("id") or ""))
        args = _clean(body)
        with self._lock:
            if any(j["state"] == "running" and j["name"] == args["name"] for j in self._jobs.values()):
                raise ValueError(f"a splat called {args['name']} is already training")
        job = {"id": uuid.uuid4().hex[:12], "state": "running", "phase": "Starting", "stage": "starting",
               "name": args["name"], "dataset": args["dataset"], "steps": args["steps"], "where": args["where"], "created": time.time(),
               "message": "", "result": None, "status": {}}
        with self._lock:
            self._jobs[job["id"]] = job
            while len(self._jobs) > MAX_JOBS:
                self._jobs.pop(next(iter(self._jobs)))
        threading.Thread(target=self._work, args=(job, args), name=f"splat-train-{job['id']}", daemon=True).start()
        return self.public(job)

    def _work(self, job: dict, args: dict) -> None:
        from agenty_core.utils import turn_scope
        scope = turn_scope.Scope()
        # The splat's files must not land in whichever conversation is running; the viewer takes them itself.
        scope.set("image_io.output_sink", lambda *_a, **_k: None)
        token = turn_scope.enter(scope)
        st = self.core()
        try:
            try:
                extra = {"where": "farm", "machine": args["machine"]} if args["where"] == "farm" else {}
                st.start_training(args["dataset"], args["name"], args["steps"], args["max_splats"],
                                  args["sh_degree"], args["free_vram"], **extra)
            except st.SplatError as exc:
                job.update(state="error", message=str(exc), error_kind=exc.kind)
                return
            while job["state"] == "running":
                raw = st.splat_training_status(args["name"], wait_s=0, open_in_viewer=False)
                try:
                    out = json.loads(raw)
                except (TypeError, ValueError):
                    out = {"error": str(raw)[:300]}
                if job["state"] != "running":         # stopped meanwhile
                    return
                if out.get("error"):
                    job.update(state="stopped" if out.get("error_kind") == "stopped" else "error",
                               message=str(out["error"]), error_kind=out.get("error_kind"),
                               log_tail=str(out.get("log_tail") or "")[-800:])
                    return
                if out.get("status") == "ok":
                    job.update(state="done", result=out, phase="Done")
                    return
                job["status"] = out
                job["stage"] = out.get("stage") or "training"
                if job["stage"] == "posing":
                    job["phase"] = out.get("message") or "Finding the cameras"
                elif job["stage"] == "uploading":
                    job["phase"] = out.get("message") or "Sending the pictures to the Farm"
                else:
                    on = " on the Farm" if args["where"] == "farm" else ""
                    job["phase"] = (f"Training{on}: step {out.get('step') or 0:,} of "
                                    f"{out.get('steps') or args['steps']:,}")
                self._sleep(POLL_S)
        except TypeError as exc:
            if "where" not in str(exc):
                raise
            job.update(state="error", message="Training on the Farm needs a newer agentY: update it and restart.",
                       error_kind="dependency")
        except Exception as exc:  # noqa: BLE001
            logger.exception("splat training job failed")
            job.update(state="error", message=f"{type(exc).__name__}: {exc}")
        finally:
            turn_scope.leave(token)

    def stop(self, job_id: str) -> dict:
        job = self.get(job_id)
        if job is None:
            raise ValueError("unknown job")
        if job["state"] != "running":
            return self.public(job)
        try:
            self.core().stop_training(job["name"])
        except Exception as exc:  # noqa: BLE001  - a job still starting has no job.json yet
            logger.info("stopping splat %s: %s", job["name"], exc)
        job.update(state="stopped", phase="Stopped", message="stopped")
        return self.public(job)

    def get(self, job_id: str) -> Optional[dict]:
        with self._lock:
            return self._jobs.get(job_id)

    def public(self, job: dict) -> dict:
        out = {k: job.get(k) for k in ("id", "state", "phase", "stage", "message", "error_kind", "name", "dataset",
                                       "steps", "log_tail", "where")}
        out["elapsed"] = round(time.time() - job["created"], 1)
        s = job.get("status") or {}
        for k in ("step", "eta_s"):
            if s.get(k) is not None:
                out[k] = s[k]
        res = job.get("result") or {}
        for k in ("splat", "splat_lite", "preview", "splats", "dropped_floaters", "folder", "train_s"):
            if res.get(k) is not None:
                out[k] = res[k]
        return out
