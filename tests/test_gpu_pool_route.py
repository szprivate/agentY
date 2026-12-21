"""Agent API for the shared ComfyUI Farm."""
import unittest
from unittest import mock

from route_client import authorised_client


class GpuPoolRoute(unittest.TestCase):
    def test_state_actions_and_refusals(self):
        from agenty_core.utils import gpu_pool as gp
        c = authorised_client()
        with mock.patch.object(gp, "state", return_value={"machines": [], "jobs": [], "keys": {"vast": False}}):
            r = c.get("/agentY/pool")
        self.assertEqual((r.status_code, r.get_json()["ok"], r.get_json()["keys"]), (200, True, {"vast": False}))
        with mock.patch.object(gp, "action", return_value={"job": {"id": "j1"}, "state": {}}) as act:
            r = c.post("/agentY/pool", json={"action": "submit", "batch": 4})
        self.assertEqual((r.status_code, r.get_json()["job"]["id"]), (200, "j1"))
        act.assert_called_once_with({"action": "submit", "batch": 4})
        with mock.patch.object(gp, "action", side_effect=gp.PoolError("No VAST_API_KEY is set")):
            r = c.post("/agentY/pool", json={"action": "offers"})
        self.assertEqual((r.status_code, r.get_json()["ok"]), (422, False))
        self.assertIn("VAST_API_KEY", r.get_json()["error"])

    def test_agent_forwards_to_comfy_without_starting_a_scheduler(self):
        from agenty_core.utils import gpu_pool as gp
        c = authorised_client()
        with mock.patch.object(gp.requests, "request") as send:
            send.return_value.json.return_value = {"ok": True, "machines": []}
            self.assertEqual(c.get("/agentY/pool").status_code, 200)
            self.assertEqual(send.call_args.args[0], "GET")
            self.assertTrue(send.call_args.args[1].endswith("/imageviewer/farm"))
            c.post("/agentY/pool", json={"action": "refresh"})
            self.assertEqual(send.call_args.kwargs["json"], {"action": "refresh"})
