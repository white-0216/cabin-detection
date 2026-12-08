import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "live-web"))
from backends import MockBackend
from observations import changes, observe
from session import Session


class ObservationTests(unittest.TestCase):
    def test_unknowns_and_disabled_are_not_negative_observations(self):
        state = observe({}, "full")
        self.assertEqual(state["driver.present"]["state"], "unknown")
        self.assertEqual(state["codriver.danger"]["value"], None)
        state = observe({"codriver_present": True, "codriver_abnormal": False}, "pose")
        self.assertEqual(state["codriver.age"]["state"], "disabled")
        self.assertEqual(state["codriver.danger"]["value"], "no_alert")
        self.assertEqual(state["codriver.belt_status"]["state"], "unknown")
        self.assertEqual(observe({"codriver_present": False}, "full")["codriver.danger"]["state"], "no_target")

    def test_mock_scenarios_reset_and_keep_their_meaning(self):
        session = Session(MockBackend())
        self.addCleanup(session.close)
        session.control("start", profile="full", source="video")
        for name, count in [("danger", 1), ("empty", 0), ("multiple", 3), ("occluded", 1)]:
            session.scenario(name)
            frame = session.snapshot()["frame"]
            self.assertEqual(frame["observations"]["target_count"]["value"], count)
            self.assertTrue(frame["events"], "fixed scenario must preserve its initial events")
            self.assertTrue(all(e["kind"] == "initial" and e["synthetic"] for e in frame["events"]))
            expected_driver_age = "reported" if name == "multiple" else "no_target"
            self.assertEqual(frame["observations"]["driver.age"]["state"], expected_driver_age)
        self.assertEqual(frame["observations"]["codriver.danger"]["reason"], "simulated_occlusion")
        for name in ("belt_status", "age", "gender", "height_mm", "bodytype_label"):
            reading = frame["observations"][f"codriver.{name}"]
            self.assertEqual(reading["state"], "unknown")
            self.assertEqual(reading["reason"], "simulated_occlusion")
            self.assertIsNone(reading["value"])
        self.assertEqual(frame["ui_state"]["codriver_belt_status"], "unknown")
        session.scenario("idle")
        self.assertNotIn("frame", session.snapshot())

    def test_checked_in_real_events_are_reproducible(self):
        samples = json.loads((ROOT / "examples/detection/frames.json").read_text(encoding="utf-8"))
        expected = [json.loads(s) for s in (ROOT / "examples/detection/events.jsonl").read_text().splitlines()]
        output = []
        previous = None
        for frame in samples["frames"]:
            fields = observe(frame["ui_state"], samples["profile"])
            output.extend(changes(previous, fields, frame_id=frame["ui_state"]["frame_id"],
                                  time_s=frame["time_s"], time_basis="video_pts", source="video",
                                  profile=samples["profile"], synthetic=False))
            previous = fields
        self.assertEqual(output, expected)
        self.assertTrue(any(e["kind"] == "change" for e in output))
        self.assertFalse(any(e["field"].endswith((".age", ".gender")) for e in output))
