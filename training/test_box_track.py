"""box_track.py finds the errors that were put into a made-up Motive recording.

    python -m unittest training/test_box_track.py
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box_track  # noqa: E402


def plan() -> dict:
    """Stands 3 s, walks 1 m along a curve to the right while turning 30 degrees, stands 2 s. The box is 30 cm ahead."""
    s = np.concatenate([np.zeros(150), np.linspace(0, 1, 200), np.ones(100)])
    angle = -np.radians(30) * s
    ahead = np.stack([np.cos(angle), np.sin(angle), 0 * s], 1)
    pos = np.cumsum(np.gradient(s)[:, None] * ahead, 0) + [0, 0, 0.6]
    quat = np.stack([np.cos(angle / 2), 0 * s, 0 * s, np.sin(angle / 2)], 1)
    return {"body_names": np.array(["trunk"]), "body_pos_w": pos[:, None], "body_quat_w": quat[:, None],
            "object_pos_w": pos + 0.3 * ahead, "object_quat_w": quat, "lead_frames": np.int64(110)}


def recording(path: Path, m: dict, scale: float = 1.0, slide: float = 0.0, unit: str = "Millimeters") -> None:
    """Motive's CSV at 120 Hz, 2 s before and after, somewhere else in the room, facing 70 degrees left, mm, Y up."""
    t = np.arange(0, 13, 1 / 120)
    f = np.clip((t - 2) * 50, 0, len(m["object_pos_w"]) - 1)
    trunk, box = m["body_pos_w"][:, 0], m["object_pos_w"]
    far = np.linspace(0, slide, len(box))[:, None] * (box - trunk) / 0.3
    real = trunk[:1] + scale * (trunk - trunk[:1])
    c, s = np.cos(np.radians(70)), np.sin(np.radians(70))
    turn, q70 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.radians(35)
    angle = 2 * np.arctan2(m["body_quat_w"][:, 0, 3], m["body_quat_w"][:, 0, 0]) / 2 + q70
    columns = [np.arange(len(t)), t]
    for p in (real, real + box - trunk + far):
        p = p @ turn.T + [1.5, -0.7, 0]
        x, y, z = (np.interp(f, np.arange(len(p)), p[:, i]) / box_track.UNITS[unit] for i in range(3))
        half = np.interp(f, np.arange(len(p)), angle)
        columns += [0 * t, np.sin(half), 0 * t, np.cos(half), x, z, -y]         # turned about Motive's Y
    with open(path, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["Format Version", "1.23", "Rotation Type", "Quaternion", "Length Units", unit, "Coordinate Space", "Global"])
        w.writerow([])
        w.writerow(["", "Type"] + ["Rigid Body"] * 14)
        w.writerow(["", "Name"] + ["trunk"] * 7 + ["box"] * 7)
        w.writerow(["", "ID"] + ["1"] * 7 + ["2"] * 7)
        w.writerow(["", ""] + (["Rotation"] * 4 + ["Position"] * 3) * 2)
        w.writerow(["Frame", "Time (Seconds)"] + list("XYZWXYZ") * 2)
        for i, row in enumerate(np.stack(columns, 1)):
            w.writerow([int(row[0])] + (["%.6f" % v for v in row[1:]] if i % 50 else ["%.6f" % row[1]] + [""] * 14))


class BoxTrack(unittest.TestCase):
    def run_one(self, **errors) -> dict:
        m = plan()
        with tempfile.TemporaryDirectory() as d:
            recording(Path(d) / "take.csv", m, **errors)
            seconds, bodies = box_track.read_motive(Path(d) / "take.csv")
        return box_track.compare(seconds, bodies["trunk"], bodies["box"], m)

    def test_perfect_run(self):
        for unit in box_track.UNITS:
            r = self.run_one(unit=unit)
            self.assertAlmostEqual(r["start"], 2.0, delta=0.05)
            self.assertLess(max(r["path_max"], r["box_slid"], abs(r["box_sank"])), 0.01)
            self.assertLess(abs(r["turn_end"]), 1.0)
            self.assertGreater(r["lost"], 0.0)

    def test_walks_too_short(self):
        r = self.run_one(scale=0.8)
        self.assertAlmostEqual(r["path_end"], 0.2 * r["planned"], delta=0.03)
        self.assertAlmostEqual(r["walked"], 0.8 * r["planned"], delta=0.02)

    def test_box_slides_out(self):
        self.assertAlmostEqual(self.run_one(slide=0.10)["box_slid"], 0.10 * (1 - 160 / 449), delta=0.01)


if __name__ == "__main__":
    unittest.main()
