"""How well did the real T1 carry the box along its path? Compares an OptiTrack recording with the planned motion.

    python training/box_track.py recording.csv training/policies/box_carry

The recording is Motive's CSV export (quaternion rotations, global space, Y up) of one run, with two rigid bodies named
`trunk` and `box`. Needs only numpy. What it assumes: each body's pivot is near the middle of the trunk and of the box. The
start time is the one that fits best, and the robot's heading comes from where the box is when the hands have closed on it.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

FPS = 50
UNITS = {"Meters": 1.0, "Centimeters": 0.01, "Millimeters": 0.001}
HOLD = 1.0          # s after the hand-over from which the box counts as carried


def read_motive(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Seconds, and per rigid body (n, 7): position in m and quaternion wxyz, z up. nan where Motive lost it."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(r)]
    meta = dict(zip(rows[0][::2], rows[0][1::2]))
    if meta.get("Rotation Type") != "Quaternion" or meta.get("Coordinate Space") != "Global":
        raise ValueError("export with Rotation Type = Quaternion and Coordinate Space = Global, not %s, %s" % (
            meta.get("Rotation Type"), meta.get("Coordinate Space")))
    unit = UNITS[meta["Length Units"]]
    first = next(i for i, r in enumerate(rows) if r[0] == "Frame")
    head = rows[1:first]
    kinds = next(r for r in head if "Rigid Body" in r)
    names = next(r for r in head if "Name" in r[:2])
    parts = next(r for r in head if "Rotation" in r and "Position" in r)
    data = np.array([[float(v) if v else np.nan for v in r] for r in rows[first + 1:]])
    bodies = {}
    for name in {n for n, k in zip(names, kinds) if k == "Rigid Body"}:
        col = {(p, a): i for i, (n, k, p, a) in enumerate(zip(names, kinds, parts, rows[first])) if n == name and k == "Rigid Body"}
        x, y, z = (data[:, col["Position", a]] * unit for a in "XYZ")
        w, a, b, c = (data[:, col["Rotation", k]] for k in "WXYZ")
        bodies[name] = np.stack([x, -z, y, w, a, -c, b], 1)          # Motive's Y up to z up
    return data[:, 1], bodies


def yaw(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def turned(q: np.ndarray) -> np.ndarray:
    """Turn about the vertical since the first row, however the body's own axes point."""
    w, x, y, z = q[0] * [1, -1, -1, -1]
    a, b, c, d = np.moveaxis(q, -1, 0)
    q = np.stack([a*w - b*x - c*y - d*z, a*x + b*w + c*z - d*y, a*y - b*z + c*w + d*x, a*z + b*y - c*x + d*w], -1)
    return np.unwrap(yaw(q))


def level(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return v[..., :2] @ np.array([[c, s], [-s, c]])


def compare(seconds: np.ndarray, trunk: np.ndarray, box: np.ndarray, motion: dict[str, np.ndarray]) -> dict[str, float]:
    """Everything after the hand-over, in m and degrees. The plan is moved and turned to where the robot really started."""
    a = [str(n) for n in motion["body_names"]].index("trunk")
    plan, plan_q, plan_box = motion["body_pos_w"][:, a], motion["body_quat_w"][:, a], motion["object_pos_w"]
    lead, t = int(motion["lead_frames"]), np.arange(len(plan)) / FPS
    good = np.isfinite(trunk).all(1) & np.isfinite(box).all(1)
    if seconds[good][-1] - seconds[good][0] < t[-1]:
        raise ValueError("the recording is shorter than the motion (%.1f s)" % t[-1])

    def at(start: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The recording at the plan's times, and the plan put on top of it at the hand-over."""
        real, real_box = (np.stack([np.interp(start + t, seconds[good], b[good, i]) for i in range(3)], 1) for b in (trunk, box))
        ahead, ahead_plan = (real_box - real)[lead], (plan_box - plan)[lead]
        turn = np.arctan2(ahead[1], ahead[0]) - np.arctan2(ahead_plan[1], ahead_plan[0])
        return real, real_box, real[lead, :2] + level(plan - plan[lead], turn)

    def off(start: float) -> float:
        real, _, path = at(start)
        return float(np.linalg.norm(real[:, :2] - path, axis=1).mean())

    start = min(np.arange(seconds[good][0], seconds[good][-1] - t[-1] + 1e-9, 1 / FPS), key=off)
    real, real_box, path = at(start)
    error = np.linalg.norm(real[lead:, :2] - path[lead:], axis=1)
    rows = np.abs(seconds[good][:, None] - (start + t[lead:])[None]).argmin(0)
    turn = np.degrees(turned(trunk[good][rows, 3:])[-1] - turned(plan_q[lead:])[-1])
    gap = np.linalg.norm(real_box - real, axis=1) - np.linalg.norm(plan_box - plan, axis=1)
    drop = (plan_box[:, 2] - plan[:, 2]) - (real_box[:, 2] - real[:, 2])
    carried = lead + round(HOLD * FPS)
    return {"start": float(start), "path_mean": float(error.mean()), "path_max": float(error.max()), "path_end": float(error[-1]),
            "walked": float(np.linalg.norm(real[-1, :2] - real[lead, :2])), "planned": float(np.linalg.norm(plan[-1, :2] - plan[lead, :2])),
            "turn_end": float((turn + 180) % 360 - 180), "box_slid": float(np.abs(gap[carried:] - gap[carried]).max()),
            "box_sank": float((drop[carried:] - drop[carried]).max()), "lost": float(1 - good.mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording", type=Path)
    ap.add_argument("policy", type=Path, help="folder with motion.npz")
    args = ap.parse_args()
    seconds, bodies = read_motive(args.recording)
    if not {"trunk", "box"} <= bodies.keys():
        raise ValueError("needs rigid bodies named trunk and box, the recording has %s" % sorted(bodies))
    r = compare(seconds, bodies["trunk"], bodies["box"], dict(np.load(args.policy / "motion.npz")))
    print("motion starts    : %.2f s into the recording" % r["start"])
    print("robot off path   : %.1f cm on average, %.1f cm at most, %.1f cm at the end" % tuple(100 * r[k] for k in ("path_mean", "path_max", "path_end")))
    print("walked           : %.2f m from start to end, planned %.2f m" % (r["walked"], r["planned"]))
    print("turned           : %+.0f degrees compared with the plan (+ is left)" % r["turn_end"])
    print("box in the hands : moved up to %.1f cm nearer or further, sank %.1f cm" % (100 * r["box_slid"], 100 * r["box_sank"]))
    print("markers lost     : %.0f%% of the recording" % (100 * r["lost"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
