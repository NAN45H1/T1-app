"""lindy_walk.py: the observation pieces, and `run` against test_sdk_deploy's fake SDK on Lindy's MuJoCo model.

    external/sim-venv/Scripts/python -m unittest training/test_lindy_walk.py
"""
import io
import math
import sys
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_walk as walk  # noqa: E402

try:
    import mujoco
    import onnxruntime  # noqa: F401
    import lindy_robot
    HAVE_SIM = lindy_robot.STOCK.exists()
except ImportError:
    HAVE_SIM = False


class Pieces(unittest.TestCase):
    def test_joint_map_skips_the_wrists(self):
        self.assertEqual(len(walk.LINDY), 23)
        self.assertEqual(walk.LINDY[:6], (0, 1, 2, 3, 4, 5))
        self.assertEqual(walk.LINDY[6:10], (9, 10, 11, 12))
        self.assertEqual(walk.LINDY[10:], tuple(range(16, 29)))

    @unittest.skipUnless(HAVE_SIM, "needs MuJoCo: python training/setup_env.py sim")
    def test_gravity_from_rpy_matches_mujoco(self):
        for roll, pitch, yaw in [(0.3, -0.2, 1.0), (-0.5, 0.4, -2.0), (0.0, 0.0, 0.7)]:
            cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
            quat = np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                             cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])  # ZYX, as the IMU's rpy
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            np.testing.assert_allclose(walk.gravity_from_rpy(roll, pitch),
                                       R.reshape(3, 3).T @ np.array([0, 0, -1.0]), atol=1e-9)

    @unittest.skipUnless(HAVE_SIM, "needs MuJoCo: python training/setup_env.py sim")
    def test_standing_still_targets_stay_near_the_default_pose(self):
        p = walk.WalkPolicy(walk.DEFAULT_POLICY / "policy.onnx")
        target = p.step(walk.DEFAULT, np.zeros(23), np.array([0, 0, -1.0]), np.zeros(3), (0, 0, 0), False)
        self.assertEqual(target.shape, (23,))
        self.assertLess(np.abs(target - walk.DEFAULT).max(), 0.5)
        np.testing.assert_allclose(p.phase, [math.pi, math.pi])


@unittest.skipUnless(HAVE_SIM, "needs MuJoCo: python training/setup_env.py sim")
class RunOnFakeRobot(unittest.TestCase):
    def test_steps_in_place_and_hands_back(self):
        import test_sdk_deploy as fake
        from booster_deploy.robots.t1 import T1_23DOF_CFG as T1
        sdk = fake.FakeSdk()
        class GantryWorld(fake.World):
            """The fake robot, held upright by a gantry until the policy has taken over (the static prepare
            pose alone tips over in MuJoCo, as it would on the real robot without the gantry)."""
            def _step(self):
                if self.t < GANTRY_SECONDS:
                    w, x, y, z = self.d.qpos[3:7]
                    tilt = np.array([2 * (w * x + y * z), 2 * (w * y - z * x)])  # ~ roll, pitch
                    self.d.xfrc_applied[1, 3:5] = -800.0 * tilt - 80.0 * self.d.qvel[3:5]
                else:
                    self.d.xfrc_applied[1, 3:5] = 0.0
                super()._step()

        GANTRY_SECONDS = 1.0 + 0.5 + walk.PREPARE_SECONDS + 0.3   # settle, prime, prepare, first policy steps
        world = GantryWorld.__new__(GantryWorld)
        world.np, world.mj = np, mujoco
        world.m = mujoco.MjModel.from_xml_path(str(lindy_robot.mjcf_path()))
        world.dt = 0.002
        world.m.opt.timestep = world.dt
        world.d = mujoco.MjData(world.m)
        walk.stand_on_floor(world.m, world.d)
        policy = walk.WalkPolicy(walk.DEFAULT_POLICY / "policy.onnx")
        world.hold = (walk.DEFAULT.copy(), policy.kp, policy.kd)  # stands in for Booster's own standing controller
        world.effort = np.array(T1.effort_limit)
        world.mode, world.cmd, world.cb = "Prepare", None, None
        world.lock = threading.Lock()
        world.running, world.push_at, world.t, world.max_tilt = True, None, 0.0, 0.0
        world.custom_without_cmd = False
        for _ in range(int(1.0 / world.dt)):
            world._step()
        world.thread = threading.Thread(target=world._loop, daemon=True)
        sdk.world = world
        out = io.StringIO()
        sys_stdout, sys.stdout = sys.stdout, out
        try:
            code = walk.main(["run", "--seconds", "5"], lines=io.StringIO("yes\nx\nr\n"), sdk=sdk)
        finally:
            sys.stdout = sys_stdout
        self.assertEqual(code, 0, out.getvalue())
        self.assertEqual(sdk.modes, ["Custom", "Walking"])
        self.assertFalse(world.custom_without_cmd)
        self.assertLess(world.max_tilt, 0.3)
        self.assertGreater(world.d.qpos[2], 0.55)


if __name__ == "__main__":
    unittest.main()
