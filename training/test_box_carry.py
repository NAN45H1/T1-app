"""The box-carry policy runs through lindy_deploy.py with its preview of the motion, and keeps the box in MuJoCo.

    external/sim-venv/bin/python -m unittest training/test_box_carry.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lindy_sim2sim as sim  # noqa: E402

FOLDER = sim.REPO / "training" / "policies" / "box_carry"


@unittest.skipUnless(sim.in_venv(sim.SIM_VENV) and (FOLDER / "motion.npz").is_file(), "needs setup_env.py sim and motion.npz")
class BoxCarry(unittest.TestCase):
    def setUp(self):
        sys.path.insert(0, str(sim.DEPLOY))

    def test_files_are_the_checked_ones(self):
        import lindy_deploy
        lindy_deploy.approved_policy(FOLDER)

    def test_keeps_the_box_twice(self):
        """Twice, because booster_deploy hands out one shared config that must not be changed."""
        import lindy_box_check
        for seed in (None, 0):
            r = lindy_box_check.rollout(FOLDER, seed)
            self.assertTrue(r["passed"], r["problem"])

    def test_notices_a_lost_box(self):
        import lindy_box_check
        friction, lindy_box_check.BOX_FRICTION = lindy_box_check.BOX_FRICTION, (0.01, 0.01)
        try:
            self.assertEqual(lindy_box_check.rollout(FOLDER)["problem"], "lost the box")
        finally:
            lindy_box_check.BOX_FRICTION = friction


if __name__ == "__main__":
    unittest.main()
