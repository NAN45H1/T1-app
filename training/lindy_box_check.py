"""Check a box-carry policy in MuJoCo with the box, on the T1 with its stock forearms and hand balls. Runs on a PC.

    python training/lindy_box_check.py training/policies/box_carry            # pass or fail, writes check.json
    python training/lindy_box_check.py training/policies/box_carry --watch    # the plain run in a window

`lindy_sim2sim.py check` has no box, so for these policies this check replaces it. The policy, the joint limits and the
lean limit are the ones `lindy_deploy.py` uses on the robot. A person holds the box in place, seen from the trunk, until
HANDOVER after the hands have closed on it; then only the two hand balls hold it.

It passes if the plain run and DISTURBED_PASS of DISTURBED_RUNS disturbed runs keep the box and stay up. The disturbances
come from the ranges the policy was trained on, the shoves at half strength.
"""
import argparse
import math
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import lindy_sim2sim as sim

DISTURBED_RUNS, DISTURBED_PASS = 20, 18
BOX_KG, BOX_FRICTION = (0.5, 2.0), (0.4, 1.0)                   # GUESSES until the real box is known
BOX_SIZE = 0.03                   # m each half edge may be off: an 18 cm box becomes 12 to 24 cm per side
FRICTION, GAINS, DELAY = (0.3, 1.6), (0.9, 1.1), (0.0, 0.04)      # robot against floor; kp and kd; s
NOISE = {"joint_pos": 0.01, "joint_vel": 0.5, "ang_vel": 0.2}
SHOVE_EVERY, SHOVE = 3.0, (0.25, 0.25, 0.1, 0.26, 0.26, 0.39)     # s; m/s and rad/s
HANDOVER = 0.45                   # s
SPRING, DAMPING = 400.0, 40.0     # 1/s2, 1/s: how firmly the person holds it
MAX_DROP = 0.2                    # m under where the motion has it: lost


def model_file(half, kg, friction) -> str:
    """Booster's T1 with the box added last, so the robot's indices stay what booster_deploy expects."""
    import lindy_robot
    import mujoco
    spec = mujoco.MjSpec.from_file(str(lindy_robot.STOCK))
    body = spec.worldbody.add_body(name="box", pos=[0.6, 0.0, 0.8])
    body.add_freejoint(name="box_joint")
    body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, mass=kg, priority=1, condim=4,
                  friction=[friction, 0.003, 0.0001], rgba=[0.75, 0.55, 0.35, 1.0])
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0
    with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=Path(lindy_robot.STOCK).parent, delete=False) as f:
        f.write(spec.to_xml())            # next to Booster's file: mesh paths are relative
    return f.name


def controller(folder: Path, seed: int | None):
    """booster_deploy's controller around the robot and the box. seed None: nothing is disturbed."""
    import lindy_deploy
    import mujoco
    import numpy as np
    import torch
    from booster_deploy.controllers.base_controller import BaseController
    from booster_deploy.controllers.mujoco_controller import MujocoController

    policy, motion = sim.find_policy(folder)
    rng = np.random.default_rng(seed)
    pick = (lambda r, n=None: np.mean(r)) if seed is None else (lambda r, n=None: rng.uniform(*r, n))
    ref = np.load(motion)

    class BoxController(MujocoController):
        def __init__(self, cfg):
            BaseController.__init__(self, cfg)
            size = 0.0 if seed is None else rng.uniform(-BOX_SIZE, BOX_SIZE, 3)
            self.kg = float(pick(BOX_KG))
            self.bigger, self.edges = size + np.zeros(3), 2 * (ref["object_half"] + size)
            path = model_file(self.edges / 2, self.kg, float(pick(BOX_FRICTION)))
            self.mj_model = mujoco.MjModel.from_xml_path(path)
            Path(path).unlink()
            self.mj_model.opt.timestep = cfg.mujoco.physics_dt
            self.decimation = cfg.mujoco.decimation
            self.mj_data = d = mujoco.MjData(self.mj_model)
            d.qpos[:30] = [*cfg.mujoco.init_pos, *cfg.mujoco.init_quat, *self.robot.default_joint_pos.numpy()]
            box = self.mj_model.body("box").id
            if seed is not None:
                robot = self.mj_model.geom_bodyid != box
                self.mj_model.geom_friction[robot, 0] = pick(FRICTION)
            self.kp = self.robot.joint_stiffness.numpy() * pick(GAINS, 23)
            self.kd = self.robot.joint_damping.numpy() * pick(GAINS, 23)
            delay = 0 if seed is None else round(rng.uniform(*DELAY) / cfg.mujoco.physics_dt)
            self.in_flight = deque([d.qpos[7:30].copy()] * (delay + 1))
            self.box, self.inertia, self.since_shove = box, self.mj_model.body_inertia[box].mean(), 0.0
            self.holds_until = int(ref["lead_frames"]) + round(HANDOVER / cfg.policy_dt)

        def set_reference_qpos(self, qpos):      # no ghost robot here
            pass

        def held_pose(self):
            """Where the person has the box: as in the motion, seen from the simulated trunk."""
            f, a = min(self.policy.current_frame, len(ref["object_pos_w"]) - 1), self.policy.anchor_index
            q, back = self.mj_data.qpos, np.empty(4)
            mujoco.mju_negQuat(back, ref["body_quat_w"][f, a].astype(float))
            local, pos, turn, quat = np.empty(3), np.empty(3), np.empty(4), np.empty(4)
            mujoco.mju_rotVecQuat(local, (ref["object_pos_w"][f] - ref["body_pos_w"][f, a]).astype(float), back)
            mujoco.mju_mulQuat(turn, back, ref["object_quat_w"][f].astype(float))
            axes = np.empty(9)
            mujoco.mju_quat2Mat(axes, turn)
            local[0] += max(0.0, np.abs(axes[:3]) @ self.bigger)              # a bigger box is held further from the chest
            mujoco.mju_rotVecQuat(pos, local, q[3:7])
            mujoco.mju_mulQuat(quat, q[3:7], turn)
            return q[:3] + pos, quat

        def hold_box(self):
            m, d = self.mj_model, self.mj_data
            d.xfrc_applied[self.box] = 0.0
            if self.policy.current_frame >= self.holds_until:
                return
            pos, quat = self.held_pose()
            error, spin, speed = np.empty(3), np.empty(3), np.empty(3)
            mujoco.mju_subQuat(error, quat, d.qpos[33:37])                    # in the box's own frame
            mujoco.mju_rotVecQuat(error, error.copy(), d.qpos[33:37])
            mujoco.mju_rotVecQuat(spin, d.qvel[32:35], d.qpos[33:37])
            mujoco.mju_rotVecQuat(speed, d.qvel[3:6], d.qpos[3:7])            # the trunk's
            moving = d.qvel[:3] + np.cross(speed, pos - d.qpos[:3])
            d.xfrc_applied[self.box, :3] = self.kg * (SPRING * (pos - d.qpos[30:33]) - DAMPING * (d.qvel[29:32] - moving) + [0, 0, 9.81])
            d.xfrc_applied[self.box, 3:] = self.inertia * (SPRING * error - DAMPING * (spin - speed))

        def update_state(self):
            d, r = self.mj_data, self.robot.data
            noise = lambda k, n: 0.0 if seed is None else rng.uniform(-NOISE[k], NOISE[k], n)  # noqa: E731
            t = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
            r.joint_pos, r.joint_vel = t(d.qpos[7:30] + noise("joint_pos", 23)), t(d.qvel[6:29] + noise("joint_vel", 23))
            r.feedback_torque, r.root_pos_w, r.root_quat_w = t(d.qfrc_actuator[6:29]), t(d.qpos[:3]), t(d.qpos[3:7])
            r.root_lin_vel_b, r.root_ang_vel_b = t(d.qvel[:3]), t(d.qvel[3:6] + noise("ang_vel", 3))

        def ctrl_step(self, dof_targets):
            d, most = self.mj_data, self.robot.effort_limit.numpy()
            self.since_shove += self.cfg.policy_dt
            if seed is not None and self.since_shove >= SHOVE_EVERY:
                self.since_shove = 0.0
                d.qvel[:6] += rng.uniform(-1, 1, 6) * SHOVE
            for _ in range(self.decimation):
                self.in_flight.append(dof_targets.numpy())
                target = self.in_flight.popleft()
                d.ctrl[:] = np.clip(self.kp * (target - d.qpos[7:30]) - self.kd * d.qvel[6:29], -most, most)
                self.hold_box()
                mujoco.mj_step(self.mj_model, d)

    return BoxController(lindy_deploy.make_task(policy, motion, None)), ref


def rollout(folder: Path, seed: int | None = None, each_step=None) -> dict:
    """The whole motion and the hold after it. `problem` says why it ended early, or None."""
    import lindy_deploy
    import numpy as np
    c, ref = controller(folder, seed)
    d = c.mj_data
    c.update_state()
    c.start()
    d.qpos[30:33], d.qpos[33:37] = c.held_pose()
    to_sim, frames = c.robot.data.real2sim_joint_indexes, len(ref["object_pos_w"])
    errors, lean, problem, steps, start = [], 0.0, None, 0, d.qpos[:2].copy()
    while c.is_running and problem is None:
        c.update_state()
        targets = c.policy_step()
        errors.append(float((c.robot.data.joint_pos[to_sim] - c.policy.cmd_dof_pos).abs().mean()))
        c.ctrl_step(targets)
        steps += 1
        if each_step:
            each_step(c)
        w, x, y, z = d.qpos[3:7]
        rpy = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)), math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x)))), 0.0
        lean = max(lean, abs(rpy[0]), abs(rpy[1]))
        problem = lindy_deploy.safety_problem(rpy, 0.0)
        if d.qpos[2] < sim.MIN_TRUNK_HEIGHT:
            problem = "fell"
        elif ref["object_pos_w"][min(c.policy.current_frame, frames - 1), 2] - d.qpos[32] > MAX_DROP:
            problem = "lost the box"
    if problem is None and c.policy.current_frame < c.policy.end_frame:
        problem = "booster_deploy's stop: trunk over 60 deg off the motion"
    error = float(np.mean(errors))
    if problem is None and error > sim.MAX_JOINT_ERROR:
        problem = "did not follow the motion"
    a = c.policy.anchor_index
    return {"passed": problem is None, "problem": problem, "seconds": steps * c.cfg.policy_dt, "mean_joint_error": error,
            "max_lean": lean, "box_kg": c.kg, "box_edges_m": c.edges.round(3).tolist(), "walked": float(np.linalg.norm(d.qpos[:2] - start)),
            "motion_walked": float(np.linalg.norm(ref["body_pos_w"][-1, a, :2] - ref["body_pos_w"][0, a, :2]))}


def describe(r: dict) -> str:
    return "%s after %.1f s, joints off by %.3f rad, leaned up to %.2f rad, ended %.2f m from its start (motion %.2f m), box %.1f kg, %s cm" % (
        r["problem"] or "kept the box to the end", r["seconds"], r["mean_joint_error"], r["max_lean"], r["walked"],
        r["motion_walked"], r["box_kg"], " x ".join("%.0f" % (100 * e) for e in r["box_edges_m"]))


def check(folder: Path) -> bool:
    plain = rollout(folder)
    print("plain run : " + describe(plain))
    runs = [rollout(folder, seed) for seed in range(DISTURBED_RUNS)]
    for seed, r in enumerate(runs):
        if not r["passed"]:
            print("  disturbed run %d: %s" % (seed, describe(r)))
    good = sum(r["passed"] for r in runs)
    passed = plain["passed"] and good >= DISTURBED_PASS
    print("disturbed : %d of %d passed (needs %d)" % (good, DISTURBED_RUNS, DISTURBED_PASS))
    sim.write_check_record(folder, *sim.find_policy(folder), {"passed": passed, "with_box": True, "plain": plain, "disturbed": runs})
    print("Result    : %s" % ("PASS" if passed else "FAIL"))
    return passed


def watch(folder: Path) -> None:
    import mujoco.viewer
    window = []

    def show(c):
        if not window:
            window.append(mujoco.viewer.launch_passive(c.mj_model, c.mj_data))
        window[0].cam.lookat[:] = c.mj_data.qpos[:3]
        window[0].sync()
        time.sleep(c.cfg.policy_dt)

    print(describe(rollout(folder, None, show)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy", type=Path, help="folder with policy.pt, info.json and motion.npz")
    ap.add_argument("--watch", action="store_true", help="show the plain run in a window; writes nothing")
    args = ap.parse_args()
    if not sim.in_venv(sim.SIM_VENV):
        return subprocess.call([str(sim.venv_python(sim.SIM_VENV)), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.path.insert(0, str(sim.DEPLOY))
    if args.watch:
        watch(args.policy)
        return 0
    return 0 if check(args.policy) else 1


if __name__ == "__main__":
    sys.exit(main())
