"""Walk Lindy with holosoma's released T1 walking policy (Amazon FAR, the OmniRetarget authors' code base).

    python training/lindy_walk.py check                      # PC: MuJoCo test on Lindy's model, writes walk_check.json
    python3 training/lindy_walk.py run --seconds 10          # robot, gantry: stand 2 s, then step in place
    python3 training/lindy_walk.py run --seconds 10 --vx 0.3 # robot: walk forward at 0.3 m/s

The policy (training/policies/holosoma_walk/policy.onnx) is holosoma's fastsac_t1_29dof.onnx, unchanged. It was
trained in Isaac Sim on the 29-joint T1, which has 3 wrist joints per arm. Lindy has 23 joints, so its 6 wrist
inputs read "at the default angle, not moving" and its 6 wrist outputs are dropped. Everything else is holosoma's
locomotion runner: 50 Hz, observation terms in alphabetical order, joint targets = default + 0.25 * action, the PD
gains stored in the ONNX file, and a 1 s gait clock that holds both feet still while standing.

It is a velocity-command walker, not a motion player: it has no motion.npz, so the app's Play does not run it.

`run` (on the robot, through Booster's SDK, as lindy_sdk_deploy.py):
  1. Safety prompt: type yes.
  2. x (Enter): Custom mode, then 2 s to the policy's standing pose.
  3. r (Enter): the policy stands for STAND_SECONDS, walks at --vx/--vy/--wz (0 = stepping in place) until
     --seconds, then stands again for STAND_SECONDS before Lindy goes back to Walking mode.
The watchdog from lindy_sdk_deploy.py (tilt, lost state, joint count) runs throughout. Ctrl-C hands Lindy back.
Only a policy whose `check` passed, with the same policy.onnx, runs.
"""
import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_POLICY = HERE / "policies" / "holosoma_walk"
CHECK_FILE = "walk_check.json"

POLICY_DT = 0.02
ACTION_SCALE = 0.25    # holosoma_inference task.locomotion.policy_action_scale
GAIT_PERIOD = 1.0      # s, holosoma_inference task.locomotion.gait_period
WRISTS = (6, 7, 8, 13, 14, 15)                             # the 29-joint T1's wrist joints, which Lindy lacks
LINDY = tuple(i for i in range(29) if i not in WRISTS)     # policy index of each of Lindy's 23 joints, Lindy's order
# holosoma_inference robot.t1_29dof.default_dof_angles, in the policy's 29-joint order
DEFAULT_29 = np.array([0, 0, .2, -1.35, 0, -.5, 0, 0, 0, .2, 1.35, 0, .5, 0, 0, 0, 0,
                       -.2, 0, 0, .4, -.25, 0, -.2, 0, 0, .4, -.25, 0])
DEFAULT = DEFAULT_29[list(LINDY)]
STAND_SECONDS = 2.0
PREPARE_SECONDS = 2.0
MAX_SPEED = (0.5, 0.3, 0.5)  # --vx, --vy, --wz limits for the robot (m/s, m/s, rad/s); trained up to 1.0

# check: (seconds, vx, vy, wz, walking); walking False = stand command
CHECK_SCHEDULE = [(2, 0, 0, 0, False), (5, .5, 0, 0, True), (5, 1.0, 0, 0, True), (4, 0, 0, .8, True),
                  (4, 0, .4, 0, True), (4, -.5, 0, 0, True), (3, 0, 0, 0, False)]
CHECK_SEEDS = 20
MIN_TRUNK_HEIGHT = 0.45


class WalkPolicy:
    """holosoma's T1 locomotion policy on Lindy's 23 joints: state in, 23 joint targets out."""

    def __init__(self, onnx_file):
        import onnxruntime as ort
        self.session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        idx = list(LINDY)
        self.kp = np.array(json.loads(meta["kp"]))[idx]
        self.kd = np.array(json.loads(meta["kd"]))[idx]
        self.reset()

    def reset(self):
        self.last_action = np.zeros(29)
        self.phase = np.array([0.0, math.pi])
        self.standing = True

    def step(self, q, dq, gravity, gyro, command, walking):
        """q, dq: Lindy's 23 joints (rad, rad/s); gravity: unit gravity in the trunk frame; gyro: trunk rad/s;
        command: (vx, vy, wz). Returns Lindy's 23 joint targets."""
        q29 = np.zeros(29)
        dq29 = np.zeros(29)
        q29[list(LINDY)] = np.asarray(q) - DEFAULT
        dq29[list(LINDY)] = dq
        vx, vy, wz = command if walking else (0.0, 0.0, 0.0)
        obs = np.concatenate([self.last_action, gyro, [wz], [vx, vy], np.cos(self.phase), q29, dq29 * 0.1,
                              gravity, np.sin(self.phase)]).astype(np.float32)[None]
        action = np.clip(self.session.run(None, {"actor_obs": obs})[0][0], -100.0, 100.0).astype(np.float64)
        self.last_action = action
        self.phase = np.fmod(self.phase + 2 * math.pi * POLICY_DT / GAIT_PERIOD + math.pi, 2 * math.pi) - math.pi
        if not walking:
            self.phase[:] = math.pi
            self.standing = True
        elif self.standing:
            self.phase = np.array([0.0, math.pi])
            self.standing = False
        return DEFAULT + ACTION_SCALE * action[list(LINDY)]


def gravity_from_rpy(roll, pitch):
    """Unit gravity in the trunk frame from the IMU's roll and pitch (yaw doesn't matter)."""
    return np.array([math.sin(pitch), -math.cos(pitch) * math.sin(roll), -math.cos(pitch) * math.cos(roll)])


# ---------------------------------------------------------------- check (PC, MuJoCo)

def stand_on_floor(m, d):
    """Put Lindy's MuJoCo model in the default pose with its feet just touching the floor."""
    import mujoco
    d.qpos[7:] = DEFAULT
    lo, hi = 0.3, 1.2
    for _ in range(30):
        d.qpos[2] = (lo + hi) / 2
        mujoco.mj_forward(m, d)
        lo, hi = (d.qpos[2], hi) if d.ncon else (lo, d.qpos[2])
    d.qpos[2] = hi + 0.002
    mujoco.mj_forward(m, d)


def _simulate(policy_file, seed):
    """One CHECK_SCHEDULE run on Lindy's model with holosoma's training randomisation and a push per walk.
    Returns (fell_at_s or None, [(command, mean vx, vy, wz)] per walking segment)."""
    import mujoco
    from booster_deploy.robots.t1 import T1_23DOF_CFG as T1
    import lindy_robot
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(lindy_robot.mjcf_path()))
    m.opt.timestep = POLICY_DT / 4
    mu = rng.uniform(0.3, 1.0)                     # holosoma T1 randomization: friction 0.1-1.0 (0.3: MuJoCo floor)
    m.geom_friction[:, 0] = mu
    trunk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    assert trunk > 0
    m.body_mass[trunk] += rng.uniform(-1.0, 3.0)   # added base mass
    d = mujoco.MjData(m)
    policy = WalkPolicy(policy_file)
    kp = policy.kp * rng.uniform(0.9, 1.1, 23)
    kd = policy.kd * rng.uniform(0.9, 1.1, 23)
    assert m.nu == 23 and m.nq == 30, "Lindy's model should have 23 actuated joints"
    lim = np.array(T1.effort_limit)                # Lindy's motor torque limits, Lindy's joint order

    stand_on_floor(m, d)

    t, segments = 0.0, []
    for dur, vx, vy, wz, walking in CHECK_SCHEDULE:
        vel = []
        steps = int(dur / POLICY_DT)
        for k in range(steps):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, d.qpos[3:7])
            R = R.reshape(3, 3)
            target = policy.step(d.qpos[7:], d.qvel[6:], R.T @ np.array([0, 0, -1.0]), d.qvel[3:6],
                                 (vx, vy, wz), walking)
            if walking and k == steps // 2:
                d.qvel[0:2] += rng.uniform(-0.8, 0.8, 2)
            for _ in range(4):
                d.ctrl[:] = np.clip(kp * (target - d.qpos[7:]) - kd * d.qvel[6:], -lim, lim)
                mujoco.mj_step(m, d)
            t += POLICY_DT
            if d.qpos[2] < MIN_TRUNK_HEIGHT:
                return round(t, 2), segments
            if k >= 50:
                v = R.T @ d.qvel[0:3]
                vel.append((v[0], v[1], d.qvel[5]))
        if walking:
            segments.append(([vx, vy, wz], *[round(float(x), 2) for x in np.mean(vel, axis=0)]))
    return None, segments


def check(folder):
    import lindy_sim2sim as sim
    if not sim.in_venv(sim.SIM_VENV):
        py = sim.venv_python(sim.SIM_VENV)
        if not py.exists():
            print("Set up first:  python training/setup_env.py sim")
            return 1
        import subprocess
        return subprocess.call([str(py), str(Path(__file__).resolve()), "check", str(folder)])
    policy_file = Path(folder) / "policy.onnx"
    runs = [_simulate(policy_file, seed) for seed in range(CHECK_SEEDS)]
    falls = [f for f, _ in runs if f is not None]
    nominal = [s for f, s in runs if f is None][:1]
    passed = not falls
    record = {
        "passed": passed,
        "policy_file": policy_file.name,
        "policy_sha256": sim.sha256(policy_file),
        "checked": datetime.datetime.now().isoformat(timespec="seconds"),
        "result": {"runs": CHECK_SEEDS, "falls_at_s": falls,
                   "tracking_first_run [cmd, vx, vy, wz]": nominal[0] if nominal else None},
    }
    (Path(folder) / CHECK_FILE).write_text(json.dumps(record, indent=2) + "\n")
    print("%s: %d of %d randomised runs fell %s" % ("PASS" if passed else "FAIL", len(falls), CHECK_SEEDS, falls))
    for cmd, vx, vy, wz in record["result"]["tracking_first_run [cmd, vx, vy, wz]"] or []:
        print("  command %-16s -> vx %5.2f  vy %5.2f  wz %5.2f" % (cmd, vx, vy, wz))
    return 0 if passed else 1


def approved(folder):
    import lindy_sim2sim as sim
    policy_file = Path(folder) / "policy.onnx"
    record_file = Path(folder) / CHECK_FILE
    if not record_file.is_file():
        raise SystemExit("%s has not been checked. On the PC run:  python training/lindy_walk.py check" % folder)
    record = json.loads(record_file.read_text())
    if not record["passed"] or record["policy_sha256"] != sim.sha256(policy_file):
        raise SystemExit("%s failed its check or changed since. Run `lindy_walk.py check` again." % folder)
    return policy_file


# ---------------------------------------------------------------- run (robot, Booster SDK)

def run_on_robot(args, lines, sdk=None):
    import lindy_deploy as dep
    import lindy_sdk_deploy as sdk_deploy
    import lindy_sim2sim as sim

    if sdk is None and Path(sys.prefix).resolve() != dep.ROBOT_VENV.resolve():
        py = sim.venv_python(dep.ROBOT_VENV)
        if not py.exists():
            print("Set up first, on Lindy:  python3 training/setup_env.py robot")
            return 1
        import subprocess
        return subprocess.call([str(py), str(Path(__file__).resolve()), *sys.argv[1:]])
    if sdk is None:
        import booster_robotics_sdk_python as sdk

    policy = WalkPolicy(approved(args.policy))
    command = (args.vx, args.vy, args.wz)
    lo, hi = (np.array(b) for b in dep.limit_bounds())
    print("Policy : holosoma T1 walking (%s)" % args.policy)
    print("Does   : stand %.0f s, walk at vx %.2f m/s, vy %.2f m/s, wz %.2f rad/s until %.0f s, stand %.0f s"
          % (STAND_SECONDS, *command, args.seconds, STAND_SECONDS))
    print("Lindy's legs will step. Lindy must be in the gantry with its feet on the ground, standing")
    print("(Prepare mode), nobody within reach, the remote or the app's STOP at hand.")
    print("Type 'yes' to continue: ", end="", flush=True)
    if lines.readline().strip().lower() != "yes":
        raise SystemExit("cancelled")

    prepare = SimpleNamespace(joint_pos=DEFAULT.tolist(), stiffness=policy.kp.tolist(), damping=policy.kd.tolist())
    controller = SimpleNamespace(robot=SimpleNamespace(cfg=SimpleNamespace(prepare_state=prepare)),
                                 cfg=SimpleNamespace(policy_dt=POLICY_DT), is_running=False)

    class WalkRunner(sdk_deploy.Runner):
        def _play(self):
            policy.reset()
            kp, kd = policy.kp.tolist(), policy.kd.tolist()
            total = args.seconds + STAND_SECONDS
            start = nxt = time.perf_counter()
            while not self.stop.is_set():
                t = time.perf_counter() - start
                if t >= total:
                    break
                (q, dq, _tau, rpy, gyro), _ = self.lindy.read()
                walking = STAND_SECONDS <= t < args.seconds
                target = policy.step(q, dq, gravity_from_rpy(rpy[0], rpy[1]), np.asarray(gyro), command, walking)
                self.lindy.set_target(np.clip(target, lo, hi).tolist(), kp, kd)
                nxt += POLICY_DT
                late = time.perf_counter() - nxt
                if late > 0.5:
                    self._safety_stop("policy loop %.1f s behind" % late)
                    break
                time.sleep(max(0.0, nxt - time.perf_counter()))

    sdk_deploy.PREPARE_SECONDS = PREPARE_SECONDS
    lindy = sdk_deploy.Lindy(sdk, args.net)
    try:
        t0 = time.monotonic()
        while lindy.read()[0] is None and time.monotonic() - t0 < sdk_deploy.FIRST_STATE_WAIT:
            time.sleep(0.05)
        state, _ = lindy.read()
        if state is None or len(state[0]) != dep.T1_JOINTS:
            print("No 23-joint rt/low_state from Lindy: is this Lindy, and is Booster's software running?")
            return 1
        return WalkRunner(lindy, controller, lines).run()
    finally:
        lindy.close()


def main(argv=None, lines=None, sdk=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["check", "run"])
    ap.add_argument("policy", nargs="?", default=str(DEFAULT_POLICY), help="folder with policy.onnx")
    ap.add_argument("--seconds", type=float, default=10.0, help="run: walk until this many seconds (default 10)")
    ap.add_argument("--vx", type=float, default=0.0, help="run: forward speed, m/s (default 0: step in place)")
    ap.add_argument("--vy", type=float, default=0.0, help="run: sideways speed, m/s, + = left")
    ap.add_argument("--wz", type=float, default=0.0, help="run: turning speed, rad/s, + = left")
    ap.add_argument("--net", default="127.0.0.1", help="run: address for Booster's SDK")
    args = ap.parse_args(argv)
    if args.action == "check":
        return check(args.policy)
    if args.seconds <= STAND_SECONDS:
        ap.error("--seconds must be more than %.0f (the first %.0f s are standing)" % (STAND_SECONDS, STAND_SECONDS))
    for v, lim, name in zip((args.vx, args.vy, args.wz), MAX_SPEED, ("--vx", "--vy", "--wz")):
        if abs(v) > lim:
            ap.error("%s must be within +-%g for now" % (name, lim))
    return run_on_robot(args, lines or sys.stdin, sdk)


if __name__ == "__main__":
    sys.exit(main())
