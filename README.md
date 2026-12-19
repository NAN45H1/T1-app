# T1-app

A control app for the Booster T1 humanoid: a phone web page (walk, modes, skills, Follow me with a
Rokoko suit), a laptop launcher window (Bluetooth Wi-Fi setup, start the app on the robot), and
**Add policy...** to bring in your own trained policy. It runs on its own: clone this repo, set it up,
add your policy.

Made for our T1, "Lindy" ([Real_Steel_x_Booster_T1](https://github.com/NAN45H1/Real_Steel_x_Booster_T1),
where the policies are trained).

## What's here

| Folder | What |
|---|---|
| `app/` | The app, the launcher and Add policy. Details: [`app/README.md`](app/README.md). |
| `training/` | Only what the app runs: the policy runners for the robot, the MuJoCo checks, the suit stream, `setup_env.py`. |
| `training/policies/` | Two example motion policies (`t1_dance`, `boxing_t1`). Yours go here too. |
| `inspire_hand_ros2/` | Inspire hand drivers and the arm-follow mode. |
| `external/` | Made by `setup_env.py`: Booster's `booster_deploy` and `booster_assets` (pinned commits) and Python venvs. Not in git. |

## Set up

On your PC (Windows or Linux, no GPU needed), Python 3.10 or newer:

    git clone https://github.com/NAN45H1/T1-app
    cd T1-app
    python training/setup_env.py sim        # MuJoCo + CPU PyTorch + Booster's repos into external/ (~300 MB)
    python training/lindy_sim2sim.py check  # Booster's T1 dance in MuJoCo: should say PASS
    python app/lindy_app.py --sim            # prints the address and a 6-digit code to open on your phone

On the robot: the launcher (`app/start_lindy_launcher.cmd` on Windows, or `python app/lindy_launcher.py`)
logs in over SSH, copies `app/`, `training/` and `inspire_hand_ros2/` to `~/lindy`, and starts the app
there. Press **Set up skills (once)** first: it runs `setup_env.py robot` on the robot. Booster's Python
SDK has no Windows build, so the app drives a real robot only when it runs on the robot (or Linux).

## Add your own policy

A policy is a folder:

| File | Needed | What |
|---|---|---|
| `policy.pt` | yes | TorchScript actor (or `policy.onnx`). Observation and action as Booster's T1 BeyondMimic task in [booster_train](https://github.com/BoosterRobotics/booster_train) / `booster_deploy`: 23 joint targets at 50 Hz. |
| `motion.npz` | for a motion | The motion it plays (booster_train's npz). With it the policy is a **motion**; without it a **follow-me** policy (follows a live suit). |
| `info.json` | no | Anything you like about it (shown nowhere yet). |

Then press **Add policy...** in the launcher, or:

    python app/lindy_add_policy.py path/to/my_policy [--name NAME] [--take held_out.jsonl] [--to <robot IP>]

It copies the folder to `training/policies/<name>` and checks it in MuJoCo:

- a motion: `lindy_sim2sim.py check` plays the whole motion; it must stay up and track it (writes `check.json`).
- a follow-me policy: `lindy_safety_check.py` (the live safety filter, with faults on purpose), then
  `lindy_follow.py take` on a suit take it never trained on (writes `follow_check.json`).

The robot runners refuse a policy whose check didn't pass, or whose `policy.pt` changed since. With the
robot's password typed in the launcher (or `--to`), it is also copied to the robot. The phone page shows
it within 10 s.

**Safety.** First runs on a gantry, feet on the ground, someone holding the emergency stop, short runs
(`--seconds 10`). See [`training/FIRST_LIVE_FOLLOW_ME.md`](training/FIRST_LIVE_FOLLOW_ME.md).

## Tests

    python -m unittest discover -s app -p "test_*.py"
    cd training && python -m unittest discover -p "test_*.py"   # the MuJoCo ones skip until setup_env.py sim
