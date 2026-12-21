# training/ (only what the app runs)

| Script | Runs on | What it does |
|---|---|---|
| `setup_env.py sim` / `robot` | PC / robot | Installs Booster's repos and the venvs into `external/`. Safe to re-run. |
| `lindy_sim2sim.py check` | PC | Motion policy in MuJoCo: pass/fail, writes `check.json`. |
| `lindy_box_check.py` | PC | Box-carry policy in MuJoCo with the box: pass/fail, writes `check.json`. The real run: [`BOX_CARRY.md`](BOX_CARRY.md). |
| `box_track.py` | PC | Compares an OptiTrack recording of a box carry with the planned path. |
| `lindy_follow.py take` | PC | Follow-me policy fed a suit take as if live: pass/fail, writes `follow_check.json`. |
| `lindy_safety_check.py` | PC | Follow-me policy through the live safety filter with faults on purpose. |
| `lindy_sdk_deploy.py` | robot | Plays a checked motion policy through Booster's public SDK (firmware < 1.7.2). |
| `lindy_deploy.py` | robot | The same through booster_deploy (firmware 1.7.2+). |
| `lindy_live_run.py` / `lindy_live.py` | robot / PC `--sim` | A follow-me policy follows the Rokoko suit live. |
| `lindy_follow_hands.py` | robot | Follow me plus both Inspire hands from the gloves. |
| `rokoko_sdk_stream.py` | PC | Suit -> the live stream, through Rokoko's Device SDK (no Studio seat). |

Training the policies is in [Real_Steel_x_Booster_T1](https://github.com/NAN45H1/Real_Steel_x_Booster_T1/tree/main/training).
