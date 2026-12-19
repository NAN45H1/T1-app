# holosoma_walk

holosoma's released T1 walking policy, `fastsac_t1_29dof.onnx`, unchanged, as `policy.onnx`.

- Source: [amazon-far/holosoma](https://github.com/amazon-far/holosoma) (the OmniRetarget authors' code base),
  commit 0d39a93, `src/holosoma_inference/holosoma_inference/models/loco/t1_29dof/fastsac_t1_29dof.onnx`.
- License: Apache 2.0, see `LICENSE` and `NOTICE` in this folder.
- Trained in Isaac Sim on the 29-joint T1 (3 wrist joints per arm). `training/lindy_walk.py` runs it on Lindy's
  23 joints: the wrist inputs read "at default, not moving" and the wrist outputs are dropped.
- Input: velocity command (vx, vy, yaw rate), up to 1 m/s and 1 rad/s in training.
- `walk_check.json`: `lindy_walk.py check` on Lindy's MuJoCo model (20 runs with holosoma's training
  randomisation and pushes). The robot runner refuses the policy unless this passed for this exact file.
