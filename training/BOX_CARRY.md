# Box carry on the real T1: gantry checklist

The T1 takes a box from a person, squeezes it between its two hand balls, walks a curve of about 1 m, turning about 30 degrees to
its right, and stops, still holding it. It takes 9 s, then it stands still for 2 s. Policy: `training/policies/box_carry`.

**It has only run in simulation.** Print this page and tick each box. If a box can't be ticked, stop there.

What it can't do:

- **Pick the box up off the floor.** The person in the recording bends 80 to 90 degrees for that; the robot's safety stop
  is at 34 degrees (0.6 rad). Leaning 26 degrees, its hands get down to about 24 cm above the floor (calculated, not
  tried). A person puts the box between its hands.
- **See the box.** It feels only its own joints and its IMU. If the box isn't there, it squeezes air and walks anyway.
- **Correct its path.** It doesn't know where it is, so it will end a bit off from where it should.

## A. Before the day

- [ ] **Stock forearms with the hand balls on both arms.** The policy was trained for those, not for the custom wrist or
      the Inspire hands.
- [ ] **The box.** Trained on 12 to 24 cm per side, 0.5 to 2 kg, friction 0.4 to 1.0. The real box hasn't been measured,
      so measure and weigh it. Outside those ranges, train again first (section F). Start with a light, soft, empty
      cardboard box. Cardboard or tape is better than glossy plastic.
- [ ] **The motion file.** `motion.npz` isn't in this public repo: it comes from the OMOMO dataset, whose terms for passing
      the data on we couldn't find. Mike has it (`box_carry_motion.npz` in the Research project's files). Save it as
      `training/policies/box_carry/motion.npz`. `check.json` has its fingerprint, so a wrong file is refused.
- [ ] **The check passed.** On the PC:

      python training/setup_env.py sim                                      # once
      python training/lindy_box_check.py training/policies/box_carry        # says PASS
      python training/lindy_box_check.py training/policies/box_carry --watch   # look at it

      Use this check and not `lindy_sim2sim.py check` or **Add policy**: those have no box, and they overwrite `check.json`.
- [ ] **On the robot.** This branch checked out on the PC, then in the launcher **Copy new version to Lindy**. Then
      send the whole policy folder, because git leaves the motion out:
      `scp -r training/policies/box_carry booster@<Lindy IP>:~/lindy/training/policies/`. Once: **Set up skills**.

## B. Setup

1. Robot in the gantry, strap just slack, feet flat on the floor. The walk needs 1.5 m free in front and 1 m to each side,
   so the gantry must roll along or be that wide. If it can't, stay at `--seconds 3`.
2. **Two people.** One holds the remote and the E-STOP and does nothing else. One hands over the box, standing in front
   and to the side, with fingers only on the front and bottom faces, never between the box and a hand ball or the chest.
3. A phone films from the side.

## C. The runs

Stop at the first run that goes wrong. In a terminal on the robot, in `~/lindy`, firmware older than 1.7.2:

| Run | Command | Box |
|---|---|---|
| 1 | `python3 training/lindy_sdk_deploy.py --hold-only 5` | none |
| 2 | `python3 training/lindy_sdk_deploy.py training/policies/box_carry --seconds 3` | none |
| 3 | the same | yes: does it hold it? |
| 4 | `python3 training/lindy_sdk_deploy.py training/policies/box_carry` | yes, gantry |
| 5 | the same, three clean runs in a row before anything without the gantry | yes, gantry |

On firmware 1.7.2 or newer, use `lindy_deploy.py` instead of `lindy_sdk_deploy.py`, after
`source /opt/booster/BoosterRos2Interface/install/setup.bash`; it has no `--hold-only`.

Type `yes`, then `x` (prepare pose), then `r` (the policy starts). From `r`:

| Time | The robot | The person with the box |
|---|---|---|
| before `r` | stands | holds the box 30 cm in front of the middle of the trunk, its centre 57 cm above the floor, one face to the robot |
| 0 to 1.6 s | leans in, arms come up beside the box | keeps it there |
| 1.6 to 2.2 s | hands close | keeps it there |
| 2.2 to 3.0 s | squeezes, stands still | lets go at about 2.7 s, when both hands press |
| 3 to 6 s | carries it | walks beside it, hands near the box |
| 7 to 11 s | stands still with the box | takes hold of the box again |
| 11 s | Walking mode takes over and **the arms let go** | must already have the box |

With `--seconds 3` the arms let go about 5 s after `r`, so take the box back before that.

## D. E-STOP at once if

- a joint buzzes, knocks or shakes;
- a foot slides or rolls on its edge;
- the box pushes against the head or gets stuck between an arm and the chest;
- anyone's hand is between the box and the robot;
- anyone feels unsure.

The software also stops by itself: a lean over 0.6 rad or no robot state for 0.5 s switches the motors to Damping. The
robot then goes limp and **drops the box**.

## E. OptiTrack (only to measure)

The policy doesn't use OptiTrack. It measures where the robot and the box went. Names of menus differ
between Motive versions, and we don't know yet which one the lab has.

1. **Clear and mask.** Take shiny things out of the area, open Motive, open the Calibration pane, mask what still shines.
2. **Wand.** Choose the exact wand you hold: a wrong wand size scales every measurement. Wave it through the whole area
   until each camera has enough samples (Motive shows it; its guide says 1,000 to 4,000), calculate, apply.
3. **Floor.** Put the calibration square flat on the floor where you want the origin, and set the ground plane. Its long
   leg is +Z, its short leg +X, and Y points up.
4. **Markers.** At least 3 per body, better 4 or more, unevenly placed so that no two sides look alike. On the box: not
   on the two side faces, where the hands press. On the robot: on the trunk, where the arms don't hide them.
5. **Rigid bodies.** Select the box's markers, Ctrl+T, name it `box`. The same for `trunk`. Lift the box: `box` must follow.
6. **Pivots.** Move each body's pivot to about the middle of the trunk and of the box: the comparison below uses them.
7. **Record.** Start recording at least 2 s before you press `r`, stop when the robot has given the box back.
8. **Export** the take as CSV: header on, rotation type quaternion, global (world) coordinates, axes as Motive has them (Y up),
   rigid bodies included.
9. **Compare with the plan:**

       python training/box_track.py recording.csv training/policies/box_carry

   It prints how far the robot was off its path, how far it walked and turned, and how much the box moved in its hands.
   It has only been tried on made-up recordings, so check the first real one by eye: the trunk should end about 0.8 m from its
   start (0.75 m in simulation) and turn about 30 degrees to the right.
10. **Live data, only if you need it.** Settings > Streaming: enable NatNet, Local Interface = the network the other
   computer is on (not Loopback), Up Axis = Z. Ports are 1510 (command) and 1511 (data).

Motive's own pages: [calibration](https://docs.optitrack.com/motive/calibration),
[rigid bodies](https://docs.optitrack.com/motive/rigid-body-tracking),
[streaming](https://docs.optitrack.com/motive-ui-panes/settings/settings-streaming).

## F. When the real box is known

- Inside 12 to 24 cm, 0.5 to 2 kg: nothing to do. To test exactly that box, set `BOX_KG`, `BOX_FRICTION` and `BOX_SIZE` at
  the top of `lindy_box_check.py` and `object_half` (half the edges, m) in `motion.npz`.
- Outside: train again. The size is `BOX_SCALE` in `ball_gap.py` and the ranges are `BOX_SIZE`, `BOX_KG` and `BOX_FRICTION`
  in `box_env.py`, in the training code (not in this repo).

## Where it comes from

A person carrying a box (OMOMO clip `sub3_largebox_003`), put on the T1 with
[HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget), the footwork remade, a hand-over added before it and a stop
after it. The policy learned to follow it in MuJoCo with a simulated box. `check.json` has the result of every check run.
