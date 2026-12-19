# T1-app

The control app for Lindy (our Booster T1): the phone web app, the laptop launcher window, Bluetooth Wi-Fi
setup, and "Add policy...". Everything is in [`app/`](app/); start with [`app/README.md`](app/README.md).

This is the `app/` folder of [Real_Steel_x_Booster_T1](https://github.com/NAN45H1/Real_Steel_x_Booster_T1),
copied here with its git history (up to PR 41, 2026-12-19). The app still runs from that repo's layout: it
expects `training/` (policy runners, simulator, checks) and `inspire_hand_ros2/` (hand drivers) next to
`app/`, and the launcher sends all three to Lindy. Run it from a Real_Steel_x_Booster_T1 checkout.

Policy weights are never in this repo.
