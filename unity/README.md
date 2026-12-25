# Unity replay

Shows the trained walking policy in Unity. The physics is MuJoCo's: `export_replay.py` runs
the policy, records every body pose at 50 Hz, and Unity plays the recording back.

1. From the repo root: `python unity/export_replay.py` (writes two files to `runs/unity/`).
2. In a Unity 6 project (Universal 3D template), copy `unity/G1Replay/` into `Assets/`, then
   copy `runs/unity/*.bytes` into `Assets/G1Replay/`.
3. Unity menu **G1 > Create Replay Scene**, then press Play.

To record a different walk, pass `--script "vx,vy,turn_rate:seconds; ..."` and copy the
`.bytes` files again.

The G1 meshes come from Unitree via MuJoCo Menagerie; see the license in its `unitree_g1` folder.
