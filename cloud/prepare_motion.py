"""Download a retargeted G1 walking clip (LAFAN1), optionally trim it, and convert it to .npz.

Usage (run from the repo root):
  python cloud/prepare_motion.py motions --stats              # per-second base speed, to pick a steady-walk window
  python cloud/prepare_motion.py motions --start 900 --frames 600   # trim, then convert
  python cloud/prepare_motion.py motions                      # convert the full clip
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
FPS = 30  # LAFAN1 frame rate

ap = argparse.ArgumentParser()
ap.add_argument("out_dir", nargs="?", default="motions")
ap.add_argument("--clip", default="walk", help="substring to match in G1 file names")
ap.add_argument("--start", type=int, default=0, help="first frame to keep")
ap.add_argument("--frames", type=int, default=0, help="number of frames to keep (0 = all)")
ap.add_argument("--stats", action="store_true", help="print per-second planar base speed and exit")
args = ap.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)

files = HfApi().list_repo_files(REPO, repo_type="dataset")
matches = sorted(f for f in files if f.startswith("g1/") and args.clip.lower() in f.lower() and f.endswith(".csv"))
print("Matching G1 clips:", matches)
assert matches, "No matching G1 CSVs. Check the dataset page for current file names."

csv_path = Path(hf_hub_download(REPO, matches[0], repo_type="dataset", local_dir=str(out_dir / "raw")))
lines = csv_path.read_text().splitlines()
header = [lines[0]] if any(c.isalpha() for c in lines[0]) else []
rows = lines[len(header):]
print(f"{csv_path.name}: {len(rows)} frames = {len(rows) / FPS:.1f} s at {FPS} fps")

if args.stats:
    xy = np.array([[float(v) for v in r.split(",")[:2]] for r in rows])
    print("second | planar base speed (CSV units per second; units not verified)")
    for s in range(0, len(xy) - FPS, FPS):
        print(f"{s // FPS:6d} | {np.linalg.norm(xy[s + FPS] - xy[s]):8.3f}")
    sys.exit(0)

end = args.start + args.frames if args.frames else len(rows)
kept = rows[args.start:end]
stem = csv_path.stem + (f"_f{args.start}_{len(kept)}" if args.frames or args.start else "")
trimmed = out_dir / f"{stem}.csv"
trimmed.write_text("\n".join(header + kept) + "\n")
npz_path = out_dir / f"{stem}.npz"

subprocess.run(
    [sys.executable, "-m", "mujoco_playground.tasks.whole_body.tracking.csv_to_npz",
     f"--input_csv={trimmed}", f"--output_npz={npz_path}"],
    check=True,
)
print("Wrote", npz_path, f"({len(kept)} frames = {len(kept) / FPS:.1f} s)")
