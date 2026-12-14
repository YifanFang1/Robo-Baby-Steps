"""Download a retargeted G1 walking clip (LAFAN1) and convert it to the .npz the tracking task needs.

Usage: python cloud/prepare_motion.py [output_dir]
Lists the G1 walking files in the dataset, picks the first match, downloads it, converts it.
"""
import subprocess
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "lvhaidong/LAFAN1_Retargeting_Dataset"
out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "motions")
out_dir.mkdir(parents=True, exist_ok=True)

files = HfApi().list_repo_files(REPO, repo_type="dataset")
walks = sorted(f for f in files if f.startswith("g1/") and "walk" in f.lower() and f.endswith(".csv"))
print("G1 walking clips found:", walks)
assert walks, "No G1 walking CSVs found. Check the dataset page for current file names."

csv_path = hf_hub_download(REPO, walks[0], repo_type="dataset", local_dir=str(out_dir / "raw"))
npz_path = out_dir / (Path(walks[0]).stem + ".npz")

subprocess.run(
    [sys.executable, "-m", "mujoco_playground.tasks.whole_body.tracking.csv_to_npz",
     f"--input_csv={csv_path}", f"--output_npz={npz_path}"],
    check=True,
)
print("Wrote", npz_path)
