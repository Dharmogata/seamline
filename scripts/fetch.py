"""Download the public pitch data. About 2 GB on disk, of which 670 MB is used."""
import argparse, subprocess, zipfile
from pathlib import Path

a = argparse.ArgumentParser(); a.add_argument("--to", default="data/source"); a = a.parse_args()
to = Path(a.to); to.mkdir(parents=True, exist_ok=True)
for repo, name in [("https://github.com/lancebroz/mlb-pitcher-data", "pitches"), ("https://github.com/cdalzell/Lahman", "lahman_repo")]:
    if not (to / name).exists():
        subprocess.run(["git", "clone", "--depth", "1", repo, str(to / name)], check=True)
if not (to / "baseballdatabank-master").exists():
    zipfile.ZipFile(to / "lahman_repo/source-data/baseballdatabank-master.zip").extractall(to)
print("ready:", to)
