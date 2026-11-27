"""Create and publish the initial v1.0 pointer and dataset."""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

from src.versioning.version_data import DATA, ROOT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remote", type=Path, default=ROOT.parent / "dvc-storage")
    args = parser.parse_args()
    remote = args.remote.resolve()
    if remote.is_relative_to(ROOT):
        parser.error("DVC remote must be outside the project repository.")
    if not DATA.exists():
        parser.error("Create data/dataset.csv from the labeled source CSVs first.")
    if run(["git", "tag", "-l", "v1.0"], check=False).stdout.strip():
        parser.error("v1.0 already exists.")
    frame = pd.read_csv(DATA)
    if frame.empty or "Label" not in frame.columns.str.strip():
        parser.error("Initial dataset must be a nonempty labeled CSV.")
    if run(["git", "rev-parse", "--show-toplevel"], check=False).stdout.strip().replace("\\", "/").lower() != ROOT.as_posix().lower():
        run(["git", "init", "-b", "main"])
    if not (ROOT / ".dvc").exists():
        run(["dvc", "init"])
    run(["dvc", "remote", "add", "-d", "-f", "localremote", os.path.relpath(remote, ROOT)])
    run(["dvc", "add", "data/dataset.csv"])
    record = {"tag": "v1.0", "message": "Initial labeled flow dataset", "rows": len(frame),
              "columns": len(frame.columns), "params": {"source": "CIC-IDS2017",
              "sampler": "src/data/make_dataset.py", "config": "params.yaml"}}
    directory = ROOT / "versions"
    directory.mkdir(exist_ok=True)
    (directory / "v1.0.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    run(["dvc", "push", "data/dataset.csv.dvc"])
    run(["git", "add", "-A"])
    run(["git", "commit", "-m", "v1.0: Initialise course project and dataset"])
    run(["git", "tag", "-a", "v1.0", "-m", record["message"]])
    print(f"v1.0: {len(frame):,} rows × {len(frame.columns)} columns")


if __name__ == "__main__":
    main()

