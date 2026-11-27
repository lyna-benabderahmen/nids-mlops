"""Emit train.csv and test.csv from the DVC preprocessing stage."""
import json
from pathlib import Path

import pandas as pd
import yaml

from src.data.preprocess import add_split


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "params.yaml").read_text())
    output = root / config["data"]["processed_dir"]
    overrides = yaml.safe_load((root / "config.yaml").read_text()) or {}
    split = {**config["split"], **overrides.get("split", {})}
    dataset = pd.read_csv(output / "train_dataset.csv")
    dataset = add_split(dataset, split["test_size"], split["random_state"], split["stratify"])
    for name in ("train", "test"):
        dataset.loc[dataset.split.eq(name)].drop(columns="split").to_csv(output / f"{name}.csv", index=False)

    counts = dataset.split.value_counts()
    (output / "metrics.json").write_text(json.dumps({
        "rows": len(dataset), "train_rows": int(counts.get("train", 0)),
        "test_rows": int(counts.get("test", 0)),
        "missing_cells": int(dataset.isna().sum().sum()),
    }, indent=2) + "\n")
