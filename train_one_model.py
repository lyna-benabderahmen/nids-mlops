"""Train the CI decision tree on the dataset named by the checked-out DVC pointer."""

import hashlib
import os
import subprocess
from pathlib import Path

import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data.preprocess import LABEL, add_split, clean, select_columns

ROOT = Path(__file__).resolve().parent


def main():
    dataset = ROOT / "data" / "dataset.csv"
    pointer = yaml.safe_load(dataset.with_suffix(".csv.dvc").read_text())["outs"][0]
    with dataset.open("rb") as stream:
        digest = hashlib.file_digest(stream, "md5").hexdigest()
    if digest != pointer["md5"]:
        raise ValueError("Dataset checksum does not match data/dataset.csv.dvc.")

    config = yaml.safe_load((ROOT / "params.yaml").read_text())
    split = config["split"]
    frame = clean(pd.read_csv(dataset), drop_duplicates=False)
    if "split" not in frame:
        frame = add_split(frame, split["test_size"], split["random_state"], split["stratify"])
    if not frame["split"].isin(["train", "test"]).all():
        raise ValueError("Dataset split must contain train and test labels.")
    labels = frame[LABEL]
    # The binary export retains original labels for exploration and puts the class in target.
    if "target" in frame and frame["target"].equals(labels.ne("BENIGN").astype(frame["target"].dtype)):
        labels = labels.where(labels.eq("BENIGN"), "ATTACK")
    mask = frame["split"].eq("train")
    features = select_columns(frame, drop_constant=False).drop(columns=LABEL).select_dtypes("number")
    if not mask.any() or mask.all() or labels[mask].nunique() < 2:
        raise ValueError("Training needs at least two classes and a nonempty held-out split.")
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        DecisionTreeClassifier(max_depth=config["model"]["max_depth"],
                               random_state=split["random_state"], class_weight="balanced"),
    )
    model.fit(features[mask], labels[mask])
    predictions = model.predict(features[~mask])
    tags = subprocess.run(["git", "tag", "--points-at", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.split()
    records = sorted((ROOT / "versions").glob("v*.json"), key=lambda path: tuple(
        int(part) for part in path.stem[1:].split(".")))
    version = ", ".join(tags) if tags else (records[-1].stem if records else "unlabelled")
    version = os.environ.get("DATASET_VERSION") or version
    print(f"Dataset version {version} | DVC MD5 {digest}")
    print(f"Training rows {mask.sum():,} | held-out rows {(~mask).sum():,}")
    print(f"Accuracy {accuracy_score(labels[~mask], predictions):.6f}")
    print(f"Macro F1 {f1_score(labels[~mask], predictions, average='macro', zero_division=0):.6f}")


if __name__ == "__main__":
    main()
