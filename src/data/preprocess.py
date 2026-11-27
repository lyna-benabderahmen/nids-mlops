"""Clean flow records and apply reproducible dashboard transformations."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

LABEL = "Label"
RESERVED = {LABEL, "target", "split"}


def clean(df, drop_duplicates=True, clip_infinite=True):
    df = df.copy()
    df.columns = df.columns.str.strip()
    if df.columns.has_duplicates or LABEL not in df:
        raise ValueError("CSV needs unique column names and a Label column.")
    df[LABEL] = df[LABEL].astype("string").str.strip().replace("", pd.NA)
    df = df.dropna(subset=[LABEL])
    duplicated_header = "Fwd Header Length.1"
    if duplicated_header in df and "Fwd Header Length" in df:
        if df[duplicated_header].equals(df["Fwd Header Length"]):
            df = df.drop(columns=duplicated_header)
    if clip_infinite:
        df = df.replace([np.inf, -np.inf], np.nan)
    return (df.drop_duplicates() if drop_duplicates else df).reset_index(drop=True)


def handle_missing(df, strategy="median", neighbors=5):
    df = df.copy()
    features = [c for c in df if c not in RESERVED]
    num = df[features].select_dtypes("number").columns
    if strategy == "drop":
        return df.dropna(subset=features)
    if strategy == "knn":
        from sklearn.impute import KNNImputer

        if len(num):
            df[num] = KNNImputer(n_neighbors=neighbors, keep_empty_features=True).fit_transform(df[num])
    elif strategy == "ffill":
        df[features] = df[features].ffill()
    elif strategy in {"mean", "median"}:
        df[num] = df[num].fillna(getattr(df[num], strategy)())
    elif strategy == "zero":
        df[num] = df[num].fillna(0)
    elif strategy != "mode":
        raise ValueError(f"Unknown imputation method: {strategy}")
    for col in features:
        if df[col].isna().any():
            modes = df[col].mode()
            fallback = 0 if col in num else "Missing"
            df[col] = df[col].fillna(modes.iloc[0] if len(modes) else fallback)
    return df


def select_columns(df, drop_constant=True, keep=None):
    features = [c for c in df if c not in RESERVED and not c.startswith("target_") and (not keep or c in keep)]
    if drop_constant:
        features = [c for c in features if df[c].nunique(dropna=True) > 1]
    if not features:
        raise ValueError("Select at least one usable feature or turn off constant column removal.")
    return df[features + [LABEL]].copy()


def encode(df, mode):
    df = df.copy()
    if mode == "binary":
        df["target"] = df[LABEL].ne("BENIGN").astype(int)
    elif mode != "none":
        if mode not in {"multiclass", "ordinal", "one-hot", "frequency"}:
            raise ValueError(f"Unknown encoding: {mode}")
        labels = sorted(df[LABEL].unique())
        if mode == "one-hot":
            return df.join(pd.get_dummies(df[LABEL], prefix="target", dtype=int))
        if mode == "frequency":
            df["target"] = df[LABEL].map(df[LABEL].value_counts(normalize=True)).astype(float)
        else:
            df["target"] = df[LABEL].map({label: i for i, label in enumerate(labels)}).astype(int)
    return df


def add_split(df, test_size=0.2, seed=42, stratify=True):
    df = df.copy()
    df["split"] = "train"
    if not test_size or df.empty:
        return df
    if not 0 < test_size < 1:
        raise ValueError("Test fraction must be between zero and one.")
    if stratify:
        # Allocate within each class so singleton labels remain in training.
        for _, group in df.groupby(LABEL, sort=True):
            if len(group) >= 2:
                count = min(len(group) - 1, max(1, round(len(group) * test_size)))
                df.loc[group.sample(n=count, random_state=seed).index, "split"] = "test"
    elif len(df) >= 2:
        df.loc[df.sample(frac=test_size, random_state=seed).index, "split"] = "test"
    return df


def outlier_mask(frame, method="none", cutoff=1.5):
    if method == "none":
        return pd.Series(False, index=frame.index)
    features = frame.select_dtypes("number")
    if method == "iqr":
        low, high = features.quantile(.25), features.quantile(.75)
        spread = (high - low).replace(0, np.nan)
        floor, ceiling = low - cutoff * spread, high + cutoff * spread
    elif method == "zscore":
        center, spread = features.mean(), features.std().replace(0, np.nan)
        floor, ceiling = center - cutoff * spread, center + cutoff * spread
    else:
        raise ValueError(f"Unknown outlier method: {method}")
    return ((features < floor) | (features > ceiling)).any(axis=1)


def scale_numeric(frame, method):
    if method == "none" or frame.empty:
        return frame
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    frame = frame.copy()
    numeric = frame.select_dtypes("number").columns
    if len(numeric):
        scaler = StandardScaler() if method == "standard" else MinMaxScaler()
        frame[numeric] = scaler.fit_transform(frame[numeric])
    return frame


def transform(df, cfg):
    df = clean(df, cfg.get("drop_duplicates", True), cfg.get("clip_infinite", True))
    df = select_columns(df, cfg.get("drop_constant", True), cfg.get("columns"))
    df = handle_missing(df, cfg.get("missing", "median"), cfg.get("neighbors", 5))
    df = df.loc[~outlier_mask(df, cfg.get("outliers", "none"), cfg.get("cutoff", 1.5))]
    df = scale_numeric(df, cfg.get("scaling", "none")).reset_index(drop=True)
    df = encode(df, cfg.get("encoding", "ordinal"))
    return add_split(df, cfg.get("test_size", .2), cfg.get("seed", 42), cfg.get("stratify", True))


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    config = yaml.safe_load((root / "params.yaml").read_text())
    overrides = yaml.safe_load((root / "config.yaml").read_text()) or {}
    data = config["data"]
    raw = pd.read_csv(root / data["raw_file"])
    output = root / data["processed_dir"] / "train_dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    transform(raw, {**config["preprocess"], **overrides.get("preprocess", {}), "test_size": 0}).drop(columns="split").to_csv(output, index=False)



