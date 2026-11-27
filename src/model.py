"""Train and log intrusion classifiers using a held-out split."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data.preprocess import LABEL, add_split, clean, outlier_mask, select_columns

ROOT = Path(__file__).resolve().parents[1]
DB_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
MODEL_PATH = ROOT / "models" / "nids.joblib"
EXPERIMENT = "CIC-IDS2017"


def train(raw, cfg, model_name, max_depth, source):
    columns = cfg.get("columns")
    frame = clean(raw)
    # Choose the split before learning any imputation values or constant columns.
    frame = select_columns(frame, False, columns)
    if cfg["missing"] == "drop":
        frame = frame.dropna().reset_index(drop=True)
    if cfg["encoding"] == "binary":
        frame[LABEL] = frame[LABEL].where(frame[LABEL].eq("BENIGN"), "ATTACK")
    frame = add_split(frame, cfg["test_size"], cfg["seed"], cfg["stratify"])
    train_data = frame.loc[frame.split.eq("train")].drop(columns="split")
    test_data = frame.loc[frame.split.eq("test")].drop(columns="split")
    train_data = train_data.loc[~outlier_mask(train_data, cfg.get("outliers", "none"), cfg.get("cutoff", 1.5))]
    if test_data.empty or train_data[LABEL].nunique() < 2:
        raise ValueError("Training needs two training classes and a nonempty test split.")
    train_data = select_columns(train_data, cfg["drop_constant"])
    x_train = train_data.drop(columns=LABEL)
    x_test = test_data[x_train.columns]
    y_train, y_test = train_data[LABEL], test_data[LABEL]
    numeric = x_train.select_dtypes("number").columns.tolist()
    categorical = [col for col in x_train if col not in numeric]
    method = cfg["missing"]
    # Forward fill is order-dependent. For independent inference rows, fit a
    # most-frequent fallback on training data rather than using adjacent test rows.
    strategy = method if method in {"mean", "median"} else "most_frequent"
    imputer = (KNNImputer(n_neighbors=cfg.get("neighbors", 5), keep_empty_features=True) if method == "knn"
               else SimpleImputer(strategy="constant", fill_value=0) if method == "zero"
               else SimpleImputer(strategy=strategy, keep_empty_features=True))
    scaler = {"standard": StandardScaler(), "min-max": MinMaxScaler()}.get(cfg.get("scaling"))
    if scaler is None:
        scaler = StandardScaler() if model_name == "Logistic Regression" else "passthrough"
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", imputer), ("scale", scaler)]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                                  ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=max_depth, class_weight="balanced", random_state=cfg["seed"]),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=cfg["seed"]),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=max_depth,
                                                 class_weight="balanced", random_state=cfg["seed"], n_jobs=-1),
    }
    model = Pipeline([("preprocess", prep), ("classifier", models[model_name])])
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    majority = np.repeat(y_train.mode().iloc[0], len(y_test))
    labels = sorted(set(y_train) | set(y_test))
    report = pd.DataFrame(classification_report(y_test, pred, labels=labels,
                          output_dict=True, zero_division=0)).T
    matrix = pd.DataFrame(confusion_matrix(y_test, pred, labels=labels), index=labels, columns=labels)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "macro_f1": f1_score(y_test, pred, labels=labels, average="macro", zero_division=0),
        "majority_baseline_accuracy": accuracy_score(y_test, majority),
    }
    digest = hashlib.sha256(pd.util.hash_pandas_object(raw, index=False).values.tobytes()).hexdigest()
    mlflow.set_tracking_uri(DB_URI)
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    experiment_id = (experiment.experiment_id if experiment else
                     mlflow.create_experiment(EXPERIMENT, artifact_location="./mlartifacts/nids"))
    with mlflow.start_run(experiment_id=experiment_id, run_name=model_name) as run:
        mlflow.log_params({"model": model_name, "max_depth": max_depth, "source": source,
                           "data_hash": digest, "train_rows": len(x_train), "test_rows": len(x_test),
                           "missing": method, "numeric_model_imputation": type(imputer).__name__,
                           "seed": cfg["seed"], "test_size": cfg["test_size"], "encoding": cfg["encoding"],
                           "stratify": cfg["stratify"], "drop_constant": cfg["drop_constant"],
                           "scaling": type(scaler).__name__ if scaler != "passthrough" else scaler,
                           "outlier_filter": cfg.get("outliers", "none"), "outlier_cutoff": cfg.get("cutoff", 1.5)})
        mlflow.log_metrics(metrics)
        mlflow.log_dict({"columns": x_train.columns.tolist(), "categorical": categorical}, "schema.json")
        mlflow.log_text(report.to_csv(), "classification_report.csv")
        mlflow.log_text(matrix.to_csv(), "confusion_matrix.csv")
        from matplotlib.figure import Figure
        import seaborn as sns

        fig = Figure(figsize=(10, 8), layout="constrained")
        axis = fig.subplots()
        sns.heatmap(matrix, cmap="Blues", ax=axis, cbar=True)
        axis.set(xlabel="Predicted label", ylabel="Actual label")
        mlflow.log_figure(fig, "confusion_matrix.png")
        from mlflow.models import infer_signature

        example = x_train.head(5).astype(dict.fromkeys(numeric, "float64"))
        signature = infer_signature(example, model.predict(example))
        # The allowlist applies only to estimators fitted in this function.
        trusted_types = ["numpy.dtype"]
        if model_name in {"Decision Tree", "Random Forest"}:
            trusted_types.append("sklearn.tree._tree.Tree")
        mlflow.sklearn.log_model(model, name="model", signature=signature,
                                skops_trusted_types=trusted_types,
                                pip_requirements=["scikit-learn==1.7.2", "pandas==2.3.3", "numpy==2.3.5", "scipy==1.16.3"])
        run_id = run.info.run_id
    MODEL_PATH.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=MODEL_PATH.parent, suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        joblib.dump({"model": model, "columns": x_train.columns.tolist(), "numeric": numeric,
                     "run_id": run_id, "source": source}, temporary)
        temporary.replace(MODEL_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    return metrics, report, matrix, run_id


def predict(frame):
    bundle = joblib.load(MODEL_PATH)
    frame = frame.copy()
    frame.columns = frame.columns.str.strip()
    missing = set(bundle["columns"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model features: {', '.join(sorted(missing))}")
    frame = frame[bundle["columns"]].copy()
    for col in bundle["numeric"]:
        frame[col] = pd.to_numeric(frame[col], errors="raise").replace([np.inf, -np.inf], np.nan)
    return pd.DataFrame({"prediction": bundle["model"].predict(frame),
                         "confidence": bundle["model"].predict_proba(frame).max(axis=1)}), bundle["run_id"]
