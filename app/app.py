"""Explore, transform, version and classify labeled network-flow records."""
import subprocess
import hashlib
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from src.data.preprocess import LABEL, transform
from src.model import MODEL_PATH, predict, train
from src.versioning.version_data import DATA, version_ref, request_training, publish_saved, pending_file, retry_publish, list_versions, load_version, run, version_data

st.set_page_config(page_title="Network Intrusion Detection", layout="wide")
config = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))


@st.cache_data
def tagged_data(tag):
    return load_version(tag)


@st.cache_data
def apply_options(frame, options):
    return transform(frame, options)


def histogram(values, edges):
    counts, _ = np.histogram(values.dropna(), bins=edges)
    return pd.DataFrame({"from": edges[:-1], "to": edges[1:], "rows": counts})


def plot_hist(values, edges, y_max=None):
    y = alt.Y("rows:Q", title="Flows")
    if y_max:
        y = y.scale(domain=[0, y_max])
    chart = alt.Chart(histogram(values, edges)).mark_bar(color="#1172c2").encode(
        x=alt.X("from:Q", title=values.name, bin="binned",
                scale=alt.Scale(domain=[float(edges[0]), float(edges[-1])])),
        x2="to:Q", y=y, tooltip=["from", "to", "rows"],
    )
    display_chart(chart)


def invalid_rate(frame):
    return float(frame.isna().to_numpy().mean()) if frame.size else 0.0


def display_chart(chart):
    chart = chart.configure(font="Times New Roman").configure_axis(
        labelFont="Times New Roman", titleFont="Times New Roman"
    ).configure_legend(labelFont="Times New Roman", titleFont="Times New Roman")
    st.altair_chart(chart, width="stretch")


versions = list_versions()
st.html("""
<style>
.block-container {padding-top:3.8rem;max-width:1480px}
[data-testid="stSidebar"] {border-right:1px solid #075ba1}
[data-testid="stMetric"] {border-bottom:2px solid #1172c2;padding:8px 0}
[data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;font-weight:600}
[data-testid="stSidebar"] :is(h2,h3) {color:#c8f7ff}
[data-testid="stMetricValue"] {color:#075da6}
.stTabs [role="tab"][aria-selected="true"] {color:#065ca6}
.stTabs [role="tablist"] {gap:1.2rem;overflow-x:auto}
.stTabs [role="tab"] {height:3.4rem;font-weight:600}
.flowhead {background:#1172c2;color:white;padding:26px 30px;border-radius:14px;
display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:16px}
.flowhead small {font:600 14px "Times New Roman", Times, serif;letter-spacing:2px;color:#ffffff}
.flowhead h1 {font:650 clamp(24px,3vw,42px) "Times New Roman", Times, serif;letter-spacing:0;color:#c8f7ff;padding:8px 0 0}
</style>
<div class="flowhead"><div><small>NIDS &nbsp; / &nbsp; NETWORK FLOW LAB</small>
<h1>Network intrusion detection</h1></div>
<svg width="220" height="66" viewBox="0 0 220 66" aria-hidden="true">
<path stroke="#60a6de" d="M0 16H220M0 33H220M0 50H220"/>
<path fill="none" stroke="#c8f7ff" stroke-width="3" stroke-linejoin="round"
d="M0 35H26L34 24L43 43L51 35H77L87 6L98 61L108 27L116 35H147L156 19L166 46L174 35H212"/>
<circle cx="212" cy="35" r="5" fill="#c8f7ff"/></svg></div>
""")
with st.sidebar:
    st.subheader("Dataset source")
    uploaded = st.file_uploader("Upload labeled flow CSV", type="csv")
    st.page_link("https://github.com/lyna-benabderahmen/nids-mlops/actions", label="GitHub Actions", icon=":material/open_in_new:")
    st.divider()
try:
    if uploaded:
        content = uploaded.getvalue()
        source = uploaded.name + " (" + hashlib.sha256(content).hexdigest()[:12] + ")"
        try:
            base = pd.read_csv(io.BytesIO(content))
        except UnicodeDecodeError:
            base = pd.read_csv(io.BytesIO(content), encoding="latin1")
    elif any(item["tag"] == "v1.0" for item in versions):
        base, source = tagged_data("v1.0"), "v1.0"
    elif DATA.exists():
        base, source = pd.read_csv(DATA), "local dataset"
    else:
        st.info("Upload a labeled flow CSV or create the initial v1.0 dataset using the README.")
        st.stop()
    base.columns = base.columns.str.strip()
    if LABEL not in base or base.columns.has_duplicates or base.empty:
        raise ValueError("Provide a nonempty CSV with unique column names and a Label column.")
except (RuntimeError, ValueError, OSError) as exc:
    st.error(str(exc))
    st.stop()

st.sidebar.caption(f"Dataset source • {source}")
safe = base.replace([np.inf, -np.inf], np.nan)
numeric = safe.select_dtypes("number").drop(columns=LABEL, errors="ignore")
raw, viz, edit, compare, model_tab, history, pipeline_tab = st.tabs([
    "Overview", "Explore", "Clean & save",
    "Before vs After", "Model & Predict", "Versions & publish", "DVC pipeline",
])

with raw:
    a, b, c, d = st.columns(4)
    d.metric("Saved versions", len(versions))
    a.metric("Rows", f"{len(base):,}")
    b.metric("Columns", len(base.columns))
    c.metric("Infinite cells", int((safe.isna() & base.notna()).sum().sum()))
    st.subheader("Traffic by label")
    distribution = base[LABEL].fillna("Unknown").value_counts().head(10).rename_axis("Label").reset_index(name="Flows")
    bars = alt.Chart(distribution).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=230)),
        x=alt.X("Flows:Q", title=None, axis=alt.Axis(format="~s")),
        color=alt.condition(alt.datum.Label == "BENIGN", alt.value("#1172c2"), alt.value("#ef7439")),
        tooltip=["Label", alt.Tooltip("Flows:Q", format=",")],
    ).properties(height=max(90, 31 * len(distribution)))
    display_chart(bars)
    st.subheader("Flow preview")
    st.dataframe(base.head(20), hide_index=True, height=315)
    st.subheader("Column quality")
    st.dataframe(pd.DataFrame({"Dtype": base.dtypes.astype(str), "Null count": base.isna().sum()}))

with viz:
    grouping = st.selectbox("Target or grouping column", [LABEL, *[c for c in base if c != LABEL]])
    counts = base[grouping].value_counts()
    if not counts.empty:
        st.bar_chart(counts.head(20))
        st.caption(f"{counts.index[0]} is the most common value, with {counts.iloc[0]:,} rows. Up to 20 groups are shown.")
    if not numeric.empty:
        feature = st.selectbox("Numeric feature", numeric.columns)
        vals = numeric[feature].dropna()
        if not vals.empty:
            plot_hist(vals, np.histogram_bin_edges(vals, bins=30))
            st.caption(f"Median {vals.median():.3g}, with values from {vals.min():.3g} to {vals.max():.3g}.")
        corr_cols = st.multiselect("Correlation features", numeric.columns,
                                  default=list(numeric.columns[:min(5, len(numeric.columns))]), max_selections=12)
        if len(corr_cols) >= 2:
            corr = numeric[corr_cols].corr()
            cells = corr.rename_axis("Feature").reset_index().melt("Feature", var_name="Compared with", value_name="Correlation")
            chart = alt.Chart(cells).mark_rect().encode(
                x="Feature:N", y="Compared with:N",
                color=alt.Color("Correlation:Q", scale=alt.Scale(domain=[-1, 1], scheme="redblue")),
                tooltip=["Feature", "Compared with", "Correlation"],
            )
            display_chart(chart)
            pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), 1)).stack()
            if pairs.empty:
                st.caption("The selected columns have no measurable pairwise correlation.")
            else:
                first, second = pairs.abs().idxmax()
                st.caption(f"{first} and {second} have the strongest selected correlation ({corr.loc[first, second]:.2f}).")
        group_data = pd.DataFrame({"group": base[grouping], "value": numeric[feature]})
        means = group_data[group_data.group.isin(counts.head(12).index)].groupby("group").value.mean().dropna()
        if not means.empty:
            st.bar_chart(means)
            st.caption(f"Among the most common groups, {means.idxmax()} has the highest mean {feature} ({means.max():.3g}).")
        if not vals.empty:
            chunks = numeric[feature].groupby(np.arange(len(base)) // max(1, len(base) // 40)).median().dropna()
            st.line_chart(chunks.rename("Median").rename_axis("File row block"))
            st.caption(f"Block medians range from {chunks.min():.3g} to {chunks.max():.3g} in file order. A sampled file has shuffled rows.")

with edit:
    with st.sidebar:
        st.header("Pipeline parameters")
        encoding = st.selectbox("Target encoding", ["ordinal", "one-hot", "frequency", "binary", "none"])
        missing = st.selectbox("Missing values", ["median", "mean", "mode", "knn", "ffill", "zero", "drop"])
        drop_constant = st.checkbox("Drop constant columns", value=config["preprocess"]["drop_constant"])
        keep = st.multiselect("Features to keep (empty keeps all)", [col for col in base if col != LABEL])
        test_size = st.slider("Test fraction", .05, .50, config["split"]["test_size"], .05)
        with st.expander("Scaling and outliers"):
            neighbors = st.number_input("KNN neighbors", 1, 20, 5, disabled=missing != "knn")
            scaling = st.selectbox("Scale cleaned numeric features", ["none", "standard", "min-max"])
            outliers = st.selectbox("Outlier filter", ["none", "iqr", "zscore"])
            cutoff = st.number_input("Outlier cutoff", .5, 10.0, 1.5 if outliers == "iqr" else 3.0,
                                     .5, disabled=outliers == "none", key=f"outlier-cutoff-{outliers}")

    cfg = dict(encoding=encoding, missing=missing, drop_constant=drop_constant, columns=keep or None,
               neighbors=neighbors, scaling=scaling, outliers=outliers, cutoff=cutoff,
               test_size=test_size, seed=config["split"]["random_state"], stratify=config["split"]["stratify"])
    try:
        cleaned = apply_options(base, cfg)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if cleaned.empty:
        st.warning("The selected transformations removed every row.")
    a, b, c, d = st.columns(4)
    a.metric("Rows", len(cleaned), len(cleaned) - len(base))
    b.metric("Missing rate", f"{invalid_rate(cleaned):.2%}")
    c.metric("Most common label share", f"{cleaned[LABEL].value_counts(normalize=True).max():.1%}")
    d.metric("Test rows", int(cleaned.split.eq("test").sum()))
    st.dataframe(cleaned.head(15))
    if not any(item["tag"] == "v1.0" for item in versions):
        st.info("Create v1.0 first using the README to enable saving.")
    highest = max((int(item["tag"].split(".")[1]) for item in versions if item["tag"].startswith("v1.")), default=0)
    tag = st.text_input("Version tag", value=f"v1.{highest + 1}", key=f"tag-{highest}")
    features = sum(col not in {LABEL, "target", "split"} and not col.startswith("target_") for col in cleaned)
    message = st.text_input("Commit message", value=f"{missing} imputation, {encoding} encoding, {features} features, {cfg['test_size']:.0%} test")
    github = run(["git", "remote", "get-url", "origin"], check=False).stdout.strip().removesuffix(".git").replace("git@github.com:", "https://github.com/")
    if saved := st.session_state.pop("published_tag", None):
        st.success(f"{saved} published to Azure and GitHub. [View tag]({github}/tree/{saved})  |  [Check training]({github}/actions)")
    pending = pending_file().exists()
    if pending:
        st.warning("A dataset is waiting for GitHub publication.")
        if st.button("Retry GitHub push"):
            try:
                st.session_state["published_tag"] = retry_publish()
                st.rerun()
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(str(exc))
    st.caption("Saving uploads the dataset to Azure and pushes main and the version tag to GitHub Actions.")
    if st.button("Save as new version", disabled=pending or cleaned.empty or not any(item["tag"] == "v1.0" for item in versions)):
        try:
            record = version_data(cleaned, tag.strip(), message.strip(), {**cfg, "source": source})
            st.session_state["published_tag"] = record["tag"]
            st.rerun()
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(str(exc))

with compare:
    before, after = st.columns(2)
    for area, title, frame in [(before, "Before", safe), (after, "After", cleaned)]:
        area.subheader(title)
        area.metric("Rows", len(frame))
        area.metric("Columns", len(frame.columns))
        area.metric("Missing / infinite rate", f"{invalid_rate(frame):.2%}")
    shared = [col for col in numeric if col in cleaned and numeric[col].notna().any()]
    if shared:
        col = st.selectbox("Feature for side-by-side comparison", shared)
        pooled = pd.concat([safe[col], cleaned[col]]).dropna()
        edges = np.histogram_bin_edges(pooled, bins=30)
        ceiling = max(histogram(frame[col], edges).rows.max() for frame in (safe, cleaned))
        for area, frame in [(before, safe), (after, cleaned)]:
            with area:
                plot_hist(frame[col], edges, int(ceiling))
                st.caption(f"{frame[col].notna().sum():,} valid values for {col}.")
    st.download_button("Download cleaned CSV", cleaned.to_csv(index=False), "cleaned.csv", "text/csv")

with model_tab:
    model_name = st.selectbox("Classifier", ["Decision Tree", "Logistic Regression", "Random Forest"])
    depth = st.slider("Maximum tree depth", 2, 30, config["model"]["max_depth"], disabled=model_name == "Logistic Regression")
    if missing == "ffill":
        st.caption("For prediction, missing values use a mode fitted on training rows because incoming flows may arrive independently.")
    if st.button("Train and log to MLflow"):
        try:
            with st.spinner("Training and recording experiment…"):
                st.session_state["training"] = train(base, cfg, model_name, depth, source)
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(str(exc))
    if "training" in st.session_state:
        metrics, report, matrix, run_id = st.session_state["training"]
        a, b, c = st.columns(3)
        a.metric("Test accuracy", f"{metrics['accuracy']:.2%}")
        b.metric("Macro F1", f"{metrics['macro_f1']:.3f}")
        c.metric("Majority baseline", f"{metrics['majority_baseline_accuracy']:.2%}")
        st.caption(f"Last trained MLflow run • {run_id}")
        st.dataframe(report)
        st.dataframe(matrix.rename_axis("Actual").rename_axis("Predicted", axis=1))
    flows = st.file_uploader("Unlabeled CSV for prediction", type="csv", key="predictions")
    if st.button("Predict flows", disabled=not flows or not MODEL_PATH.exists()):
        try:
            rows = pd.read_csv(flows)
            output, run_id = predict(rows)
            st.session_state["prediction"] = (output, run_id)
        except (ValueError, OSError) as exc:
            st.error(str(exc))
    if "prediction" in st.session_state:
        output, run_id = st.session_state["prediction"]
        st.caption(f"Prediction model run • {run_id}")
        st.dataframe(output)
        st.download_button("Download predictions", output.to_csv(index=False), "predictions.csv", "text/csv")

with history:
    if not versions:
        st.info("No DVC dataset tags are available yet.")
    else:
        with st.container(border=True):
            st.subheader("Publish & train")
            left, right = st.columns([2, 3], vertical_alignment="center")
            chosen = left.selectbox("Dataset version", [item["tag"] for item in reversed(versions)])
            record = next(item for item in versions if item["tag"] == chosen)
            right.caption("Saved snapshot")
            right.write(record.get("message", chosen))
            if record.get("rows"):
                right.caption(f"{record['rows']:,} flows   /   {record['columns']} columns")
            with st.expander("Cleaning settings"):
                st.json(record.get("params", {}))
            push, actions = st.columns([2, 1])
            publish = push.button("Push to GitHub and Azure", type="primary", icon=":material/cloud_upload:", width="stretch")
            actions.link_button("GitHub Actions", f"{github}/actions", width="stretch", icon=":material/open_in_new:")
            st.caption("Upload the snapshot to Azure, verify its GitHub tag and start training.")
            if publish:
                try:
                    with st.spinner(f"Syncing {chosen} with Azure and GitHub..."):
                        existing = publish_saved(chosen)
                except (RuntimeError, ValueError, OSError):
                    st.error("Sync failed. Check the DVC cache, Azure access and GitHub sign-in before retrying.")
                else:
                    st.success(f"{chosen} synced to Azure and GitHub.")
                    if existing or chosen != version_ref(chosen):
                        try:
                            link = request_training(chosen)
                            st.info(f"Training requested for {chosen}. [Check the run]({link or github + '/actions'})")
                        except (RuntimeError, ValueError, OSError, subprocess.SubprocessError):
                            st.warning("Dataset synced. Could not confirm training. Check GitHub Actions before retrying.")
                    else:
                        st.info("Tag pushed. Check GitHub Actions for the training run.")
        st.subheader("Dataset history")
        st.dataframe(pd.DataFrame(versions[::-1]).drop(columns="params", errors="ignore"), hide_index=True)
        if st.button("Load this version"):
            try:
                st.session_state["loaded_tag"] = chosen
                tagged_data(chosen)
            except (RuntimeError, ValueError, OSError) as exc:
                st.session_state.pop("loaded_tag", None)
                st.error(str(exc))
        if st.session_state.get("loaded_tag") == chosen:
            past = tagged_data(chosen)
            st.write(f"{len(past):,} rows  |  {len(past.columns)} columns")
            st.dataframe(past.head(20))
            st.download_button("Download this version", past.to_csv(index=False), f"{chosen}.csv", "text/csv")

with pipeline_tab:
    st.write("Run the DVC stages on the current tracked CSV. The controls in the sidebar preview changes in memory.")
    pipeline_config = {
        "preprocess": {**config["preprocess"], "encoding": encoding, "missing": missing,
                       "drop_constant": drop_constant, "columns": keep or None,
                       "neighbors": neighbors, "scaling": scaling, "outliers": outliers, "cutoff": cutoff},
        "split": {**config["split"], "test_size": test_size},
    }
    yaml_preview = yaml.safe_dump(pipeline_config, sort_keys=False)
    st.code(yaml_preview, language="yaml")
    a, b, c = st.columns(3)
    action = None
    if a.button("Run DVC pipeline", disabled=not DATA.exists()):
        settings = ROOT / "config.yaml"
        if settings.read_text(encoding="utf-8") != yaml_preview:
            settings.write_text(yaml_preview, encoding="utf-8")
        action = ["dvc", "repro"]
    if b.button("Show parameter diff"):
        action = ["dvc", "params", "diff"]
    if c.button("Show pipeline metrics"):
        action = ["dvc", "metrics", "show"]
    if action:
        try:
            with st.spinner("Running DVC…"):
                result = run(action)
            st.code(result.stdout.strip() or "Command completed.")
        except (OSError, RuntimeError) as exc:
            st.error(str(exc))


