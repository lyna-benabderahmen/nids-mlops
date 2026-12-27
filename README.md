# Network Intrusion Detection with MLOps

This course project classifies labeled network-flow records as **BENIGN** or a specific attack category. The three-slide introduction is in `Network_Intrusion_Detection.pptx`. The dashboard uses offline flow features and serves predictions on supplied records.

## 1. Set up the project

Use Python 3.12 and Git. Run these commands from the project directory in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:DVC_SITE_CACHE_DIR = Join-Path (Get-Location) ".dvc/site-cache"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

If Git asks for an identity, configure `user.name` and `user.email` for this repository. Git controls code, configuration and metadata. DVC controls CSV contents.

## 2. Restore or prepare the base dataset

If this copy already includes Git tags and the accompanying `dvc-storage` directory, put that directory beside `nids-mlops` and run `dvc pull`. The app automatically reads the original dataset from `v1.0` and leaves its content intact when saving a new version.

For a fresh setup, get **MachineLearningCSV.zip** from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html). Extract the eight CSVs to a single folder and run the setup commands.

```powershell
python -m src.data.make_dataset "path/to/MachineLearningCVE"
python -m src.versioning.init_dataset
dvc repro
```

The sampler keeps a deterministic subset across the daily files so the classroom app stays responsive and rare classes are represented. The reported model scores describe held-out rows from this subset. For an independent test of generalization, use a separate capture.

`dvc repro` runs the two YAML stages and updates `dvc.lock`. They create `data/processed/train_dataset.csv`, `train.csv` and `test.csv`. The app's evaluation separately fits its preprocessing on training rows to avoid leakage. Run the DVC pipeline with the original input to reproduce the classroom preprocessing, or run it on the current tagged input to process that version.

## 3. Use the Streamlit dashboard

```powershell
python -m streamlit run app/app.py
```

Use Case 1 can also be launched with `python -m streamlit run app.py`.

1. **Data before cleaning** shows shape, sample rows, dtypes, null counts and infinite cells. Upload a CSV with a `Label` column to explore another dataset.
2. **Visualise** shows a distribution, correlation heatmap, bar comparison and trend by file row block, with explanations below the charts.
3. **Cleaning & versioning** has target encoding, imputation, column selection and test split controls. Inspect the live row count, missing rate, class baseline and test count. The sidebar also exposes scaling, IQR or Z-score filtering, and the KNN neighbor count.
4. **Before vs After** compares summary metrics and identical histogram axes. Download the cleaned CSV without saving a version.
5. **Model & Predict** trains Decision Tree, Logistic Regression or Random Forest. Compare accuracy, macro F1, a majority-class baseline, per-class metrics and the confusion matrix. Upload a flow CSV with the same selected feature columns to predict labels.
6. **Version history** opens any saved dataset tag and displays its recorded parameters and CSV preview.
7. **DVC pipeline** previews the sidebar selections as YAML, saves them to `config.yaml` on explicit run, and displays reproduction output, parameter diffs and row-quality metrics.

## 4. Save the three versions from Streamlit

Use the tracked base dataset and keep the default feature selection for this demonstration.

| Tag | Target encoding | Missing values | Test fraction |
| --- | --- | --- | --- |
| v1.1 | ordinal | median | 0.20 |
| v1.2 | binary | mean | 0.30 |
| v1.3 | ordinal | zero | 0.20 |

For each row, choose the settings, enter the tag and a descriptive commit message, then click **Save as new version**. The app uploads the CSV to Azure through DVC, then pushes the pointer and version JSON on main together with the annotated tag to GitHub. Start with main synced to origin and a configured Git identity. If GitHub fails after upload, click **Retry GitHub push**. GitHub Actions trains on the branch and tag. To replay v1.0 through v1.3, select **Train on push > Run workflow** on main and choose the course version. This uses the historical DVC pointer with today's training code.

## 5. View experiments and serve predictions

Use the following command to open the local MLflow UI at `http://127.0.0.1:5000`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1
```

If Windows Application Control blocks a compiled SQLAlchemy DLL, install the supported pure-Python build in the same virtual environment.

```powershell
$env:DISABLE_SQLALCHEMY_CEXT = "1"
python -m pip install --force-reinstall --no-deps --no-binary sqlalchemy SQLAlchemy==2.0.52
```

Open the **CIC-IDS2017** experiment. Each run logs parameters, source, metrics, model, feature schema, per-class report and confusion matrix. Compare runs from the same input and split.

Start the API to serve the included Random Forest model or the most recently trained model.

```powershell
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. Send a `POST /predict` body with `rows` containing feature dictionaries. Results include the predicted class, confidence and MLflow run ID. `GET /health` reports whether the trained model file is available.

With the API running, score the three real flow examples included in the project.

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType application/json -InFile examples/flows.json
```

## Verified results

The base sample contains 61,623 flows from the eight CIC-IDS2017 MachineLearningCSV files. Cleaning produced 59,610 flows and used 47,688 for training and 11,922 for testing. The three model runs used the same held-out split.

| Classifier | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Decision Tree | 96.79% | 0.810 |
| Logistic Regression | 85.93% | 0.605 |
| Random Forest | 97.99% | 0.843 |

The majority-class baseline scored 79.53% accuracy. Macro F1 gives each attack and benign class equal weight. The scores apply to the held-out sample rows. All four Git tags were restored from a copy extracted from the project ZIP using the accompanying DVC remote.


## How the course materials map to this project

| Course material | Project evidence |
| --- | --- |
| Case Study 1, slides 6–7 | The three-slide NIDS introduction |
| Case Study 1, slides 25–27 and EDA lecture | Streamlit exploration, live preprocessing, before/after, export and baseline predictions |
| Case Study 2 and Data Versioning lecture | YAML configuration, modular scripts, external DVC storage, reproducible stages and lockfile |
| Case Study 3, tasks 0–3 | Git and DVC setup, v1.0 pointer, automatic Streamlit versioning and history, v1.1–v1.3 |
| MLflow lecture and end-to-end MLOps objective | Comparable logged runs, evaluation artifacts, saved models and local prediction API |

## Data versioning lab questions

1. **What does dvc init create?** It creates `.dvc/` with Git-tracked project configuration and ignore rules, plus `.dvcignore`. Commit them so a fresh checkout uses the same DVC setup. Cache and machine-specific configuration are ignored.
2. **What is in dataset.csv.dvc?** The output path, content hash and size. Git ignores the CSV because the pointer represents it and DVC manages the bytes.
3. **Where do the bytes live?** For an MD5-tracked file they are stored under `.dvc/cache/files/md5/<first-two>/<rest>` locally and `files/md5/<first-two>/<rest>` in the configured remote.
4. **Why use both Git and DVC?** Git stores text code and metadata with reviewable diffs and tags. DVC uses content-addressed storage to retrieve the dataset bytes corresponding to those tags.

## Dataset citation

Iman Sharafaldin, Arash Habibi Lashkari, and Ali A. Ghorbani. “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization.” ICISSP, 2018. [CIC-IDS2017 dataset and citation](https://www.unb.ca/cic/datasets/ids-2017.html).

## Azure and GitHub Actions lab

The Azure DVC remote uses storage account `storagelyna`, container `mailcheck`, and prefix `tabdata`. Sign in with Azure CLI for local use. If your class setup uses a SAS, keep it in the ignored `.dvc/config.local`. Local push needs permission to list, read and write blobs. The GitHub runner needs only list and read.

Upload the DVC objects before publishing the matching Git commit.

```powershell
dvc push -r storagelyna
git push
```

Store the Azure credential in the repository's Actions secret named `AZURE_STORAGE_CONNECTION_STRING`. The runner starts with a fresh checkout and uses that secret because the ignored `.dvc/config.local` only exists on your computer. A read-only container SAS can be supplied as an Azure Blob connection string. Keep the credential in the GitHub secret. Renew the read-and-list SAS before it expires so scheduled runs can continue pulling the data.

In Actions, open **Train NIDS** and inspect **Restore exact dataset from Azure** and **Train and report accuracy**. The training step reports the version, DVC MD5, accuracy and macro F1. A source or data-pointer change triggers a push run. A README-only push is filtered out. Users with write access can select **Run workflow** once the workflow exists on the default branch. The schedule is 02:00 Africa/Tunis.

For the missing-object exercise, use a disposable branch with a new dataset pointer and omit `dvc push` once. Confirm the restore step fails, upload that object, then rerun. Keep that exercise separate from the working branch.

[Course Azure video](https://www.youtube.com/watch?v=CEifjClH9yI) · [DVC Azure setup](https://doc.dvc.org/user-guide/data-management/remote-storage/azure-blob-storage) · [GitHub Actions triggers](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows)
