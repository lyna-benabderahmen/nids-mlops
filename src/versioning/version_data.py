"""Record datasets in DVC and their parameters in annotated Git tags."""
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "dataset.csv"
TAG = re.compile(r"v[0-9]+\.[0-9]+(?:\.[0-9]+)?")


def run(cmd, check=True):
    if cmd[0] == "dvc":
        cmd = [sys.executable, "-m", "dvc", *cmd[1:]]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and result.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{result.stderr or result.stdout}")
    return result


def version_data(df, tag, message, params):
    if not TAG.fullmatch(tag) or not message.strip():
        raise ValueError("Use a version such as v1.1 and enter a commit message.")
    if df.empty or "Label" not in df or df["Label"].isna().any():
        raise ValueError("A version needs rows with valid Label values.")
    git_dir = Path(run(["git", "rev-parse", "--absolute-git-dir"]).stdout.strip())
    lock = git_dir / "dataset-version.lock"
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError("Another dataset version is being saved.") from exc
    try:
        return _record_version(df, tag, message, params)
    finally:
        lock.unlink()


def _record_version(df, tag, message, params):
    if run(["git", "tag", "-l", tag]).stdout.strip():
        raise ValueError(f"Tag {tag} already exists.")
    meta = ROOT / "versions" / f"{tag}.json"
    paths = ["data/dataset.csv.dvc", "data/.gitignore", meta.relative_to(ROOT).as_posix()]
    if meta.exists() or run(["git", "status", "--porcelain", "--", *paths]).stdout.strip():
        raise ValueError("Commit existing DVC metadata changes before saving this version.")
    record = {
        "tag": tag, "message": message, "rows": len(df), "columns": len(df.columns),
        "params": params, "created": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    meta.parent.mkdir(exist_ok=True)
    # Keep a disk backup while the new data is staged and uploaded.
    prior = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    backup = DATA.with_suffix(".previous")
    if DATA.exists():
        DATA.replace(backup)
    prior = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    try:
        df.to_csv(DATA, index=False)
        meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        run(["dvc", "add", "data/dataset.csv"])
        run(["dvc", "push", "data/dataset.csv.dvc"])
        run(["git", "add", "--", *paths])
        run(["git", "commit", "--only", "-m", f"{tag}: {message}", "--", *paths])
        run(["git", "tag", "-a", tag, "-m", message])
    except Exception:
        run(["git", "reset", "--soft", prior], check=False)
        run(["git", "restore", "--staged", "--worktree", "--", *paths[:2]], check=False)
        run(["git", "reset", "--", paths[2]], check=False)
        meta.unlink(missing_ok=True)
        DATA.unlink(missing_ok=True)
        if backup.exists():
            backup.replace(DATA)
        raise
    backup.unlink(missing_ok=True)
    return record


def version_ref(tag):
    course_ref = f"refs/tags/course/{tag}"
    exists = run(["git", "show-ref", "--verify", "--quiet", course_ref], check=False)
    return f"course/{tag}" if exists.returncode == 0 else tag


def list_versions():
    result = run(["git", "tag", "-l", "v*", "course/v*", "--sort=version:refname"], check=False)
    records = []
    tags = {ref.removeprefix("course/") for ref in result.stdout.splitlines()}
    for tag in sorted((tag for tag in tags if TAG.fullmatch(tag)),
                      key=lambda tag: tuple(map(int, tag[1:].split(".")))):
        ref = version_ref(tag)
        pointer = run(["git", "cat-file", "-e", f"{ref}:data/dataset.csv.dvc"], check=False)
        if pointer.returncode:
            continue
        result = run(["git", "show", f"{ref}:versions/{tag}.json"], check=False)
        records.append(json.loads(result.stdout) if not result.returncode
                       else {"tag": tag, "message": "Initial dataset", "params": {}})
    return records


def load_version(tag):
    if not TAG.fullmatch(tag):
        raise ValueError("Invalid dataset tag.")
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "dataset.csv"
        command = ["dvc", "get", ".", "data/dataset.csv", "--rev", version_ref(tag), "-o", str(output)]
        local = run([*command, "--remote", "localremote"], check=False)
        if local.returncode:
            # Tags created before Azure was configured need the current remote definition.
            config = ROOT / ".dvc" / "config.local"
            if not config.is_file():
                config = ROOT / ".dvc" / "config"
            run([*command, "--force", "--config", str(config),
                 "--remote", "storagelyna"])
        return pd.read_csv(output)
