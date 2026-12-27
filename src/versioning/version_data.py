"""Record datasets in DVC and their parameters in annotated Git tags."""
import datetime
import os
from contextlib import contextmanager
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
    result = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"}, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and result.returncode:
        raise RuntimeError(f"{' '.join(cmd)}\n{result.stderr or result.stdout}")
    return result


def version_data(df, tag, message, params):
    if not TAG.fullmatch(tag) or not message.strip():
        raise ValueError("Use a version such as v1.1 and enter a commit message.")
    if df.empty or "Label" not in df or df["Label"].isna().any():
        raise ValueError("A version needs rows with valid Label values.")
    with dataset_lock() as pending:
        if pending.exists():
            raise RuntimeError("Retry the pending GitHub push before saving another version.")
        if run(["git", "branch", "--show-current"]).stdout.strip() != "main":
            raise RuntimeError("Switch to main before publishing.")
        remote = run(["git", "ls-remote", "--refs", "origin", "refs/heads/main", f"refs/tags/{tag}"])
        if remote.stdout.split() != [run(["git", "rev-parse", "HEAD"]).stdout.strip(), "refs/heads/main"]:
            raise RuntimeError("Sync main with GitHub and choose an unused version tag.")
        record = _record_version(df, tag, message, params)
        pending.write_text(tag, encoding="ascii")
        _publish(pending)
        return record


def pending_file():
    return Path(run(["git", "rev-parse", "--absolute-git-dir"]).stdout.strip()) / "dataset-publish-pending"


@contextmanager
def dataset_lock():
    pending = pending_file()
    lock = pending.with_suffix(".lock")
    try:
        lock.touch(exist_ok=False)
    except FileExistsError as exc:
        raise RuntimeError("Another dataset version is being saved.") from exc
    try:
        yield pending
    finally:
        lock.unlink()


def retry_publish():
    with dataset_lock() as pending:
        return _publish(pending)


def request_training(tag):
    """Dispatch the current workflow for an existing dataset tag."""
    from urllib.request import Request, urlopen

    if not TAG.fullmatch(tag):
        raise ValueError("Invalid dataset tag.")
    origin = run(["git", "remote", "get-url", "origin"]).stdout.strip()
    repo = origin.removesuffix(".git").removeprefix("https://github.com/").removeprefix("git@github.com:")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise ValueError("Expected a GitHub origin.")
    auth = subprocess.run(
        ["git", "credential", "fill"], cwd=ROOT, input=f"url=https://github.com/{repo}.git\n\n",
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
        text=True, capture_output=True, timeout=25,
    )
    password = next((line[9:] for line in auth.stdout.splitlines() if line.startswith("password=")), "")
    if not password:
        raise RuntimeError("GitHub sign-in required.")
    request = Request(
        f"https://api.github.com/repos/{repo}/actions/workflows/train.yml/dispatches",
        data=json.dumps({"ref": "main", "inputs": {"dataset": tag}}).encode(),
        headers={"Authorization": "Bearer " + password, "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=25) as response:
        return json.loads(response.read() or b"{}").get("html_url")


def publish_saved(tag):
    """Upload the selected snapshot without changing the working dataset."""
    if not TAG.fullmatch(tag):
        raise ValueError("Invalid dataset version.")
    with dataset_lock() as pending:
        ref = "refs/tags/" + version_ref(tag)
        remote = run(["git", "ls-remote", "--refs", "origin", ref]).stdout.split()
        if remote and remote[0] != run(["git", "rev-parse", ref]).stdout.strip():
            raise RuntimeError("This GitHub tag already points to a different version.")
        pointer = run(["git", "show", f"{ref}:data/dataset.csv.dvc"]).stdout
        with TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder) / "dataset.csv.dvc"
            path.write_text(pointer, encoding="utf8")
            run(["dvc", "push", "-r", "storagelyna", path.relative_to(ROOT).as_posix()])
        if pending.exists() and pending.read_text(encoding="ascii") == tag:
            _publish(pending)
        elif not remote:
            run(["git", "push", "origin", f"{ref}:{ref}"])
        return bool(remote)


def _publish(pending):
    tag = pending.read_text(encoding="ascii")
    if not TAG.fullmatch(tag):
        raise ValueError("Invalid pending dataset tag.")
    ref = f"refs/tags/{tag}"
    commit = run(["git", "rev-parse", "--verify", ref + "^{commit}"]).stdout.strip()
    result = run(["git", "push", "--atomic", "origin", f"{commit}:refs/heads/main", f"{ref}:{ref}"], check=False)
    if result.returncode:
        raise RuntimeError(f"{tag} is saved locally and in Azure. Check GitHub access and main, then retry the push.")
    pending.unlink()
    return tag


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
    backup = DATA.with_suffix(".previous")
    if backup.exists():
        raise RuntimeError("Recover data/dataset.previous before saving again.")
    if DATA.exists():
        DATA.replace(backup)
    prior = run(["git", "rev-parse", "HEAD"]).stdout.strip()
    try:
        df.to_csv(DATA, index=False)
        meta.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        run(["dvc", "add", "data/dataset.csv"])
        run(["dvc", "push", "-r", "storagelyna", "data/dataset.csv.dvc"])
        run(["git", "add", "--", *paths])
        run(["git", "commit", "--only", "-m", f"Dataset {tag}: {message}", "--", *paths])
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
        local_command = [*command, "--remote", "localremote"]
        local_url = run(["dvc", "config", "remote.localremote.url"], check=False)
        if local_url.returncode == 0:
            # Resolve against the live repository before DVC opens the historical revision.
            local_path = (ROOT / ".dvc" / local_url.stdout.strip()).resolve()
            local_command.extend(["--remote-config", f"url={local_path}"])
        local = run(local_command, check=False)
        if local.returncode:
            # Tags created before Azure was configured need the current remote definition.
            config = ROOT / ".dvc" / "config.local"
            if not config.is_file():
                config = ROOT / ".dvc" / "config"
            run([*command, "--force", "--config", str(config),
                 "--remote", "storagelyna"])
        return pd.read_csv(output)
