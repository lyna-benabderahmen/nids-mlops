"""Case Study 1 entry point. Case Study 3 uses app/app.py directly."""
from runpy import run_path
from pathlib import Path

run_path(str(Path(__file__).resolve().parent / "app" / "app.py"), run_name="__main__")
