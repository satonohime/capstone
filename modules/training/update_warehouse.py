import os
from pathlib import Path
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()


def resolve_etl_bat_path() -> Path:
  """Resolves the path to run_weekly_etl.bat from DB_UPDATE_SCRIPT_DIR or current directory."""
  etl_dir = os.getenv("DB_UPDATE_SCRIPT_DIR")
  if etl_dir:
    return Path(etl_dir) / "run_weekly_etl.bat"
  return Path("run_weekly_etl.bat")


def _print_latest_etl_log(bat_dir: Path) -> None:
    """Prints the most recent weekly ETL log if present to aid debugging."""
    log_dir = bat_dir / "logs"
    if not log_dir.is_dir():
        return
    logs = sorted(log_dir.glob("weekly_etl_*.log"), key=lambda p: p.stat().st_mtime)
    if not logs:
        return
    latest_log = logs[-1]
    print(f"--- ETL Log ({latest_log.name}) ---", flush=True)
    try:
        content = latest_log.read_text(encoding="utf-8", errors="replace").strip()
        if content:
            print(content, flush=True)
    except Exception as exc:
        print(f"Could not read log file '{latest_log}': {exc}", flush=True)


def run_weekly_etl_bat(bat_path: Path) -> int:
    """Runs the incremental weekly ETL .bat file and returns its exit code."""
    resolved_bat = bat_path.resolve()
    if not resolved_bat.exists() or not resolved_bat.is_file():
        raise FileNotFoundError(f"Weekly ETL batch file not found at: {resolved_bat}")

    bat_dir = resolved_bat.parent
    print(f"Running incremental weekly ETL batch script: {resolved_bat}", flush=True)

    completed = subprocess.run(
        ["cmd.exe", "/c", str(resolved_bat)],
        cwd=str(bat_dir),
        text=True,
        check=False,
    )

    _print_latest_etl_log(bat_dir)
    return completed.returncode


def main() -> int:
    bat_path = resolve_etl_bat_path()
    try:
        return_code = run_weekly_etl_bat(bat_path)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        return 1
    except Exception as exc:
        print(f"Unexpected error running weekly ETL: {exc}", file=sys.stderr, flush=True)
        return 1

    if return_code == 0:
        print(f"Successfully completed `{bat_path.name}`.", flush=True)
    else:
        print(
            f"`{bat_path.name}` failed with exit code {return_code}.",
            file=sys.stderr,
            flush=True,
        )
    return return_code


if __name__ == "__main__":
    sys.exit(main())