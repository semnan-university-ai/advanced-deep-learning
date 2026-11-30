import argparse
import csv
import fcntl
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
GATE_DIR = ROOT / "logs"
RUN_FILES = (
    "config.yaml",
    "environment.json",
    "packages.txt",
    "hardware.csv",
    "execution.log",
    "metrics.json",
    "metrics.csv",
    "status.json",
)
SETUP_CHECKS = {
    "inspection_exit",
    "driver_exit",
    "imports_and_documents_exit",
    "single_gpu_exit",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def load_config(path):
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a YAML mapping.")
    for key in ("entrypoint", "experiment"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"The configuration requires a nonempty {key} string.")
    if not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*", config["entrypoint"]):
        raise ValueError("Use a dotted Python module name for entrypoint.")
    if type(config.get("seed")) is not int:
        raise ValueError("The configuration requires an integer seed.")
    if config.get("mode") not in {"smoke", "full"}:
        raise ValueError("Select smoke or full mode.")
    return config


def commit():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


def check_setup():
    status_files = sorted(
        GATE_DIR.glob("setup-validation.*/status.json"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not status_files:
        raise ValueError("Run scripts/validate_phase0.sh before starting a lecture.")
    checks = read_json(status_files[-1])
    if set(checks) != SETUP_CHECKS or any(code != 0 for code in checks.values()):
        raise ValueError(
            f"The latest Phase 0 validation did not pass: {status_files[-1]}"
        )
    output = subprocess.check_output(
        ["nvidia-smi", "--id=0", "--query-gpu=name", "--format=csv,noheader"], text=True
    )
    if len(output.splitlines()) != 1 or any(
        "V100" not in line for line in output.splitlines()
    ):
        raise ValueError("The experiment host must expose a V100 on device 0.")


def check_run(run_dir):
    absent = [name for name in RUN_FILES if not (run_dir / name).is_file()]
    if absent:
        raise ValueError("Missing run files: " + ", ".join(absent))
    if read_json(run_dir / "status.json").get("state") != "passed":
        raise ValueError("The run did not pass.")
    metrics = read_json(run_dir / "metrics.json")
    if not isinstance(metrics, (dict, list)) or not metrics:
        raise ValueError("metrics.json must contain at least one result.")
    with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not any(reader):
            raise ValueError(
                "metrics.csv must contain a header and at least one result."
            )


def check_smoke(config, revision):
    if config["mode"] == "smoke":
        return
    if not isinstance(config.get("smoke_run"), str) or not config["smoke_run"]:
        raise ValueError("Set smoke_run to the passing smoke run directory.")
    smoke = (ROOT / config["smoke_run"]).resolve()
    check_run(smoke)
    preceding = load_config(smoke / "config.yaml")
    keys = ("entrypoint", "experiment", "seed")
    if preceding["mode"] != "smoke" or any(
        config[key] != preceding[key] for key in keys
    ):
        raise ValueError("The smoke configuration does not match the full run.")
    if read_json(smoke / "environment.json").get("git_commit") != revision:
        raise ValueError("Run the smoke test on the current commit.")


def capture_environment(run_dir, revision, seed):
    import importlib.metadata as metadata
    import torch

    write_json(
        run_dir / "environment.json",
        {
            "git_commit": revision,
            "seed": seed,
            "python": sys.version,
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    )
    packages = sorted(
        f"{dist.metadata['Name']}=={dist.version}" for dist in metadata.distributions()
    )
    (run_dir / "packages.txt").write_text("\n".join(packages) + "\n", encoding="utf-8")
    with (run_dir / "hardware.csv").open("w", encoding="utf-8") as stream:
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total",
                "--format=csv",
            ],
            stdout=stream,
            check=True,
        )


def execute(config_path, run_dir, checkpoint=None):
    check_setup()
    config = load_config(config_path)
    revision = commit()
    check_smoke(config, revision)
    tracked_changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
    )
    if tracked_changes:
        raise ValueError("Commit changes to tracked project files before execution.")

    if checkpoint is None:
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(config_path, run_dir / "config.yaml")
    elif not checkpoint.is_file() or run_dir not in checkpoint.parents:
        raise ValueError("Select a checkpoint file in the run directory.")

    with (GATE_DIR / ".cuda-device-0.lock").open("a", encoding="utf-8") as gpu_lock, (
        run_dir / ".run.lock"
    ).open("a", encoding="utf-8") as lock:
        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if checkpoint is None:
            capture_environment(run_dir, revision, config["seed"])
        elif read_json(run_dir / "environment.json").get("git_commit") != revision:
            raise ValueError("Use the original source commit to resume.")
        argv = [
            sys.executable,
            "-m",
            config["entrypoint"],
            "--config",
            str(run_dir / "config.yaml"),
            "--output-dir",
            str(run_dir),
        ]
        if checkpoint is not None:
            argv += ["--resume", str(checkpoint)]
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(config["seed"])
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = str(ROOT / "src")
        started = datetime.now(timezone.utc).isoformat()
        state = {"state": "running", "started_utc": started}
        write_json(run_dir / "status.json", state)
        try:
            with (run_dir / "execution.log").open("a", encoding="utf-8") as log:
                log.write(f"\nExecution start: {started}\n")
                log.flush()
                result = subprocess.run(
                    argv,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=ROOT,
                    env=env,
                    check=False,
                )
            state.update(
                state="passed" if result.returncode == 0 else "failed",
                exit_code=result.returncode,
            )
            write_json(run_dir / "status.json", state)
            if result.returncode == 0:
                check_run(run_dir)
        except BaseException as error:
            state.update(state="failed", error=str(error))
            raise
        finally:
            state["finished_utc"] = datetime.now(timezone.utc).isoformat()
            write_json(run_dir / "status.json", state)
    return int(state["state"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ("run", "resume", "verify"):
        command = sub.add_parser(action)
        if action == "run":
            command.add_argument("config", type=Path)
        command.add_argument("directory", type=Path)
        if action == "resume":
            command.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run_dir = args.directory.resolve()
    try:
        if args.command == "verify":
            check_run(run_dir)
            return 0
        if args.command == "resume":
            return execute(run_dir / "config.yaml", run_dir, args.checkpoint.resolve())
        return execute(args.config.resolve(), run_dir)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
