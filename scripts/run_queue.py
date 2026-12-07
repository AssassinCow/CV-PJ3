import argparse
import hashlib
import json
import msvcrt
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--timeout-hours", type=float, default=12)
    arguments = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    directory = project / "research" / "queues" / arguments.name
    directory.mkdir(parents=True, exist_ok=True)
    lock_handle = (directory / "queue.lock").open("a+b")
    if lock_handle.tell() == 0:
        lock_handle.write(b"0")
        lock_handle.flush()
    lock_handle.seek(0)
    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_NBLCK, 1)
    state = {"name": arguments.name, "pid": os.getpid(), "started_at": timestamp(),
             "state": "running", "configs": arguments.configs, "completed": []}
    write_json(directory / "status.json", state)
    environment = dict(os.environ, PYTHONUTF8="1", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    for config_relative in arguments.configs:
        config_path = project / config_relative
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model"] == "npr_mixed_encoding":
            adapter = config["mixed_encoding"]
            adapter_path = project / "scripts" / "mixed_encoding.py"
            if hashlib.sha256(adapter_path.read_bytes()).hexdigest() != adapter["adapter_sha256"]:
                raise ValueError("Mixed encoding adapter differs from frozen configuration")
            for relative, expected in adapter["dependency_hashes"].items():
                if hashlib.sha256((project / relative).read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Mixed encoding dependency differs: {relative}")
        run_directory = project / "runs" / config["run_id"]
        if (run_directory / "result.json").exists():
            result = json.loads((run_directory / "result.json").read_text(encoding="utf-8"))
            config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
            split_hash = hashlib.sha256((project / config.get("manifest", "splits/manifest.csv")).read_bytes()).hexdigest()
            source_hashes = {str(path.relative_to(project)): hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in sorted((project / "src").rglob("*.py"))}
            if (result["config_sha256"] != config_hash or result["split_sha256"] != split_hash
                    or result.get("source_hashes") != source_hashes):
                raise ValueError("Completed run identity differs; create a new run_id")
            state["completed"].append(config["run_id"])
            continue
        run_directory.mkdir(parents=True, exist_ok=True)
        if config["model"] == "npr_mixed_encoding":
            command = [sys.executable, "scripts/mixed_encoding.py", "train", "--config", str(config_path)]
        elif config["model"] == "npr_scale_input":
            command = [sys.executable, "scripts/consistent_inputs.py", "train", "--config", str(config_path)]
        else:
            command = [sys.executable, "-m", "src.train", "--config", str(config_path)]
        if (run_directory / "last.pt").exists():
            command.append("--resume")
        state.update({"current_run": config["run_id"], "command": command, "updated_at": timestamp()})
        with (run_directory / "console.log").open("a", encoding="utf-8") as output:
            process = subprocess.Popen(command, cwd=project, env=environment, stdout=output,
                                       stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW)
            state["child_pid"] = process.pid
            write_json(directory / "status.json", state)
            started = time.monotonic()
            last_monitor = 0.0
            while process.poll() is None:
                if time.monotonic() - started > arguments.timeout_hours * 3600:
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                    state.update({"state": "timeout", "updated_at": timestamp()})
                    write_json(directory / "status.json", state)
                    return 2
                if time.monotonic() - last_monitor >= 1200:
                    monitor = {"timestamp": timestamp(), "run_id": config["run_id"], "pid": process.pid,
                               "elapsed_seconds": time.monotonic() - started}
                    status_path = run_directory / "status.json"
                    if status_path.exists():
                        monitor["training"] = json.loads(status_path.read_text(encoding="utf-8"))
                    gpu = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
                                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
                    monitor["gpu"] = gpu.stdout.strip()
                    with (directory / "monitor.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(monitor, ensure_ascii=False) + "\n")
                    last_monitor = time.monotonic()
                time.sleep(10)
            if process.returncode != 0:
                state.update({"state": "failed", "returncode": process.returncode, "updated_at": timestamp()})
                write_json(directory / "status.json", state)
                return process.returncode or 1
        if not (run_directory / "result.json").exists():
            state.update({"state": "missing_result", "updated_at": timestamp()})
            write_json(directory / "status.json", state)
            return 3
        state["completed"].append(config["run_id"])
        state["updated_at"] = timestamp()
        write_json(directory / "status.json", state)
    state.update({"state": "completed", "finished_at": timestamp()})
    write_json(directory / "status.json", state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
