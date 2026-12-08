from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
MANIFEST_DIR = ROOT / "manifests"
OUTPUT_DIR = ROOT / "outputs"
LOG_DIR = ROOT / "logs"
CHECKPOINT_DIR = ROOT / "checkpoints"
TEST_DIR = ROOT / "tests"
REPORT_DIR = ROOT / "reports"
STATUS_PATH = CHECKPOINT_DIR / "experiment_status.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def ensure_layout() -> None:
    for path in [CONFIG_DIR, MANIFEST_DIR, OUTPUT_DIR, LOG_DIR, CHECKPOINT_DIR, TEST_DIR, REPORT_DIR]:
        path.mkdir(parents=True, exist_ok=True)
    for paper in ["paper01", "paper02", "paper03", "paper04"]:
        (OUTPUT_DIR / paper).mkdir(parents=True, exist_ok=True)
        (MANIFEST_DIR / paper).mkdir(parents=True, exist_ok=True)
        (CHECKPOINT_DIR / paper).mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=json_default), encoding="utf-8")
    os.replace(tmp, path)


def json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    os.replace(tmp, path)


def write_npz(path: Path, **arrays: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, default=json_default) + "\n")


def sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def hash_payload(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=json_default).encode("utf-8")
    return hashlib.sha256(blob).hexdigest().upper()


def source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "bytes": path.stat().st_size if path.exists() else None,
        "sha256": sha256(path) if path.exists() and path.is_file() else None,
    }


def package_versions() -> dict[str, str]:
    names = ["numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "tensorflow", "pyarrow"]
    versions: dict[str, str] = {}
    try:
        from importlib.metadata import version, PackageNotFoundError
        for name in names:
            try:
                versions[name] = version(name)
            except PackageNotFoundError:
                versions[name] = "unavailable"
    except Exception:
        for name in names:
            versions[name] = "unavailable"
    return versions


def resource_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "captured_at": utc_now(),
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpu_logical": os.cpu_count(),
        "packages": package_versions(),
    }
    try:
        import psutil
        vm = psutil.virtual_memory()
        snapshot["memory_total_bytes"] = int(vm.total)
        snapshot["memory_available_bytes"] = int(vm.available)
        snapshot["cpu_physical"] = psutil.cpu_count(logical=False)
    except Exception as exc:
        snapshot["memory_status"] = f"unavailable: {exc}"
    try:
        usage = shutil.disk_usage(ROOT.drive + "\\")
        snapshot["disk_total_bytes"] = int(usage.total)
        snapshot["disk_free_bytes"] = int(usage.free)
    except Exception as exc:
        snapshot["disk_status"] = f"unavailable: {exc}"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        snapshot["gpu"] = result.stdout.strip() if result.returncode == 0 else "unavailable"
    except Exception as exc:
        snapshot["gpu"] = f"unavailable: {exc}"
    return snapshot


def disk_free_gb() -> float:
    return shutil.disk_usage(ROOT.drive + "\\").free / (1024**3)


def assert_disk_safety(minimum_gb: float) -> None:
    free = disk_free_gb()
    if free < minimum_gb:
        raise RuntimeError(f"Free disk {free:.2f} GB is below safety threshold {minimum_gb:.2f} GB")


def initialize_status(experiments: list[str]) -> dict[str, Any]:
    if STATUS_PATH.exists():
        payload = load_json(STATUS_PATH)
    else:
        payload = {"created_at": utc_now(), "updated_at": utc_now(), "experiments": {}}
    for exp_id in experiments:
        payload["experiments"].setdefault(exp_id, {
            "experiment_id": exp_id,
            "status": "PENDING",
            "start_time": None,
            "end_time": None,
            "error_message": None,
            "failure_stage": None,
            "output_paths": [],
            "test_status": "PENDING",
        })
    write_json(STATUS_PATH, payload)
    return payload


def update_status(exp_id: str, status: str, **fields: Any) -> None:
    valid = {"PENDING", "IMPLEMENTING", "SMOKE_TESTING", "RUNNING", "COMPLETED", "FAILED", "BLOCKED_BY_RUNTIME_EVIDENCE"}
    if status not in valid:
        raise ValueError(status)
    payload = initialize_status(load_json(CONFIG_DIR / "global.json")["experiments"])
    record = payload["experiments"][exp_id]
    record["status"] = status
    if status in {"IMPLEMENTING", "SMOKE_TESTING", "RUNNING"} and not record.get("start_time"):
        record["start_time"] = utc_now()
    if status in {"COMPLETED", "FAILED", "BLOCKED_BY_RUNTIME_EVIDENCE"}:
        record["end_time"] = utc_now()
    if status == "COMPLETED":
        record["error_message"] = None
        record["failure_stage"] = None
    record.update(fields)
    payload["updated_at"] = utc_now()
    write_json(STATUS_PATH, payload)


def log_event(exp_id: str, stage: str, message: str, **extra: Any) -> None:
    append_jsonl(LOG_DIR / f"{exp_id}.jsonl", {"time": utc_now(), "experiment_id": exp_id, "stage": stage, "message": message, **extra})


def capture_exception(exp_id: str, stage: str, exc: BaseException) -> str:
    trace = traceback.format_exc()
    path = LOG_DIR / f"{exp_id}_ERROR.txt"
    path.write_text(f"stage={stage}\ntime={utc_now()}\n{trace}", encoding="utf-8")
    update_status(exp_id, "FAILED", error_message=str(exc), failure_stage=stage, traceback_path=str(path))
    return trace


def regression_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(pred, dtype=float)
    finite = np.isfinite(y) & np.isfinite(p)
    y, p = y[finite], p[finite]
    if len(y) == 0:
        return {"mae": None, "rmse": None, "r2": None, "p90_abs_error": None}
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)) if len(y) > 1 else None,
        "p90_abs_error": float(np.quantile(np.abs(y - p), 0.90)),
    }


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(scores, dtype=float))
    values = values[np.isfinite(values)]
    if len(values) == 0:
        raise ValueError("No finite calibration scores")
    index = int(np.ceil((len(values) + 1) * (1.0 - alpha))) - 1
    return float(values[min(max(index, 0), len(values) - 1)])


def interval_metrics(y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float) -> dict[str, Any]:
    y = np.asarray(y, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    if np.any(lo > hi):
        raise AssertionError("Interval lower bound exceeds upper bound")
    covered = (y >= lo) & (y <= hi)
    width = hi - lo
    score = width + (2.0 / alpha) * np.maximum(lo - y, 0.0) + (2.0 / alpha) * np.maximum(y - hi, 0.0)
    return {
        "coverage": float(np.mean(covered)),
        "mean_width": float(np.mean(width)),
        "interval_score": float(np.mean(score)),
        "covered": covered,
        "width": width,
    }


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.start
