"""Reproducible run bundles: config hash, model versions, split hashes, hardware, git commit."""

from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path
from typing import Any

from idem.common.config import AppConfig, config_hash
from idem.common.time import utcnow


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True
        ).strip()
    except Exception:  # noqa: BLE001 - not a git checkout
        return "unknown"


def hardware_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python": platform.python_version(),
    }
    try:
        info["cpu_count"] = __import__("os").cpu_count()
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("MemTotal"):
                    info["ram_gb"] = round(int(line.split()[1]) / (1024 * 1024), 2)
                    break
    except Exception:  # noqa: BLE001 - best effort
        pass
    return info


def write_run_bundle(
    out_dir: str | Path,
    *,
    run_info: dict[str, Any],
    metrics: dict[str, Any],
    config: AppConfig | None = None,
    split_hashes: dict[str, str] | None = None,
    model_versions: dict[str, str] | None = None,
    not_evidence: bool = False,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    bundle = {
        "created_at": utcnow().isoformat(),
        "git_commit": git_commit(),
        "hardware": hardware_info(),
        "config_hash": config_hash(config) if config is not None else "unknown",
        "split_hashes": split_hashes or {},
        "model_versions": model_versions or {},
        "not_evidence": not_evidence,
        "evidence_label": "not evidence" if not_evidence else "measured run",
        "run": run_info,
        "metrics": metrics,
    }
    (out / "run.json").write_text(json.dumps(bundle, indent=2, sort_keys=True), encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    return out
