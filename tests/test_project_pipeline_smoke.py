#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal tests for the unified project pipeline entry.

The test intentionally uses audit mode so it does not require GPU, LLM loading,
or a long pandapower benchmark.  It still verifies that the pipeline entry is
callable, creates a run directory, and writes a structured run-status summary.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_project_pipeline_audit_smoke(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    converted_root = repo_root / "data" / "converted_feeder_groups"
    if not converted_root.exists():
        print(f"SKIP: converted feeder data missing: {converted_root}")
        return

    run_id = "PIPELINE_TEST_AUDIT"
    cmd = [
        sys.executable,
        str(repo_root / "scripts" / "run_project_pipeline.py"),
        "--mode",
        "audit",
        "--output-root",
        str(tmp_path),
        "--run-id",
        run_id,
    ]
    result = subprocess.run(cmd, cwd=repo_root, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr + result.stdout

    run_dir = tmp_path / run_id
    assert run_dir.exists()
    summary_path = run_dir / "metrics" / "pipeline_run_status.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["mode"] == "audit"
    assert payload["failed_stage_count"] == 0
    assert (run_dir / "reports" / "pipeline_master_report.md").exists()
    assert (run_dir / "metrics" / "data_inventory.json").exists()


if __name__ == "__main__":
    test_project_pipeline_audit_smoke(Path("/tmp/pipeline_test_run"))
