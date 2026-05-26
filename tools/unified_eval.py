#!/usr/bin/env python3
"""Unified expert evaluation — thin wrapper around tools/eval_pipeline.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "eval_pipeline.py"),
            "--segments",
            "30",
            "--seed",
            "42",
            "--use-ids",
            "error_analysis/annotations/audit_annotated.csv",
            "--systems",
            "s1,s2,s3,s3ft,s5b,s5ft,s6",
            "--out-csv",
            "error_analysis/unified_eval.csv",
            "--out-report",
            "error_analysis/unified_eval_report.txt",
        ],
        cwd=ROOT,
        check=True,
    )
