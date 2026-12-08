#!/usr/bin/env python
"""Rebuild REPORT.md and figures for a run directory: python scripts/make_report.py --run-dir results/<id>"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from opsagent.eval.report import build_report  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    print(build_report(ap.parse_args().run_dir))
