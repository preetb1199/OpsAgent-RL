#!/usr/bin/env python
"""Run OpsAgent-RL pipeline stages.

Examples
  python scripts/run_pipeline.py --config configs/smoke.yaml
  python scripts/run_pipeline.py --config configs/full.yaml --stages teacher_data sft
  python scripts/run_pipeline.py --config configs/full.yaml --run-dir results/full-XXXX --stages grpo evaluate report
  python scripts/run_pipeline.py --config configs/full.yaml --set train.grpo.kl_beta=0.0 --set name=ablation_no_kl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv_shim import load_dotenv  # noqa: E402

from opsagent.pipeline import Pipeline  # noqa: E402
from opsagent.utils import load_config, prepare_run_dir, setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="*", default=None, help=f"subset of {list(Pipeline.STAGES)}")
    ap.add_argument("--run-dir", default=None, help="resume/extend an existing run directory")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--set", action="append", default=[], help="config override key=value (YAML-parsed)")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument("--force", action="store_true", help="re-run stages already marked complete")
    ap.add_argument("--continue-on-error", action="store_true", help="record failed stages and keep going")
    ap.add_argument("--pdf", action="store_true", help="build FINAL_REPORT.pdf at the end")
    args = ap.parse_args()
    load_dotenv()
    cfg = load_config(args.config, args.set)
    run_dir = prepare_run_dir(cfg, args.results_root, args.run_dir)
    setup_logging(args.log_level, run_dir / "run.log")
    status = Pipeline(cfg, run_dir).run_stages(args.stages, force=args.force,
                                               continue_on_error=args.continue_on_error)
    if args.pdf:
        from opsagent.eval.pdf_report import build_pdf

        print("PDF:", build_pdf(run_dir))
    print(json.dumps({"run_dir": str(run_dir), "stages": list(status)}, indent=2))


if __name__ == "__main__":
    main()
