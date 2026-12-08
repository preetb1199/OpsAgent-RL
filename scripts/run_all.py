#!/usr/bin/env python
"""Fully autonomous driver: checks -> unit tests -> offline smoke -> main experiment -> FINAL_REPORT.pdf.

    python scripts/run_all.py                 # auto-select profile from hardware
    python scripts/run_all.py --profile local # force a profile: full | pilot | local | smoke

Resumable: re-running continues from the last completed stage in results/main_<profile>/.
Progress is written to results/progress.json; the final PDF is copied to results/FINAL_REPORT.pdf.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from dotenv_shim import load_dotenv  # noqa: E402

PROGRESS = ROOT / "results" / "progress.json"


def progress(step: str, **kw) -> None:
    PROGRESS.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {"steps": []}
    data["steps"].append({"step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **kw})
    data["current"] = step
    PROGRESS.write_text(json.dumps(data, indent=2))
    print(f"[run_all] {step} {kw if kw else ''}", flush=True)


def detect_hardware() -> dict:
    info = {"device": "cpu", "gpu_mem_gb": 0.0, "gpu": None}
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info.update(device="cuda", gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 1))
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            info.update(device="mps")
    except ImportError:
        info["device"] = "none"
    return info


def choose_profile(hw: dict) -> str:
    if hw["device"] == "cuda" and hw["gpu_mem_gb"] >= 38:
        return "full"
    if hw["device"] == "cuda" and hw["gpu_mem_gb"] >= 14:
        return "pilot"
    return "local"


def run_pipeline(config: Path, run_dir: Path, continue_on_error: bool) -> dict:
    from opsagent.pipeline import Pipeline
    from opsagent.utils import load_config, prepare_run_dir, setup_logging

    cfg = load_config(config)
    rd = prepare_run_dir(cfg, run_dir=run_dir)
    setup_logging("INFO", rd / "run.log")
    return Pipeline(cfg, rd).run_stages(continue_on_error=continue_on_error)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="auto", choices=["auto", "full", "pilot", "local", "smoke"])
    ap.add_argument("--skip-tests", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    hw = detect_hardware()
    if hw["device"] == "none":
        progress("error", message="torch not installed: pip install -r requirements.txt")
        return 2
    profile = choose_profile(hw) if args.profile == "auto" else args.profile
    progress("start", hardware=hw, profile=profile)

    if not args.skip_tests:
        progress("unit_tests")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x"], cwd=ROOT, capture_output=True, text=True)
        (ROOT / "results").mkdir(exist_ok=True)
        (ROOT / "results" / "pytest.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0:
            progress("unit_tests_failed", log="results/pytest.log")
            return 1
        progress("unit_tests_passed", summary=r.stdout.strip().splitlines()[-1] if r.stdout.strip() else "")

    if not args.skip_smoke:
        progress("smoke")
        st = run_pipeline(ROOT / "configs" / "smoke.yaml", ROOT / "results" / "smoke_check", continue_on_error=True)
        bad = [k for k, v in st.items() if not v.get("ok")]
        if bad:
            progress("smoke_failed", stages=bad, see="results/smoke_check/status.json")
            return 1
        progress("smoke_passed")
        if profile == "smoke":
            from opsagent.eval.pdf_report import build_pdf

            pdf = build_pdf(ROOT / "results" / "smoke_check")
            shutil.copy(pdf, ROOT / "results" / "FINAL_REPORT.pdf")
            progress("done", pdf="results/FINAL_REPORT.pdf")
            return 0

    run_dir = ROOT / "results" / f"main_{profile}"
    progress("main_experiment", config=f"configs/{profile}.yaml", run_dir=str(run_dir.relative_to(ROOT)))
    st = run_pipeline(ROOT / "configs" / f"{profile}.yaml", run_dir, continue_on_error=True)
    failed = [k for k, v in st.items() if not v.get("ok")]
    progress("main_experiment_finished", failed_stages=failed)

    from opsagent.eval.pdf_report import build_pdf

    pdf = build_pdf(run_dir)
    shutil.copy(pdf, ROOT / "results" / "FINAL_REPORT.pdf")
    progress("done", pdf="results/FINAL_REPORT.pdf", run_report=str((run_dir / "REPORT.md").relative_to(ROOT)),
             failed_stages=failed)
    return 0 if not failed else 3


if __name__ == "__main__":
    sys.exit(main())
