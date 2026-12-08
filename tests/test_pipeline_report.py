"""Resumability, failure capture and PDF generation on a fast baselines-only pipeline."""
import pytest

pytest.importorskip("reportlab")

from tests_paths import REPO  # noqa: E402

from opsagent.eval.inferences import generate_inferences  # noqa: E402
from opsagent.eval.pdf_report import build_pdf  # noqa: E402
from opsagent.pipeline import Pipeline  # noqa: E402
from opsagent.utils import load_config, prepare_run_dir, read_json  # noqa: E402


@pytest.fixture
def pipe(tmp_path):
    cfg = load_config(REPO / "configs" / "smoke.yaml",
                      ["eval.llm_conditions=[]", "eval.episodes=4", "eval.baselines=[static, deadline_greedy]",
                       "ope.llm_target=false", "ope.n_logged=10", "ope.n_truth=8", "ope.n_online_eval=2",
                       "judge.policies=[static]", "judge.n_steps=8"])
    return Pipeline(cfg, prepare_run_dir(cfg, run_dir=tmp_path / "run"))


def test_resume_failure_capture_and_pdf(pipe):
    st = pipe.run_stages(["evaluate", "ope", "judge", "dpo", "report"], continue_on_error=True)
    assert st["evaluate"]["ok"] and st["ope"]["ok"] and st["judge"]["ok"] and st["report"]["ok"]
    assert st["dpo"]["ok"] is False and "traceback" in st["dpo"]  # no preference pairs -> recorded, not raised
    first = read_json(pipe.run / "status.json")["evaluate"]["seconds"]
    pipe.run_stages(["evaluate"])  # already complete -> skipped
    assert read_json(pipe.run / "status.json")["evaluate"]["seconds"] == first
    inf = generate_inferences(pipe.run)
    assert inf["caveats"][0].startswith("SMOKE RUN")
    pdf = build_pdf(pipe.run)
    assert pdf.exists() and pdf.stat().st_size > 5_000


def test_oom_backoff_shrinks_batches(pipe):
    before = pipe.cfg["eval"]["gen_batch_size"]
    pipe._shrink_batches()
    assert pipe.cfg["eval"]["gen_batch_size"] == max(1, before // 2)
    assert Pipeline._is_oom(RuntimeError("CUDA out of memory. Tried to allocate"))
    assert not Pipeline._is_oom(ValueError("bad"))


def test_run_stages_raises_without_continue(pipe):
    with pytest.raises(FileNotFoundError):
        pipe.run_stages(["dpo"])
