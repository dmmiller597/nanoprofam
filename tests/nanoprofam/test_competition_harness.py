from pathlib import Path

from omegaconf import OmegaConf

from scripts.eval_profam import _build_eligibility_gates
from src.nanoprofam.report import generate, log_section, reset
from src.nanoprofam.utils.callbacks import WallClockBudgetCallback


def test_report_generation_writes_markdown(tmp_path: Path):
    report_path = tmp_path / "report.md"
    reset()
    log_section("Section A", {"foo": 1})
    written = generate(
        str(report_path),
        artifact_paths={"scorecard": str(tmp_path / "scorecard.json")},
        runtime_hours=1.25,
        hardware_fingerprint="A100|80GB",
        metadata={"seed": 7},
    )
    assert written == str(report_path)
    text = report_path.read_text(encoding="utf-8")
    assert "Nanoprofam Canonical Report" in text
    assert "runtime_hours" in text
    assert "Section A" in text


def test_eligibility_gates_respect_runtime_and_hardware():
    cfg = OmegaConf.create({"seed": 123})
    gates = _build_eligibility_gates(
        runtime_hours=23.99,
        max_runtime_hours=24.0,
        require_a100=True,
        hardware={"is_a100": True},
        cfg=cfg,
        checkpoint_ok=True,
        proteingym_spearman=0.42,
        per_residue_metrics={"val": {"per_residue_nll": 1.0, "per_residue_perplexity": 2.0}},
    )
    assert gates["budget_24h_a100"]["pass"]
    assert gates["reproducibility"]["pass"]
    assert gates["checkpoint_integrity"]["pass"]
    assert gates["evaluation_integrity"]["pass"]
    assert gates["sanity_thresholds"]["pass"]


def test_eligibility_gate_fails_without_runtime():
    cfg = OmegaConf.create({"seed": 123})
    gates = _build_eligibility_gates(
        runtime_hours=None,
        max_runtime_hours=24.0,
        require_a100=False,
        hardware={"is_a100": False},
        cfg=cfg,
        checkpoint_ok=True,
        proteingym_spearman=0.42,
        per_residue_metrics={"val": {"per_residue_nll": 1.0, "per_residue_perplexity": 2.0}},
    )
    assert not gates["budget_24h_a100"]["pass"]


def test_wallclock_budget_callback_stops_and_writes_runtime(tmp_path: Path):
    callback = WallClockBudgetCallback(max_hours=0.0001)

    class DummyTrainer:
        def __init__(self):
            self.default_root_dir = str(tmp_path)
            self.should_stop = False

    trainer = DummyTrainer()
    callback.on_fit_start(trainer, None)
    callback._fit_start_time -= 10.0  # simulate elapsed wall-clock
    callback.on_train_batch_end(trainer, None, outputs=None, batch=None, batch_idx=0)
    callback.on_fit_end(trainer, None)

    assert trainer.should_stop
    runtime_file = tmp_path / "training_runtime.json"
    assert runtime_file.exists()
