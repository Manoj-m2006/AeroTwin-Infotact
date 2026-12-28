"""Smoke tests for the AeroTwin CLI entrypoint."""

from __future__ import annotations

from pathlib import Path

from api.cli import main
from pinn.config import ExperimentConfig, ModelConfig, SamplingConfig, TrainingConfig


def test_cli_train_evaluate_compare(tmp_path: Path, capsys) -> None:
    cfg = ExperimentConfig(
        name="cli_smoke",
        model=ModelConfig(width=8, depth=1),
        sampling=SamplingConfig(n_f=32, n_b=16, val_nx=6, val_nt=6, val_nb=8),
        training=TrainingConfig(seed=0, device="cpu", steps=10, eval_every=10),
        eval_times=[0.5, 1.0],
    )
    cfg_path = cfg.to_json(tmp_path / "cfg.json")
    runs_dir = tmp_path / "runs"

    rc = main(
        [
            "train",
            "--config",
            str(cfg_path),
            "--runs-dir",
            str(runs_dir),
            "--ref-nx",
            "21",
            "--ref-nt",
            "20",
            "--quiet",
        ]
    )
    assert rc == 0
    run_dirs = [p for p in runs_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1

    rc_eval = main(
        ["evaluate", str(run_dirs[0]), "--ref-nx", "21", "--ref-nt", "20"]
    )
    assert rc_eval == 0
    out_eval = capsys.readouterr().out
    assert "final_rel_l2_pct" in out_eval

    md_path = tmp_path / "cmp.md"
    rc_cmp = main(["compare", "--runs-dir", str(runs_dir), "--out-md", str(md_path)])
    assert rc_cmp == 0
    assert md_path.exists()
    assert "cli_smoke" in md_path.read_text(encoding="utf-8")
