"""Experiment run tracking and Markdown/CSV comparison report generation."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from pinn.checkpoints import save_checkpoint
from pinn.trainer import TrainingResult


def _safe_slug(name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in name.strip())
    return cleaned.strip("_") or "experiment"


def save_loss_history_csv(
    history: list[dict[str, float | int | str]],
    out_path: str | Path,
) -> Path:
    """Persist training or validation loss history rows to CSV."""
    csv_path = Path(out_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        csv_path.write_text("", encoding="utf-8")
        return csv_path

    fieldnames = list(history[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    return csv_path


class ExperimentTracker:
    """Creates structured timestamped run directories and persists experiment artifacts."""

    def __init__(self, root_dir: str | Path = "runs") -> None:
        self.root_dir = Path(root_dir)

    def create_run_dir(self, experiment_name: str, seed: int | None = None) -> Path:
        """Allocate a unique run directory under ``root_dir``."""
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        slug = _safe_slug(experiment_name)
        suffix = f"_s{seed}" if seed is not None else ""
        run_dir = self.root_dir / f"{slug}{suffix}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def record_run(
        self,
        result: TrainingResult,
        eval_metrics: dict[str, Any] | None = None,
        run_dir: str | Path | None = None,
    ) -> Path:
        """Save config, weights, metrics, metadata, and loss histories for a run."""
        target_dir = (
            Path(run_dir)
            if run_dir is not None
            else self.create_run_dir(result.config.name, seed=result.config.training.seed)
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        combined_metrics: dict[str, Any] = {
            "name": result.config.name,
            "seed": result.config.training.seed,
            "steps_completed": result.steps_completed,
            "early_stopped": result.early_stopped,
            "duration_sec": round(result.duration_sec, 4),
            "final_val_losses": result.final_val_losses,
        }
        if eval_metrics is not None:
            combined_metrics.update(eval_metrics)

        save_checkpoint(
            target_dir,
            model=result.model,
            config=result.config,
            metrics=combined_metrics,
            extra_metadata={
                "duration_sec": result.duration_sec,
                "steps_completed": result.steps_completed,
                "early_stopped": result.early_stopped,
                "environment": result.env_info,
            },
        )
        save_loss_history_csv(result.loss_history, target_dir / "loss_history.csv")
        if result.val_history:
            save_loss_history_csv(result.val_history, target_dir / "val_history.csv")
        return target_dir


def load_experiment_runs(root_dir: str | Path = "runs") -> list[dict[str, Any]]:
    """Scan run subdirectories and return flattened summary dicts sorted by error."""
    base = Path(root_dir)
    if not base.exists():
        return []

    rows: list[dict[str, Any]] = []
    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        metrics_path = child / "metrics.json"
        config_path = child / "config.json"
        if not metrics_path.exists():
            continue

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        cfg = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}

        training = cfg.get("training", {})
        sampling = cfg.get("sampling", {})
        model = cfg.get("model", {})
        val_losses = metrics.get("final_val_losses", {})
        agg = metrics.get("aggregate", {})
        res = metrics.get("pde_residual", {})

        rows.append(
            {
                "run_dir": child.name,
                "name": metrics.get("name", cfg.get("name", child.name)),
                "seed": metrics.get("seed", training.get("seed")),
                "optimizer": training.get("optimizer", ""),
                "use_lbfgs": training.get("use_lbfgs", False),
                "sampler": sampling.get("strategy", ""),
                "activation": model.get("activation", ""),
                "width": model.get("width"),
                "depth": model.get("depth"),
                "final_rel_l2_pct": metrics.get("final_rel_l2_pct"),
                "agg_rel_l2_pct": agg.get("rel_l2_pct"),
                "mae": agg.get("mae"),
                "max_abs_error": agg.get("max_abs_error"),
                "residual_rms": res.get("rms"),
                "final_val_loss": val_losses.get("total"),
                "duration_sec": metrics.get("duration_sec"),
            }
        )

    def _sort_key(row: dict[str, Any]) -> tuple[int, float]:
        err = row.get("final_rel_l2_pct")
        if err is None:
            return (1, float("inf"))
        return (0, float(err))

    rows.sort(key=_sort_key)
    return rows


def _fmt_float(val: Any, digits: int = 4, scientific: bool = False) -> str:
    if val is None:
        return "—"
    if scientific:
        return f"{float(val):.3e}"
    return f"{float(val):.{digits}f}"


def generate_comparison_report(
    runs: list[dict[str, Any]],
    markdown_path: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> str:
    """Build a Markdown comparison table (and optionally write Markdown/CSV files)."""
    header = (
        "| Run | Seed | Sampler | Optimizer | L-BFGS | Final Rel L2 (%) | "
        "Agg Rel L2 (%) | Residual RMS | Val Loss | Time (s) |\n"
        "| --- | ---: | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for r in runs:
        lines.append(
            "| {name} | {seed} | {sampler} | {opt} | {lbfgs} | {fl2} | {al2} | {rms} | {vl} | {dur} |".format(
                name=r.get("name", ""),
                seed=r.get("seed", "—"),
                sampler=r.get("sampler", "—"),
                opt=r.get("optimizer", "—"),
                lbfgs="yes" if r.get("use_lbfgs") else "no",
                fl2=_fmt_float(r.get("final_rel_l2_pct"), 4),
                al2=_fmt_float(r.get("agg_rel_l2_pct"), 4),
                rms=_fmt_float(r.get("residual_rms"), scientific=True),
                vl=_fmt_float(r.get("final_val_loss"), scientific=True),
                dur=_fmt_float(r.get("duration_sec"), 2),
            )
        )

    markdown = "\n".join(lines) + "\n"
    if markdown_path is not None:
        md_file = Path(markdown_path)
        md_file.parent.mkdir(parents=True, exist_ok=True)
        md_file.write_text(markdown, encoding="utf-8")

    if csv_path is not None and runs:
        c_file = Path(csv_path)
        c_file.parent.mkdir(parents=True, exist_ok=True)
        with c_file.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(runs[0].keys()))
            writer.writeheader()
            writer.writerows(runs)

    return markdown
