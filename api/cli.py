"""Command-line interface for running, evaluating, and comparing AeroTwin experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from api.simulator import AeroTwinSimulator
from pinn.config import ExperimentConfig
from pinn.experiments import (
    ExperimentTracker,
    generate_comparison_report,
    load_experiment_runs,
)
from reference import solve_reference


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = ExperimentConfig.from_json(args.config) if args.config else ExperimentConfig()
    if args.seed is not None:
        cfg.training.seed = args.seed
    if args.steps is not None:
        cfg.training.steps = args.steps
    if args.name is not None:
        cfg.name = args.name
    if args.device is not None:
        cfg.training.device = args.device

    sim = AeroTwinSimulator(cfg)
    result = sim.train(verbose=not args.quiet)
    ref = solve_reference(cfg.physics, method=args.ref_method, nx=args.ref_nx, nt=args.ref_nt)
    metrics = sim.evaluate(reference=ref)

    tracker = ExperimentTracker(args.runs_dir)
    run_dir = tracker.record_run(result, eval_metrics=metrics)

    print(f"\nSaved run to: {run_dir}")
    print(f"Final Relative L2 error (t={metrics['final_time']}): {metrics['final_rel_l2_pct']:.4f}%")
    print(f"Aggregate Relative L2 error: {metrics['aggregate']['rel_l2_pct']:.4f}%")
    print(f"PDE Residual RMS: {metrics['pde_residual']['rms']:.4e}")
    print(f"Wall time: {result.duration_sec:.2f}s")
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    sim = AeroTwinSimulator.load(args.checkpoint, device=args.device)
    ref = solve_reference(
        sim.config.physics, method=args.ref_method, nx=args.ref_nx, nt=args.ref_nt
    )
    metrics = sim.evaluate(reference=ref)
    print(json.dumps(metrics, indent=2))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    runs = load_experiment_runs(args.runs_dir)
    if not runs:
        print(f"No experiment runs found in {args.runs_dir}")
        return 0
    md = generate_comparison_report(
        runs,
        markdown_path=args.out_md,
        csv_path=args.out_csv,
    )
    print(md)
    if args.out_md:
        print(f"Wrote Markdown report to {args.out_md}")
    if args.out_csv:
        print(f"Wrote CSV report to {args.out_csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser for ``python -m api``."""
    parser = argparse.ArgumentParser(
        prog="python -m api",
        description="AeroTwin 1D transient heat PINN experiment runner.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train and validate a PINN from a JSON config.")
    p_train.add_argument("--config", type=Path, default=None, help="Path to ExperimentConfig JSON.")
    p_train.add_argument("--name", type=str, default=None, help="Override experiment name.")
    p_train.add_argument("--seed", type=int, default=None, help="Override random seed.")
    p_train.add_argument("--steps", type=int, default=None, help="Override first-stage steps.")
    p_train.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None)
    p_train.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_train.add_argument("--ref-method", choices=("crank_nicolson", "ftcs"), default="crank_nicolson")
    p_train.add_argument("--ref-nx", type=int, default=201)
    p_train.add_argument("--ref-nt", type=int, default=None)
    p_train.add_argument("--quiet", action="store_true", help="Suppress per-interval training logs.")
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="Evaluate a saved checkpoint against FD reference.")
    p_eval.add_argument("checkpoint", type=Path, help="Path to checkpoint directory.")
    p_eval.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_eval.add_argument("--ref-method", choices=("crank_nicolson", "ftcs"), default="crank_nicolson")
    p_eval.add_argument("--ref-nx", type=int, default=201)
    p_eval.add_argument("--ref-nt", type=int, default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_cmp = sub.add_parser("compare", help="Generate a comparison table from saved runs.")
    p_cmp.add_argument("--runs-dir", type=Path, default=Path("runs"))
    p_cmp.add_argument("--out-md", type=Path, default=None, help="Optional output Markdown path.")
    p_cmp.add_argument("--out-csv", type=Path, default=None, help="Optional output CSV path.")
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
