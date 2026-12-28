"""Unit tests for evaluation metrics and automated FD validation."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from eval.metrics import (
    compute_error_metrics,
    compute_residual_stats,
    evaluate_against_reference,
    interpolate_fd_at_time,
)
from pinn.config import PhysicsConfig
from pinn.model import ConfigurableHeatPINN
from reference import solve_crank_nicolson


def test_error_metrics_exact_and_constant_offset() -> None:
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    zero = compute_error_metrics(ref, ref)
    assert zero.rel_l2_pct == 0.0
    assert zero.mae == 0.0
    assert zero.rmse == 0.0
    assert zero.max_abs_error == 0.0

    offset = compute_error_metrics(ref + 0.5, ref)
    assert offset.mae == pytest.approx(0.5)
    assert offset.rmse == pytest.approx(0.5)
    assert offset.max_abs_error == pytest.approx(0.5)
    expected_rel = np.linalg.norm(np.full_like(ref, 0.5)) / np.linalg.norm(ref) * 100.0
    assert offset.rel_l2_pct == pytest.approx(expected_rel)


def test_error_metrics_zero_reference_and_shape_validation() -> None:
    zeros = np.zeros(5)
    assert compute_error_metrics(zeros, zeros).rel_l2_pct == 0.0
    assert np.isinf(compute_error_metrics(np.ones(5), zeros).rel_l2_pct)

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_error_metrics(np.zeros(4), np.zeros(5))

    with pytest.raises(ValueError, match="finite"):
        compute_error_metrics(np.array([np.nan]), np.array([1.0]))


def test_residual_stats() -> None:
    arr = np.linspace(-1.0, 1.0, 101)
    stats = compute_residual_stats(arr)
    assert stats.max_abs == pytest.approx(1.0)
    assert stats.p95_abs == pytest.approx(float(np.percentile(np.abs(arr), 95)))
    assert stats.mean_abs == pytest.approx(np.mean(np.abs(arr)))
    assert stats.rms == pytest.approx(np.sqrt(np.mean(arr**2)))

    stats_t = compute_residual_stats(torch.tensor(arr))
    assert stats_t.max_abs == pytest.approx(1.0)


def test_interpolate_fd_at_time() -> None:
    ref = solve_crank_nicolson(fo=0.1, bi=2.5, nx=21, nt=10)
    mid = interpolate_fd_at_time(ref, 0.55)
    expected = 0.5 * (ref.theta[5] + ref.theta[6])
    np.testing.assert_allclose(mid, expected, atol=1e-12)

    with pytest.raises(ValueError, match="outside reference range"):
        interpolate_fd_at_time(ref, 1.5)


def test_evaluate_against_reference_structure() -> None:
    physics = PhysicsConfig()
    ref = solve_crank_nicolson(fo=physics.fo, bi=physics.bi, nx=31, nt=50)
    model = ConfigurableHeatPINN(physics_config=physics)

    report = evaluate_against_reference(
        model=model,
        ref=ref,
        physics=physics,
        eval_times=[0.2, 0.5, 1.0],
        residual_nx=10,
        residual_nt=10,
    )
    assert report["reference_method"] == "crank_nicolson"
    assert set(report["per_time"].keys()) == {"0.2", "0.5", "1"}
    assert "rel_l2_pct" in report["aggregate"]
    assert "p95_abs" in report["pde_residual"]
    assert np.isfinite(report["final_rel_l2_pct"])
