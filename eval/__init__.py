"""Evaluation metrics, automated FD validation, and diagnostic plotting."""

from eval.metrics import (
    ErrorMetrics,
    ResidualStats,
    compute_error_metrics,
    compute_residual_stats,
    evaluate_against_reference,
    evaluate_model_on_grid,
    interpolate_fd_at_time,
)

__all__ = [
    "ErrorMetrics",
    "ResidualStats",
    "compute_error_metrics",
    "compute_residual_stats",
    "evaluate_against_reference",
    "evaluate_model_on_grid",
    "interpolate_fd_at_time",
]
