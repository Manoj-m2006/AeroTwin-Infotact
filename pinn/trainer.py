"""Modular training pipeline for AeroTwin 1D transient heat PINNs."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import torch

from pinn.config import ExperimentConfig
from pinn.model import ConfigurableHeatPINN
from pinn.physics import compute_loss_components, weighted_total_loss
from pinn.repro import get_environment_info, resolve_device, set_seed
from pinn.sampling import (
    CollocationBatch,
    build_validation_batch,
    sample_residual_adaptive,
    sample_stratified,
    sample_uniform,
)


@dataclass
class TrainingResult:
    """Artifacts and telemetry returned from a completed training run."""

    model: ConfigurableHeatPINN
    config: ExperimentConfig
    device: torch.device
    duration_sec: float
    early_stopped: bool
    steps_completed: int
    loss_history: list[dict[str, float | int | str]] = field(default_factory=list)
    val_history: list[dict[str, float | int | str]] = field(default_factory=list)
    final_val_losses: dict[str, float] = field(default_factory=dict)
    env_info: dict[str, Any] = field(default_factory=dict)


class PINNTrainer:
    """Orchestrates reproducible Adam/AdamW + optional L-BFGS PINN training."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.device = resolve_device(config.training.device)

    def _build_optimizer(self, model: ConfigurableHeatPINN) -> torch.optim.Optimizer:
        tcfg = self.config.training
        if tcfg.optimizer == "adam":
            return torch.optim.Adam(
                model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
            )
        if tcfg.optimizer == "adamw":
            return torch.optim.AdamW(
                model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay
            )
        raise ValueError(f"Unsupported optimizer: {tcfg.optimizer!r}")

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        tcfg = self.config.training
        if tcfg.scheduler == "none":
            return None
        if tcfg.scheduler == "step":
            return torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=tcfg.scheduler_step_size, gamma=tcfg.scheduler_gamma
            )
        if tcfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, tcfg.steps)
            )
        raise ValueError(f"Unsupported scheduler: {tcfg.scheduler!r}")

    def _sample_batch(
        self,
        model: ConfigurableHeatPINN,
        n_f: int | None = None,
        allow_adaptive: bool = True,
    ) -> CollocationBatch:
        scfg = self.config.sampling
        pcfg = self.config.physics
        count_f = scfg.n_f if n_f is None else n_f

        if scfg.strategy == "adaptive_rar" and allow_adaptive:
            return sample_residual_adaptive(
                model=model,
                physics=pcfg,
                n_f=count_f,
                n_b=scfg.n_b,
                n_ic=scfg.n_ic,
                n_pool=scfg.n_pool,
                adaptive_fraction=scfg.adaptive_fraction,
                device=self.device,
            )
        if scfg.strategy == "stratified":
            return sample_stratified(pcfg, count_f, scfg.n_b, scfg.n_ic, self.device)
        return sample_uniform(pcfg, count_f, scfg.n_b, scfg.n_ic, self.device)

    def _evaluate_validation(
        self,
        model: ConfigurableHeatPINN,
        val_batch: CollocationBatch,
    ) -> dict[str, float]:
        was_training = model.training
        model.eval()
        comps = compute_loss_components(
            model=model,
            x_f=val_batch.x_f,
            t_f=val_batch.t_f,
            t_0=val_batch.t_0,
            t_1=val_batch.t_1,
            physics=self.config.physics,
            x_ic=val_batch.x_ic,
            use_ic_loss=not self.config.model.hard_ic,
        )
        total = weighted_total_loss(comps, self.config.training.weights)
        floats = comps.as_float_dict()
        floats["total"] = float(total.detach().item())
        if was_training:
            model.train()
        return floats

    def fit(
        self,
        model: ConfigurableHeatPINN | None = None,
        verbose: bool = False,
    ) -> TrainingResult:
        """Train a PINN model according to ``self.config`` and return telemetry."""
        tcfg = self.config.training
        scfg = self.config.sampling
        pcfg = self.config.physics
        use_ic_loss = not self.config.model.hard_ic

        set_seed(tcfg.seed)
        if model is None:
            model = ConfigurableHeatPINN(self.config.model, pcfg)
        model = model.to(self.device)

        val_batch = build_validation_batch(pcfg, scfg, self.device)
        optimizer = self._build_optimizer(model)
        scheduler = self._build_scheduler(optimizer)

        loss_history: list[dict[str, float | int | str]] = []
        val_history: list[dict[str, float | int | str]] = []
        early_stopped = False
        steps_completed = 0

        start_time = time.perf_counter()
        model.train()

        # Cached batch for adaptive RAR between resampling intervals
        cached_adaptive_batch: CollocationBatch | None = None

        for step in range(1, tcfg.steps + 1):
            optimizer.zero_grad()

            if scfg.strategy == "adaptive_rar":
                if (
                    cached_adaptive_batch is None
                    or step == 1
                    or (step - 1) % scfg.resample_every == 0
                ):
                    batch = self._sample_batch(model, allow_adaptive=True)
                    cached_adaptive_batch = batch
                else:
                    batch = cached_adaptive_batch
            else:
                batch = self._sample_batch(model, allow_adaptive=False)

            comps = compute_loss_components(
                model=model,
                x_f=batch.x_f,
                t_f=batch.t_f,
                t_0=batch.t_0,
                t_1=batch.t_1,
                physics=pcfg,
                x_ic=batch.x_ic,
                use_ic_loss=use_ic_loss,
            )
            loss = weighted_total_loss(comps, tcfg.weights)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            steps_completed = step
            total_val = float(loss.detach().item())
            comp_vals = comps.as_float_dict()
            current_lr = float(optimizer.param_groups[0]["lr"])

            loss_history.append(
                {
                    "step": step,
                    "stage": tcfg.optimizer,
                    "total": total_val,
                    "pde": comp_vals["pde"],
                    "bc0": comp_vals["bc0"],
                    "bc1": comp_vals["bc1"],
                    "ic": comp_vals["ic"],
                    "lr": current_lr,
                }
            )

            if step == 1 or step % tcfg.eval_every == 0 or step == tcfg.steps:
                val_losses = self._evaluate_validation(model, val_batch)
                val_history.append({"step": step, "stage": tcfg.optimizer, **val_losses})

            if verbose and (step == 1 or step % tcfg.log_every == 0 or step == tcfg.steps):
                print(
                    f"[{tcfg.optimizer.upper()}] Step {step:5d}/{tcfg.steps} | "
                    f"Loss: {total_val:.4e} (PDE: {comp_vals['pde']:.3e}, "
                    f"BC0: {comp_vals['bc0']:.3e}, BC1: {comp_vals['bc1']:.3e})"
                )

            if tcfg.early_stop_loss is not None and total_val <= tcfg.early_stop_loss:
                early_stopped = True
                if verbose:
                    print(f"Early stopping triggered at step {step} (loss={total_val:.4e})")
                break

        # Optional Stage-2 L-BFGS refinement on a fixed collocation batch
        if tcfg.use_lbfgs:
            lbfgs_n_f = tcfg.lbfgs_n_f if tcfg.lbfgs_n_f is not None else scfg.n_f
            lbfgs_batch = self._sample_batch(
                model,
                n_f=lbfgs_n_f,
                allow_adaptive=(scfg.strategy == "adaptive_rar"),
            )
            lbfgs = torch.optim.LBFGS(
                model.parameters(),
                lr=tcfg.lbfgs_lr,
                max_iter=tcfg.lbfgs_max_iter,
                history_size=tcfg.lbfgs_history_size,
                line_search_fn="strong_wolfe",
            )
            lbfgs_eval_counter = {"n": 0}
            model.train()

            def closure() -> torch.Tensor:
                lbfgs.zero_grad()
                comps_l = compute_loss_components(
                    model=model,
                    x_f=lbfgs_batch.x_f,
                    t_f=lbfgs_batch.t_f,
                    t_0=lbfgs_batch.t_0,
                    t_1=lbfgs_batch.t_1,
                    physics=pcfg,
                    x_ic=lbfgs_batch.x_ic,
                    use_ic_loss=use_ic_loss,
                )
                loss_l = weighted_total_loss(comps_l, tcfg.weights)
                loss_l.backward()
                lbfgs_eval_counter["n"] += 1
                comp_l_vals = comps_l.as_float_dict()
                loss_history.append(
                    {
                        "step": steps_completed + lbfgs_eval_counter["n"],
                        "stage": "lbfgs",
                        "total": float(loss_l.detach().item()),
                        "pde": comp_l_vals["pde"],
                        "bc0": comp_l_vals["bc0"],
                        "bc1": comp_l_vals["bc1"],
                        "ic": comp_l_vals["ic"],
                        "lr": tcfg.lbfgs_lr,
                    }
                )
                return loss_l

            lbfgs.step(closure)
            steps_completed += lbfgs_eval_counter["n"]
            val_losses_after = self._evaluate_validation(model, val_batch)
            val_history.append({"step": steps_completed, "stage": "lbfgs", **val_losses_after})
            if verbose:
                print(
                    f"[LBFGS] Done ({lbfgs_eval_counter['n']} evals) | "
                    f"Val Loss: {val_losses_after['total']:.4e}"
                )

        duration_sec = time.perf_counter() - start_time
        final_val_losses = self._evaluate_validation(model, val_batch)

        return TrainingResult(
            model=model,
            config=self.config,
            device=self.device,
            duration_sec=duration_sec,
            early_stopped=early_stopped,
            steps_completed=steps_completed,
            loss_history=loss_history,
            val_history=val_history,
            final_val_losses=final_val_losses,
            env_info=get_environment_info(self.device),
        )
