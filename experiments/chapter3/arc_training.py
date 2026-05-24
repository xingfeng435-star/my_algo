from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from experiments.chapter3.arc import (
    ARCResidualCompensator,
    build_compensation_input,
    compose_action,
    residual_regularization_loss,
    source_consistency_loss,
)
from ugv_experiments.results import load_records, scalar_value, vector_value


@dataclass(frozen=True)
class ARCTrainingConfig:
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 3.0e-4
    source_consistency_weight: float = 1.0
    residual_regularization_weight: float = 0.1
    action_continuity_weight: float = 0.05
    alpha_delta: float = 0.3
    seed: int = 0
    device: str = "cpu"


@dataclass(frozen=True)
class ARCTrainingResult:
    checkpoint_path: str
    records: int
    epochs: int
    final_loss: float
    residual_mse: float
    source_consistency: float
    residual_regularization: float
    action_continuity: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def train_arc_from_path(
    records_path: Path,
    checkpoint_path: Path,
    *,
    config: ARCTrainingConfig = ARCTrainingConfig(),
) -> ARCTrainingResult:
    return train_arc(load_records(records_path), checkpoint_path, config=config)


def train_arc(
    records: Sequence[Mapping[str, Any]],
    checkpoint_path: Path,
    *,
    config: ARCTrainingConfig = ARCTrainingConfig(),
) -> ARCTrainingResult:
    if not records:
        raise ValueError("ARC training requires at least one rollout record.")
    if config.epochs <= 0:
        raise ValueError("epochs must be positive")
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    batch = _build_training_tensors(records, device=device)
    model = ARCResidualCompensator(alpha_delta=config.alpha_delta).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    count = batch["compensation_input"].shape[0]
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)
    last_metrics: Dict[str, Tensor] = {}

    for _epoch in range(config.epochs):
        permutation = torch.randperm(count, generator=generator, device=device)
        for start in range(0, count, config.batch_size):
            index = permutation[start : start + config.batch_size]
            metrics = _loss_terms(model, batch, index=index, config=config)
            optimizer.zero_grad(set_to_none=True)
            metrics["loss"].backward()
            optimizer.step()
            last_metrics = metrics

    with torch.no_grad():
        final_metrics = _loss_terms(model, batch, index=None, config=config)
    if not last_metrics:
        last_metrics = final_metrics

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "metrics": {key: float(value.detach().cpu()) for key, value in final_metrics.items()},
        },
        checkpoint_path,
    )

    return ARCTrainingResult(
        checkpoint_path=str(checkpoint_path),
        records=count,
        epochs=config.epochs,
        final_loss=float(final_metrics["loss"].detach().cpu()),
        residual_mse=float(final_metrics["residual_mse"].detach().cpu()),
        source_consistency=float(final_metrics["source_consistency"].detach().cpu()),
        residual_regularization=float(final_metrics["residual_regularization"].detach().cpu()),
        action_continuity=float(final_metrics["action_continuity"].detach().cpu()),
    )


def _build_training_tensors(records: Sequence[Mapping[str, Any]], *, device: torch.device) -> Dict[str, Tensor]:
    compensation_inputs = []
    target_residuals = []
    source_actions = []
    previous_actions = []
    source_masks = []

    for record in records:
        control = vector_value(record, "control_state", "state_velocity", length=3)
        source_action = vector_value(record, "source_action", "base_action", length=2)
        previous = vector_value(record, "previous_executed_action", "previous_action", "prev_action", length=2)
        second_previous = vector_value(
            record,
            "second_previous_executed_action",
            "second_previous_action",
            "prev2_action",
            length=2,
        )
        if _has_any(record, "target_residual", "residual_target", "residual_action"):
            target_residual = vector_value(record, "target_residual", "residual_target", "residual_action", length=2)
        else:
            target_action = vector_value(record, "target_action", "executed_action", "expert_action", length=2)
            target_residual = [target_action[i] - source_action[i] for i in range(2)]

        compensation_inputs.append(build_compensation_input(control, source_action, previous, second_previous))
        target_residuals.append(torch.as_tensor(target_residual, dtype=torch.float32))
        source_actions.append(torch.as_tensor(source_action, dtype=torch.float32))
        previous_actions.append(torch.as_tensor(previous, dtype=torch.float32))
        source_masks.append(_is_source_domain(record))

    return {
        "compensation_input": torch.stack(compensation_inputs).to(device=device),
        "target_residual": torch.stack(target_residuals).to(device=device),
        "source_action": torch.stack(source_actions).to(device=device),
        "previous_action": torch.stack(previous_actions).to(device=device),
        "source_mask": torch.as_tensor(source_masks, dtype=torch.bool, device=device),
    }


def _loss_terms(
    model: ARCResidualCompensator,
    batch: Mapping[str, Tensor],
    *,
    index: Optional[Tensor],
    config: ARCTrainingConfig,
) -> Dict[str, Tensor]:
    if index is None:
        compensation_input = batch["compensation_input"]
        target_residual = batch["target_residual"]
        source_action = batch["source_action"]
        previous_action = batch["previous_action"]
        source_mask = batch["source_mask"]
    else:
        compensation_input = batch["compensation_input"][index]
        target_residual = batch["target_residual"][index]
        source_action = batch["source_action"][index]
        previous_action = batch["previous_action"][index]
        source_mask = batch["source_mask"][index]

    residual = model(compensation_input)
    residual_mse = F.mse_loss(residual, target_residual)
    source_term = _safe_source_consistency(residual, source_mask)
    target_term = _safe_target_regularization(residual, ~source_mask)
    action = compose_action(source_action, residual)
    continuity = F.mse_loss(action, previous_action)
    loss = (
        residual_mse
        + config.source_consistency_weight * source_term
        + config.residual_regularization_weight * target_term
        + config.action_continuity_weight * continuity
    )
    return {
        "loss": loss,
        "residual_mse": residual_mse,
        "source_consistency": source_term,
        "residual_regularization": target_term,
        "action_continuity": continuity,
    }


def _safe_source_consistency(residual: Tensor, mask: Tensor) -> Tensor:
    if not bool(mask.any()):
        return residual.new_tensor(0.0)
    return source_consistency_loss(residual[mask])


def _safe_target_regularization(residual: Tensor, mask: Tensor) -> Tensor:
    if not bool(mask.any()):
        return residual.new_tensor(0.0)
    return residual_regularization_loss(residual[mask])


def _has_any(record: Mapping[str, Any], *names: str) -> bool:
    return any(name in record for name in names)


def _is_source_domain(record: Mapping[str, Any]) -> bool:
    for name in ("is_source_domain", "source_domain", "is_source", "source"):
        if name in record:
            value = record[name]
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            return str(value).strip().lower() in {"1", "true", "yes", "source"}
    try:
        return int(scalar_value(record, "dynamics_shift_id", "shift_id", default=0.0)) == 0
    except ValueError:
        return False
