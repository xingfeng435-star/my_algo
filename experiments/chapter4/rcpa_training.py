from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from experiments.chapter4.rcpa import (
    DEFAULT_FEATURE_DIM,
    DEFAULT_FORBID_PENALTY,
    DEFAULT_SOFT_PENALTY,
    RCPAModulator,
    RuleConditionSpec,
    default_rule_consistency_loss,
    rule_reward,
)
from ugv_experiments.results import int_value, load_records, vector_value


@dataclass(frozen=True)
class RCPATrainingConfig:
    epochs: int = 50
    batch_size: int = 256
    learning_rate: float = 3.0e-4
    consistency_weight: float = 1.0
    rule_reward_weight: float = 0.1
    seed: int = 0
    device: str = "cpu"
    feature_dim: int = DEFAULT_FEATURE_DIM
    eta_dim: int = 4
    soft_penalty: float = DEFAULT_SOFT_PENALTY
    forbid_penalty: float = DEFAULT_FORBID_PENALTY


@dataclass(frozen=True)
class RCPATrainingResult:
    checkpoint_path: str
    records: int
    epochs: int
    final_loss: float
    feature_mse: float
    consistency: float
    rule_reward_term: float

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def train_rcpa_from_path(
    records_path: Path,
    checkpoint_path: Path,
    *,
    config: RCPATrainingConfig = RCPATrainingConfig(),
) -> RCPATrainingResult:
    return train_rcpa(load_records(records_path), checkpoint_path, config=config)


def train_rcpa(
    records: Sequence[Mapping[str, Any]],
    checkpoint_path: Path,
    *,
    config: RCPATrainingConfig = RCPATrainingConfig(),
) -> RCPATrainingResult:
    if not records:
        raise ValueError("RCPA training requires at least one rule-adaptation record.")
    if config.epochs <= 0:
        raise ValueError("epochs must be positive")
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")

    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    spec = RuleConditionSpec(feature_dim=config.feature_dim, eta_dim=config.eta_dim)
    batch = _build_training_tensors(records, device=device, config=config)
    model = RCPAModulator(spec=spec).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    count = batch["features"].shape[0]
    generator = torch.Generator(device=device)
    generator.manual_seed(config.seed)

    for _epoch in range(config.epochs):
        permutation = torch.randperm(count, generator=generator, device=device)
        for start in range(0, count, config.batch_size):
            index = permutation[start : start + config.batch_size]
            metrics = _loss_terms(model, batch, index=index, config=config)
            optimizer.zero_grad(set_to_none=True)
            metrics["loss"].backward()
            optimizer.step()

    with torch.no_grad():
        final_metrics = _loss_terms(model, batch, index=None, config=config)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": asdict(config),
            "spec": asdict(spec),
            "metrics": {key: float(value.detach().cpu()) for key, value in final_metrics.items()},
        },
        checkpoint_path,
    )

    return RCPATrainingResult(
        checkpoint_path=str(checkpoint_path),
        records=count,
        epochs=config.epochs,
        final_loss=float(final_metrics["loss"].detach().cpu()),
        feature_mse=float(final_metrics["feature_mse"].detach().cpu()),
        consistency=float(final_metrics["consistency"].detach().cpu()),
        rule_reward_term=float(final_metrics["rule_reward_term"].detach().cpu()),
    )


def _build_training_tensors(
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    config: RCPATrainingConfig,
) -> Dict[str, Tensor]:
    features = []
    targets = []
    etas = []
    rule_ids = []
    in_rule_region = []

    for record in records:
        feature = vector_value(record, "features", "base_features", "policy_features", length=config.feature_dim)
        if _has_any(record, "target_features", "adapted_features"):
            target = vector_value(record, "target_features", "adapted_features", length=config.feature_dim)
        else:
            target = feature
        eta = vector_value(record, "eta", "rule_region_state", length=config.eta_dim)
        rule_id = int_value(record, "rule_id", "rule")
        trigger = float(_read(record, "in_rule_region", "rule_region", default=0.0))
        features.append(torch.as_tensor(feature, dtype=torch.float32))
        targets.append(torch.as_tensor(target, dtype=torch.float32))
        etas.append(torch.as_tensor(eta, dtype=torch.float32))
        rule_ids.append(rule_id)
        in_rule_region.append(trigger)

    return {
        "features": torch.stack(features).to(device=device),
        "target_features": torch.stack(targets).to(device=device),
        "eta": torch.stack(etas).to(device=device),
        "rule_id": torch.as_tensor(rule_ids, dtype=torch.long, device=device),
        "in_rule_region": torch.as_tensor(in_rule_region, dtype=torch.float32, device=device),
    }


def _loss_terms(
    model: RCPAModulator,
    batch: Mapping[str, Tensor],
    *,
    index: Optional[Tensor],
    config: RCPATrainingConfig,
) -> Dict[str, Tensor]:
    if index is None:
        features = batch["features"]
        target_features = batch["target_features"]
        eta = batch["eta"]
        rule_id = batch["rule_id"]
        in_rule_region = batch["in_rule_region"]
    else:
        features = batch["features"][index]
        target_features = batch["target_features"][index]
        eta = batch["eta"][index]
        rule_id = batch["rule_id"][index]
        in_rule_region = batch["in_rule_region"][index]

    modulated = model(features, rule_id, eta)
    feature_mse = F.mse_loss(modulated, target_features)
    consistency = default_rule_consistency_loss(model.encoder, model.film, eta, spec=model.spec)
    reward = rule_reward(
        rule_id,
        in_rule_region,
        soft_penalty=config.soft_penalty,
        forbid_penalty=config.forbid_penalty,
    )
    rule_reward_term = -reward.mean()
    loss = feature_mse + config.consistency_weight * consistency + config.rule_reward_weight * rule_reward_term
    return {
        "loss": loss,
        "feature_mse": feature_mse,
        "consistency": consistency,
        "rule_reward_term": rule_reward_term,
    }


def _has_any(record: Mapping[str, Any], *names: str) -> bool:
    return any(name in record for name in names)


def _read(record: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in record:
            return record[name]
    extras = record.get("extras")
    if isinstance(extras, Mapping):
        for name in names:
            if name in extras:
                return extras[name]
    metadata = record.get("metadata")
    if isinstance(metadata, Mapping):
        for name in names:
            if name in metadata:
                return metadata[name]
    return default
