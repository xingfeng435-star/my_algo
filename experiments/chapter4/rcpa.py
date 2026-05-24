from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F


RULE_R0 = 0
RULE_R1 = 1
RULE_R2 = 2
NUM_RULES = 3

DEFAULT_ETA_DIM = 4
DEFAULT_CONDITION_DIM = NUM_RULES + DEFAULT_ETA_DIM
DEFAULT_RULE_HIDDEN_DIM = 32
DEFAULT_RULE_EMBED_DIM = 16
DEFAULT_FEATURE_DIM = 256
DEFAULT_CONSISTENCY_WEIGHT = 1.0
DEFAULT_SOFT_PENALTY = 0.04
DEFAULT_FORBID_PENALTY = 0.25

RuleId = Union[int, Tensor]


@dataclass(frozen=True)
class RuleConditionSpec:
    """Dimensions for the RCPA rule condition pathway."""

    num_rules: int = NUM_RULES
    eta_dim: int = DEFAULT_ETA_DIM
    rule_hidden_dim: int = DEFAULT_RULE_HIDDEN_DIM
    rule_embed_dim: int = DEFAULT_RULE_EMBED_DIM
    feature_dim: int = DEFAULT_FEATURE_DIM

    @property
    def condition_dim(self) -> int:
        return self.num_rules + self.eta_dim


def _validate_rule_tensor(rule_tensor: Tensor, num_rules: int) -> None:
    if torch.any(rule_tensor < 0) or torch.any(rule_tensor >= num_rules):
        raise ValueError(f"rule_id must be in [0, {num_rules - 1}]")


def rule_one_hot(
    rule_id: RuleId,
    *,
    num_rules: int = NUM_RULES,
    batch_shape: Optional[torch.Size] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Encode R0/R1/R2 as one-hot vectors."""

    if isinstance(rule_id, Tensor):
        rule_tensor = rule_id.to(device=device).long()
    else:
        rule_tensor = torch.tensor(rule_id, device=device, dtype=torch.long)

    _validate_rule_tensor(rule_tensor, num_rules)
    encoded = F.one_hot(rule_tensor, num_classes=num_rules).to(dtype=dtype)

    if batch_shape is not None:
        if encoded.dim() == 1:
            encoded = encoded.expand(*batch_shape, num_rules)
        elif encoded.shape[:-1] != batch_shape:
            encoded = encoded.expand(*batch_shape, num_rules)
    return encoded


def encode_rule_condition(
    rule_id: RuleId,
    eta: Tensor,
    *,
    spec: RuleConditionSpec = RuleConditionSpec(),
) -> Tensor:
    """Concatenate the rule one-hot code with local rule-region state eta."""

    if eta.shape[-1] != spec.eta_dim:
        raise ValueError(f"eta last dimension must be {spec.eta_dim}, got {eta.shape[-1]}")

    one_hot = rule_one_hot(
        rule_id,
        num_rules=spec.num_rules,
        batch_shape=eta.shape[:-1],
        device=eta.device,
        dtype=eta.dtype,
    )
    return torch.cat([one_hot, eta], dim=-1)


class RuleEncoder(nn.Module):
    """Two-layer MLP mapping one-hot rule plus eta to a rule condition vector."""

    def __init__(
        self,
        input_dim: int = DEFAULT_CONDITION_DIM,
        hidden_dim: int = DEFAULT_RULE_HIDDEN_DIM,
        output_dim: int = DEFAULT_RULE_EMBED_DIM,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, condition: Tensor) -> Tensor:
        if condition.shape[-1] != self.input_dim:
            raise ValueError(f"condition last dimension must be {self.input_dim}, got {condition.shape[-1]}")
        return self.net(condition)


class FiLMLayer(nn.Module):
    """Feature-wise linear modulation h' = gamma(z) * h + beta(z)."""

    def __init__(
        self,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        condition_dim: int = DEFAULT_RULE_EMBED_DIM,
        *,
        identity_init: bool = True,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        self.gamma = nn.Linear(condition_dim, feature_dim)
        self.beta = nn.Linear(condition_dim, feature_dim)
        if identity_init:
            self.reset_identity()

    def reset_identity(self) -> None:
        """Initialize gamma to 1 and beta to 0 for every condition vector."""

        nn.init.zeros_(self.gamma.weight)
        nn.init.ones_(self.gamma.bias)
        nn.init.zeros_(self.beta.weight)
        nn.init.zeros_(self.beta.bias)

    def parameters_from_condition(self, condition: Tensor) -> Tuple[Tensor, Tensor]:
        if condition.shape[-1] != self.condition_dim:
            raise ValueError(f"condition last dimension must be {self.condition_dim}, got {condition.shape[-1]}")
        return self.gamma(condition), self.beta(condition)

    def forward(self, features: Tensor, condition: Tensor, *, return_params: bool = False):
        if features.shape[-1] != self.feature_dim:
            raise ValueError(f"features last dimension must be {self.feature_dim}, got {features.shape[-1]}")

        gamma, beta = self.parameters_from_condition(condition)
        modulated = gamma * features + beta
        if return_params:
            return modulated, gamma, beta
        return modulated


class RCPAModulator(nn.Module):
    """Rule encoder plus FiLM modulation for a frozen policy feature vector."""

    def __init__(self, spec: RuleConditionSpec = RuleConditionSpec()) -> None:
        super().__init__()
        self.spec = spec
        self.encoder = RuleEncoder(
            input_dim=spec.condition_dim,
            hidden_dim=spec.rule_hidden_dim,
            output_dim=spec.rule_embed_dim,
        )
        self.film = FiLMLayer(
            feature_dim=spec.feature_dim,
            condition_dim=spec.rule_embed_dim,
            identity_init=True,
        )

    def encode(self, rule_id: RuleId, eta: Tensor) -> Tensor:
        return self.encoder(encode_rule_condition(rule_id, eta, spec=self.spec))

    def forward(self, features: Tensor, rule_id: RuleId, eta: Tensor, *, return_params: bool = False):
        z = self.encode(rule_id, eta)
        return self.film(features, z, return_params=return_params)


def default_rule_consistency_loss(
    encoder: RuleEncoder,
    film: FiLMLayer,
    eta: Tensor,
    *,
    spec: RuleConditionSpec = RuleConditionSpec(),
    reduction: str = "mean",
) -> Tensor:
    """R0 consistency: keep gamma near 1 and beta near 0 for sampled eta."""

    condition = encode_rule_condition(RULE_R0, eta, spec=spec)
    z = encoder(condition)
    gamma, beta = film.parameters_from_condition(z)
    per_sample = (gamma - 1.0).pow(2).sum(dim=-1) + beta.pow(2).sum(dim=-1)

    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    if reduction == "none":
        return per_sample
    raise ValueError(f"Unsupported reduction: {reduction}")


def rule_reward(
    rule_id: RuleId,
    in_rule_region: Tensor,
    *,
    soft_penalty: float = DEFAULT_SOFT_PENALTY,
    forbid_penalty: float = DEFAULT_FORBID_PENALTY,
) -> Tensor:
    """Compute the chapter-4 rule reward term for R0/R1/R2."""

    trigger = in_rule_region.to(dtype=torch.float32)
    if isinstance(rule_id, Tensor):
        rule = rule_id.to(device=trigger.device)
        reward = torch.zeros_like(trigger)
        reward = reward - (rule == RULE_R1).to(trigger.dtype) * float(soft_penalty) * trigger
        reward = reward - (rule == RULE_R2).to(trigger.dtype) * float(forbid_penalty) * trigger
        return reward
    if rule_id == RULE_R0:
        return torch.zeros_like(trigger)
    if rule_id == RULE_R1:
        return -float(soft_penalty) * trigger
    if rule_id == RULE_R2:
        return -float(forbid_penalty) * trigger
    raise ValueError(f"rule_id must be in [0, 2], got {rule_id}")
