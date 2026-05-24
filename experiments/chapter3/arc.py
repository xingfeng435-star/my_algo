from __future__ import annotations

from typing import Optional, Sequence, Union

import torch
from torch import Tensor, nn


TensorLike = Union[Tensor, Sequence[float]]

ARC_INPUT_DIM = 9
ARC_HIDDEN_DIM = 64
ARC_ACTION_DIM = 2
DEFAULT_ALPHA_DELTA = 0.3


def _as_tensor(value: TensorLike, *, like: Optional[Tensor] = None) -> Tensor:
    if isinstance(value, Tensor):
        return value
    device = like.device if like is not None else None
    dtype = like.dtype if like is not None else torch.float32
    return torch.as_tensor(value, dtype=dtype, device=device)


class ARCResidualCompensator(nn.Module):
    """Lightweight ARC residual branch: 9 control inputs -> 64 ReLU -> 2 residuals."""

    def __init__(
        self,
        input_dim: int = ARC_INPUT_DIM,
        hidden_dim: int = ARC_HIDDEN_DIM,
        action_dim: int = ARC_ACTION_DIM,
        alpha_delta: float = DEFAULT_ALPHA_DELTA,
    ) -> None:
        super().__init__()
        if input_dim != ARC_INPUT_DIM:
            raise ValueError(f"ARC compensator input_dim must be {ARC_INPUT_DIM}, got {input_dim}")
        if action_dim != ARC_ACTION_DIM:
            raise ValueError(f"ARC compensator action_dim must be {ARC_ACTION_DIM}, got {action_dim}")
        self.alpha_delta = float(alpha_delta)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward_raw(self, compensation_input: Tensor) -> Tensor:
        self._validate_input(compensation_input)
        return self.net(compensation_input)

    def forward(self, compensation_input: Tensor) -> Tensor:
        raw_residual = self.forward_raw(compensation_input)
        return self.alpha_delta * torch.tanh(raw_residual)

    @staticmethod
    def _validate_input(compensation_input: Tensor) -> None:
        if compensation_input.shape[-1] != ARC_INPUT_DIM:
            raise ValueError(
                f"ARC compensation input must have trailing dimension {ARC_INPUT_DIM}, "
                f"got {tuple(compensation_input.shape)}"
            )


def build_compensation_input(
    control_state: TensorLike,
    source_action: TensorLike,
    previous_executed_action: TensorLike,
    second_previous_executed_action: TensorLike,
) -> Tensor:
    """Build the 9-D ARC input [vx, vz, wy, a_t, a'_{t-1}, a'_{t-2}]."""

    control = _as_tensor(control_state)
    source = _as_tensor(source_action, like=control)
    prev = _as_tensor(previous_executed_action, like=control)
    prev2 = _as_tensor(second_previous_executed_action, like=control)

    if control.shape[-1] != 3:
        raise ValueError(f"control_state must have trailing dimension 3, got {tuple(control.shape)}")
    for name, action in (
        ("source_action", source),
        ("previous_executed_action", prev),
        ("second_previous_executed_action", prev2),
    ):
        if action.shape[-1] != ARC_ACTION_DIM:
            raise ValueError(f"{name} must have trailing dimension {ARC_ACTION_DIM}, got {tuple(action.shape)}")

    return torch.cat((control, source, prev, prev2), dim=-1)


def compose_action(
    source_action: TensorLike,
    residual_action: TensorLike,
    *,
    action_low: Union[float, TensorLike] = -1.0,
    action_high: Union[float, TensorLike] = 1.0,
) -> Tensor:
    """Add ARC residuals to the frozen source-policy action and clip to [-1, 1]^2."""

    source = _as_tensor(source_action)
    residual = _as_tensor(residual_action, like=source)
    if source.shape[-1] != ARC_ACTION_DIM:
        raise ValueError(f"source_action must have trailing dimension {ARC_ACTION_DIM}, got {tuple(source.shape)}")
    if residual.shape[-1] != ARC_ACTION_DIM:
        raise ValueError(f"residual_action must have trailing dimension {ARC_ACTION_DIM}, got {tuple(residual.shape)}")

    low = _as_tensor(action_low if not isinstance(action_low, float) else [action_low] * ARC_ACTION_DIM, like=source)
    high = _as_tensor(action_high if not isinstance(action_high, float) else [action_high] * ARC_ACTION_DIM, like=source)
    return torch.clamp(source + residual, min=low, max=high)


def residual_l2_loss(residual_action: Tensor, *, reduction: str = "mean") -> Tensor:
    """L2-squared residual constraint used by both L_src and L_reg."""

    if residual_action.shape[-1] != ARC_ACTION_DIM:
        raise ValueError(
            f"residual_action must have trailing dimension {ARC_ACTION_DIM}, got {tuple(residual_action.shape)}"
        )
    per_sample = residual_action.pow(2).sum(dim=-1)
    if reduction == "mean":
        return per_sample.mean()
    if reduction == "sum":
        return per_sample.sum()
    if reduction == "none":
        return per_sample
    raise ValueError(f"Unsupported reduction: {reduction}")


def source_consistency_loss(source_domain_residual: Tensor, *, reduction: str = "mean") -> Tensor:
    """L_src: keep the residual branch quiet on source or weak-shift samples."""

    return residual_l2_loss(source_domain_residual, reduction=reduction)


def residual_regularization_loss(target_domain_residual: Tensor, *, reduction: str = "mean") -> Tensor:
    """L_reg: penalize large target-domain residual corrections."""

    return residual_l2_loss(target_domain_residual, reduction=reduction)


def l_src_loss(source_domain_residual: Tensor, *, reduction: str = "mean") -> Tensor:
    return source_consistency_loss(source_domain_residual, reduction=reduction)


def l_reg_loss(target_domain_residual: Tensor, *, reduction: str = "mean") -> Tensor:
    return residual_regularization_loss(target_domain_residual, reduction=reduction)


def freeze_source_policy(source_policy: nn.Module) -> nn.Module:
    """Freeze a source policy so ARC training updates only the residual branch."""

    source_policy.eval()
    for parameter in source_policy.parameters():
        parameter.requires_grad_(False)
    return source_policy
