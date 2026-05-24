"""Chapter 3 ARC experiment entry points."""

from .arc import (
    ARCResidualCompensator,
    build_compensation_input,
    compose_action,
    freeze_source_policy,
    l_reg_loss,
    l_src_loss,
    residual_l2_loss,
    residual_regularization_loss,
    source_consistency_loss,
)
from .arc_training import ARCTrainingConfig, ARCTrainingResult, train_arc, train_arc_from_path
from .config import (
    build_chapter3_parameters,
    build_chapter3_trainer_config,
    create_chapter3_learn_run,
)

__all__ = [
    "ARCResidualCompensator",
    "build_compensation_input",
    "compose_action",
    "freeze_source_policy",
    "l_reg_loss",
    "l_src_loss",
    "residual_l2_loss",
    "residual_regularization_loss",
    "source_consistency_loss",
    "ARCTrainingConfig",
    "ARCTrainingResult",
    "train_arc",
    "train_arc_from_path",
    "build_chapter3_parameters",
    "build_chapter3_trainer_config",
    "create_chapter3_learn_run",
]
