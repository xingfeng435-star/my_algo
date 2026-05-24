from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from ugv_experiments.launcher import LearnRun
from ugv_experiments.parameters import CHAPTER3_MODE, UnityParameterSet, build_unity_parameters
from ugv_experiments.trainer_config import PROJECT_ROOT, build_trainer_config


DEFAULT_CHAPTER3_OUTPUT_DIR = PROJECT_ROOT / "experiment_logs" / "chapter3"


def build_chapter3_parameters(
    *,
    seed: Optional[int],
    dynamics_shift_id: int,
    extras: Optional[Mapping[str, Any]] = None,
) -> UnityParameterSet:
    return build_unity_parameters(
        CHAPTER3_MODE,
        seed=seed,
        dynamics_shift_id=dynamics_shift_id,
        extras=extras,
    )


def build_chapter3_trainer_config(
    *,
    seed: Optional[int],
    dynamics_shift_id: int,
    max_steps: Optional[int] = None,
) -> Dict[str, Any]:
    parameters = build_chapter3_parameters(seed=seed, dynamics_shift_id=dynamics_shift_id)
    return build_trainer_config(parameters, max_steps=max_steps)


def create_chapter3_learn_run(
    *,
    run_id: str,
    seed: Optional[int],
    dynamics_shift_id: int,
    env_path: Optional[Path],
    max_steps: Optional[int],
    output_dir: Path = DEFAULT_CHAPTER3_OUTPUT_DIR,
) -> LearnRun:
    parameters = build_chapter3_parameters(seed=seed, dynamics_shift_id=dynamics_shift_id)
    return LearnRun(
        run_id=run_id,
        parameters=parameters,
        generated_config_path=output_dir / "configs" / f"{run_id}.yaml",
        env_path=env_path,
        results_dir=output_dir / "runs",
        max_steps=max_steps,
    )
