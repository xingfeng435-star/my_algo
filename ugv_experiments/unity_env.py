from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .parameters import UnityParameterSet


class MissingMLAgentsEnv(RuntimeError):
    pass


def open_unity_environment(
    *,
    env_path: Optional[Path],
    parameters: UnityParameterSet,
    worker_id: int = 0,
    no_graphics: bool = True,
    **kwargs: Any,
) -> Any:
    """Open a low-level UnityEnvironment with chapter parameters.

    This is intended for custom rollout code. Stock PPO training still uses
    mlagents-learn with generated YAML from launcher.py.
    """

    try:
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel
        from mlagents_envs.side_channel.environment_parameters_channel import EnvironmentParametersChannel
    except ImportError as exc:
        raise MissingMLAgentsEnv(
            "mlagents_envs is not installed. Use generated mlagents-learn configs, or install ML-Agents Python packages."
        ) from exc

    env_params = EnvironmentParametersChannel()
    engine = EngineConfigurationChannel()
    engine.set_configuration_parameters(no_graphics=no_graphics)
    for name, value in parameters.as_plain_dict().items():
        env_params.set_float_parameter(name, float(value))

    file_name = str(env_path) if env_path is not None else None
    return UnityEnvironment(
        file_name=file_name,
        worker_id=worker_id,
        side_channels=[env_params, engine],
        **kwargs,
    )
