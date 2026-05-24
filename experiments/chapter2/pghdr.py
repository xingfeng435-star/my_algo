from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

from ugv_experiments.parameters import CHAPTER2_MODE, UnityParameterSet, build_unity_parameters


EPSILON = 1.0e-8


@dataclass(frozen=True)
class PerturbationConfig:
    id: int
    code: str
    layer: str
    family: str
    difficulty: int
    difficulty_name: str
    description: str


PERCEPTION_CONFIGS: Mapping[int, PerturbationConfig] = {
    0: PerturbationConfig(0, "p0", "perception", "clean", 0, "anchor", "Clean structured observations."),
    1: PerturbationConfig(1, "p1", "perception", "semantic_mask", 1, "light", "Light semantic mask degradation."),
    2: PerturbationConfig(2, "p2", "perception", "semantic_mask", 2, "medium", "Medium semantic mask degradation."),
    3: PerturbationConfig(3, "p3", "perception", "semantic_mask", 3, "heavy", "Heavy semantic mask degradation."),
    4: PerturbationConfig(4, "p4", "perception", "target_box", 1, "light", "Light target-box perturbation."),
    5: PerturbationConfig(5, "p5", "perception", "target_box", 2, "medium", "Medium target-box perturbation."),
    6: PerturbationConfig(6, "p6", "perception", "target_box", 3, "heavy", "Heavy target-box perturbation."),
    7: PerturbationConfig(7, "p7", "perception", "ray_distance", 1, "light", "Light ray-distance perturbation."),
    8: PerturbationConfig(8, "p8", "perception", "ray_distance", 2, "medium", "Medium ray-distance perturbation."),
    9: PerturbationConfig(9, "p9", "perception", "ray_distance", 3, "heavy", "Heavy ray-distance perturbation."),
}


SCENE_CONFIGS: Mapping[int, PerturbationConfig] = {
    0: PerturbationConfig(0, "s0", "scene", "clean", 0, "anchor", "Low-complexity base scene."),
    1: PerturbationConfig(1, "s1", "scene", "obstacle_density", 1, "light", "Light obstacle-density change."),
    2: PerturbationConfig(2, "s2", "scene", "obstacle_density", 2, "medium", "Medium obstacle-density change."),
    3: PerturbationConfig(3, "s3", "scene", "obstacle_density", 3, "heavy", "Heavy obstacle-density change."),
    4: PerturbationConfig(4, "s4", "scene", "obstacle_layout", 1, "light", "Light obstacle-layout change."),
    5: PerturbationConfig(5, "s5", "scene", "obstacle_layout", 2, "medium", "Medium obstacle-layout change."),
    6: PerturbationConfig(6, "s6", "scene", "obstacle_layout", 3, "heavy", "Heavy obstacle-layout change."),
    7: PerturbationConfig(7, "s7", "scene", "passage_topology", 1, "light", "Light passage-topology change."),
    8: PerturbationConfig(8, "s8", "scene", "passage_topology", 2, "medium", "Medium passage-topology change."),
    9: PerturbationConfig(9, "s9", "scene", "passage_topology", 3, "heavy", "Heavy passage-topology change."),
}


def _ids_at_level(configs: Mapping[int, PerturbationConfig], level: int) -> List[int]:
    return [config_id for config_id, config in sorted(configs.items()) if config.difficulty == level]


PERCEPTION_DIFFICULTY_GROUPS: Mapping[int, Sequence[int]] = {
    level: tuple(_ids_at_level(PERCEPTION_CONFIGS, level)) for level in (1, 2, 3)
}
SCENE_DIFFICULTY_GROUPS: Mapping[int, Sequence[int]] = {
    level: tuple(_ids_at_level(SCENE_CONFIGS, level)) for level in (1, 2, 3)
}


class SlidingPerformanceWindow:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("window capacity must be positive")
        self.capacity = int(capacity)
        self._values: Deque[float] = deque(maxlen=self.capacity)

    def add(self, value: float) -> None:
        self._values.append(float(value))

    @property
    def count(self) -> int:
        return len(self._values)

    @property
    def values(self) -> Tuple[float, ...]:
        return tuple(self._values)

    def mean(self, default: Optional[float] = None) -> float:
        if not self._values:
            if default is None:
                raise ValueError("performance window is empty")
            return float(default)
        return sum(self._values) / len(self._values)


@dataclass
class LayerState:
    name: str
    configs: Mapping[int, PerturbationConfig]
    window_size: int
    temperature: float
    min_samples_before_guidance: int
    unlock_thresholds: Mapping[int, float]
    unlocked_level: int = 1
    windows: MutableMapping[int, SlidingPerformanceWindow] = field(init=False)

    def __post_init__(self) -> None:
        if self.temperature <= 0:
            raise ValueError(f"{self.name} temperature must be positive")
        if self.min_samples_before_guidance <= 0:
            raise ValueError("min_samples_before_guidance must be positive")
        self.windows = {
            config_id: SlidingPerformanceWindow(self.window_size)
            for config_id, config in self.configs.items()
            if config.difficulty > 0
        }

    @property
    def max_level(self) -> int:
        return max(config.difficulty for config in self.configs.values())

    def level_ids(self, level: int) -> List[int]:
        return _ids_at_level(self.configs, level)

    def unlocked_ids(self) -> List[int]:
        return [
            config_id
            for config_id, config in sorted(self.configs.items())
            if 1 <= config.difficulty <= self.unlocked_level
        ]

    def add_feedback(self, config_id: int, value: float) -> None:
        if config_id == 0:
            return
        if config_id not in self.windows:
            raise KeyError(f"unknown {self.name} config id: {config_id}")
        self.windows[config_id].add(value)

    def mean(self, config_id: int, default: float = 0.0) -> float:
        if config_id == 0:
            return float(default)
        return self.windows[config_id].mean(default)

    def probabilities(self) -> Dict[int, float]:
        ids = self.unlocked_ids()
        if not ids:
            return {}

        if any(self.windows[config_id].count < self.min_samples_before_guidance for config_id in ids):
            return _uniform_probabilities(ids)

        means = {config_id: self.mean(config_id) for config_id in ids}
        min_mean = min(means.values())
        max_mean = max(means.values())
        if abs(max_mean - min_mean) <= EPSILON:
            return _uniform_probabilities(ids)

        logits = {}
        for config_id, mean in means.items():
            normalized = (mean - min_mean) / (max_mean - min_mean + EPSILON)
            logits[config_id] = -normalized / self.temperature

        max_logit = max(logits.values())
        exp_values = {config_id: math.exp(logit - max_logit) for config_id, logit in logits.items()}
        total = sum(exp_values.values())
        return {config_id: value / total for config_id, value in exp_values.items()}

    def sample(self, rng: random.Random) -> int:
        probabilities = self.probabilities()
        if not probabilities:
            raise RuntimeError(f"{self.name} layer has no unlocked configurations")
        return _sample_from_distribution(rng, probabilities)

    def maybe_unlock(self) -> bool:
        if self.unlocked_level >= self.max_level:
            return False

        current_ids = self.level_ids(self.unlocked_level)
        if not current_ids:
            self.unlocked_level += 1
            return True

        if any(self.windows[config_id].count < self.min_samples_before_guidance for config_id in current_ids):
            return False

        threshold = self.unlock_thresholds.get(self.unlocked_level)
        if threshold is None:
            return False

        current_mean = sum(self.mean(config_id) for config_id in current_ids) / len(current_ids)
        if current_mean < threshold:
            return False

        self.unlocked_level += 1
        return True

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "unlocked_level": self.unlocked_level,
            "unlocked_ids": self.unlocked_ids(),
            "probabilities": self.probabilities(),
            "window_means": {
                config_id: self.windows[config_id].mean(0.0)
                for config_id in sorted(self.windows)
                if self.windows[config_id].count > 0
            },
        }


def _uniform_probabilities(ids: Iterable[int]) -> Dict[int, float]:
    ordered = list(ids)
    if not ordered:
        return {}
    probability = 1.0 / len(ordered)
    return {config_id: probability for config_id in ordered}


def _sample_from_distribution(rng: random.Random, probabilities: Mapping[int, float]) -> int:
    threshold = rng.random()
    cumulative = 0.0
    last_id = None
    for config_id, probability in sorted(probabilities.items()):
        cumulative += probability
        last_id = config_id
        if threshold <= cumulative:
            return config_id
    if last_id is None:
        raise RuntimeError("cannot sample from an empty distribution")
    return last_id


@dataclass(frozen=True)
class SampledConfiguration:
    period: int
    perception_config_id: int
    scene_config_id: int
    reason: str

    @property
    def is_anchor(self) -> bool:
        return self.perception_config_id == 0 and self.scene_config_id == 0

    def to_unity_parameters(self, *, seed: Optional[int] = None) -> UnityParameterSet:
        return build_unity_parameters(
            CHAPTER2_MODE,
            seed=seed,
            perception_config_id=self.perception_config_id,
            scene_config_id=self.scene_config_id,
        )

    def as_dict(self) -> Dict[str, object]:
        return {
            "period": self.period,
            "perception_config_id": self.perception_config_id,
            "scene_config_id": self.scene_config_id,
            "reason": self.reason,
            "is_anchor": self.is_anchor,
        }


@dataclass(frozen=True)
class PGHDRSamplerConfig:
    window_size: int = 10
    tau_p: float = 0.6
    tau_s: float = 0.6
    anchor_probability: float = 0.25
    fragile_probability: float = 0.08
    eval_interval: int = 20
    eval_episodes: int = 3
    vulnerability_threshold: float = 0.4
    joint_eval_batch_size: int = 6
    min_samples_before_guidance: int = 1
    perception_unlock_thresholds: Mapping[int, float] = field(default_factory=lambda: {1: 0.0, 2: 0.0})
    scene_unlock_thresholds: Mapping[int, float] = field(default_factory=lambda: {1: 0.0, 2: 0.0})
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        for name, value in (
            ("anchor_probability", self.anchor_probability),
            ("fragile_probability", self.fragile_probability),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.eval_interval <= 0:
            raise ValueError("eval_interval must be positive")
        if self.eval_episodes <= 0:
            raise ValueError("eval_episodes must be positive")
        if self.joint_eval_batch_size <= 0:
            raise ValueError("joint_eval_batch_size must be positive")


class PGHDRSampler:
    def __init__(self, config: Optional[PGHDRSamplerConfig] = None) -> None:
        self.config = config or PGHDRSamplerConfig()
        self.rng = random.Random(self.config.seed)
        self.period = 0
        self.perception = LayerState(
            name="perception",
            configs=PERCEPTION_CONFIGS,
            window_size=self.config.window_size,
            temperature=self.config.tau_p,
            min_samples_before_guidance=self.config.min_samples_before_guidance,
            unlock_thresholds=self.config.perception_unlock_thresholds,
        )
        self.scene = LayerState(
            name="scene",
            configs=SCENE_CONFIGS,
            window_size=self.config.window_size,
            temperature=self.config.tau_s,
            min_samples_before_guidance=self.config.min_samples_before_guidance,
            unlock_thresholds=self.config.scene_unlock_thresholds,
        )
        self.fragile_pairs: Set[Tuple[int, int]] = set()

    def sample_period(self) -> SampledConfiguration:
        self.period += 1

        if self.rng.random() < self.config.anchor_probability:
            return SampledConfiguration(self.period, 0, 0, "anchor")

        if self.fragile_pairs and self.rng.random() < self.config.fragile_probability:
            perception_id, scene_id = self.rng.choice(sorted(self.fragile_pairs))
            return SampledConfiguration(self.period, perception_id, scene_id, "fragile_replay")

        perception_id = self.perception.sample(self.rng)
        scene_id = self.scene.sample(self.rng)
        return SampledConfiguration(self.period, perception_id, scene_id, "performance_guided")

    def record_feedback(self, sample: SampledConfiguration, mean_return: float) -> List[str]:
        if sample.is_anchor:
            return []

        self.perception.add_feedback(sample.perception_config_id, mean_return)
        self.scene.add_feedback(sample.scene_config_id, mean_return)

        unlocked: List[str] = []
        if self.perception.maybe_unlock():
            unlocked.append(f"perception:{self.perception.unlocked_level}")
        if self.scene.maybe_unlock():
            unlocked.append(f"scene:{self.scene.unlocked_level}")
        return unlocked

    def record_pair(self, perception_config_id: int, scene_config_id: int, mean_return: float) -> List[str]:
        sample = SampledConfiguration(self.period, perception_config_id, scene_config_id, "manual_feedback")
        return self.record_feedback(sample, mean_return)

    def sampling_probabilities(self) -> Dict[str, Dict[int, float]]:
        return {
            "perception": self.perception.probabilities(),
            "scene": self.scene.probabilities(),
        }

    def is_joint_eval_due(self, period: Optional[int] = None) -> bool:
        current_period = self.period if period is None else int(period)
        return current_period > 0 and current_period % self.config.eval_interval == 0

    def select_joint_eval_pairs(self, max_pairs: Optional[int] = None) -> List[Tuple[int, int]]:
        limit = self.config.joint_eval_batch_size if max_pairs is None else int(max_pairs)
        perception_ids = self.perception.unlocked_ids()
        scene_ids = self.scene.unlocked_ids()
        candidates = [(p_id, s_id) for p_id in perception_ids for s_id in scene_ids]

        def pair_score(pair: Tuple[int, int]) -> Tuple[float, int, int]:
            p_id, s_id = pair
            marginal = self.perception.mean(p_id, 0.0) + self.scene.mean(s_id, 0.0)
            return (marginal, p_id, s_id)

        ordered: List[Tuple[int, int]] = []
        for pair in sorted(self.fragile_pairs):
            if pair[0] in perception_ids and pair[1] in scene_ids:
                ordered.append(pair)

        for pair in sorted(candidates, key=pair_score):
            if pair not in ordered:
                ordered.append(pair)

        return ordered[:limit]

    def update_fragile_pairs(self, joint_returns: Mapping[Tuple[int, int], float]) -> Dict[Tuple[int, int], float]:
        vulnerability_scores: Dict[Tuple[int, int], float] = {}
        for pair, evaluated_return in joint_returns.items():
            perception_id, scene_id = pair
            marginal = 0.5 * (
                self.perception.mean(perception_id, evaluated_return)
                + self.scene.mean(scene_id, evaluated_return)
            )
            delta = float(evaluated_return) - marginal
            vulnerability_scores[pair] = delta
            if delta < -self.config.vulnerability_threshold:
                self.fragile_pairs.add(pair)
            else:
                self.fragile_pairs.discard(pair)
        return vulnerability_scores

    def as_dict(self) -> Dict[str, object]:
        return {
            "period": self.period,
            "config": {
                "window_size": self.config.window_size,
                "tau_p": self.config.tau_p,
                "tau_s": self.config.tau_s,
                "anchor_probability": self.config.anchor_probability,
                "fragile_probability": self.config.fragile_probability,
                "eval_interval": self.config.eval_interval,
                "eval_episodes": self.config.eval_episodes,
                "vulnerability_threshold": self.config.vulnerability_threshold,
                "joint_eval_batch_size": self.config.joint_eval_batch_size,
                "min_samples_before_guidance": self.config.min_samples_before_guidance,
            },
            "perception": self.perception.as_dict(),
            "scene": self.scene.as_dict(),
            "fragile_pairs": [list(pair) for pair in sorted(self.fragile_pairs)],
        }
