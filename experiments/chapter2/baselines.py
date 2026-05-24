from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Tuple

from experiments.chapter2.pghdr import PGHDRSamplerConfig
from ugv_experiments.parameters import CHAPTER2_MODE


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    family: str
    description: str
    sampler_config: Optional[PGHDRSamplerConfig] = None
    tags: Tuple[str, ...] = ()

    def as_dict(self) -> Dict[str, object]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "family": self.family,
            "chapter_mode": CHAPTER2_MODE,
            "description": self.description,
            "sampler_config": _sampler_config_dict(self.sampler_config),
            "tags": list(self.tags),
        }


def _sampler_config_dict(config: Optional[PGHDRSamplerConfig]) -> Optional[Dict[str, object]]:
    if config is None:
        return None
    return {
        "window_size": config.window_size,
        "tau_p": config.tau_p,
        "tau_s": config.tau_s,
        "anchor_probability": config.anchor_probability,
        "fragile_probability": config.fragile_probability,
        "eval_interval": config.eval_interval,
        "eval_episodes": config.eval_episodes,
        "vulnerability_threshold": config.vulnerability_threshold,
        "joint_eval_batch_size": config.joint_eval_batch_size,
        "min_samples_before_guidance": config.min_samples_before_guidance,
        "perception_unlock_thresholds": dict(config.perception_unlock_thresholds),
        "scene_unlock_thresholds": dict(config.scene_unlock_thresholds),
        "seed": config.seed,
    }


PGHDR_DEFAULT_CONFIG = PGHDRSamplerConfig()


BASELINE_METHODS: Mapping[str, MethodSpec] = {
    "ppo": MethodSpec(
        key="ppo",
        display_name="PPO",
        family="baseline",
        description="Clean-environment PPO without domain randomization.",
        tags=("clean", "single_domain"),
    ),
    "ppo_uniform_dr": MethodSpec(
        key="ppo_uniform_dr",
        display_name="PPO+UniformDR",
        family="baseline",
        description="PPO with uniformly sampled perception and scene perturbations.",
        sampler_config=replace(
            PGHDR_DEFAULT_CONFIG,
            anchor_probability=0.0,
            fragile_probability=0.0,
            min_samples_before_guidance=10**9,
        ),
        tags=("domain_randomization", "uniform"),
    ),
    "ppo_adaptive_dr": MethodSpec(
        key="ppo_adaptive_dr",
        display_name="PPO+AdaptiveDR",
        family="baseline",
        description="PPO with curriculum unlocking, but without PGH-DR fragile-pair replay.",
        sampler_config=replace(PGHDR_DEFAULT_CONFIG, anchor_probability=0.0, fragile_probability=0.0),
        tags=("domain_randomization", "adaptive"),
    ),
    "ppo_pgh_dr": MethodSpec(
        key="ppo_pgh_dr",
        display_name="PPO+PGH-DR",
        family="proposed",
        description="PPO trained with hierarchical performance-guided domain randomization.",
        sampler_config=PGHDR_DEFAULT_CONFIG,
        tags=("domain_randomization", "performance_guided", "hierarchical"),
    ),
}


ABLATION_METHODS: Mapping[str, MethodSpec] = {
    "pgh_dr_wo_hierarchy": MethodSpec(
        key="pgh_dr_wo_hierarchy",
        display_name="w/o Hierarchy",
        family="ablation",
        description="PGH-DR without staged difficulty unlocking.",
        sampler_config=replace(
            PGHDR_DEFAULT_CONFIG,
            perception_unlock_thresholds={1: -1.0e9, 2: -1.0e9},
            scene_unlock_thresholds={1: -1.0e9, 2: -1.0e9},
            min_samples_before_guidance=1,
        ),
        tags=("ablation", "flat_curriculum"),
    ),
    "pgh_dr_wo_performance_guidance": MethodSpec(
        key="pgh_dr_wo_performance_guidance",
        display_name="w/o Performance Guidance",
        family="ablation",
        description="PGH-DR with unlocked hierarchy but uniform sampling within the unlocked set.",
        sampler_config=replace(PGHDR_DEFAULT_CONFIG, min_samples_before_guidance=10**9),
        tags=("ablation", "uniform_within_level"),
    ),
    "pgh_dr_wo_clean_anchor": MethodSpec(
        key="pgh_dr_wo_clean_anchor",
        display_name="w/o Clean-anchor",
        family="ablation",
        description="PGH-DR without periodic clean anchor episodes.",
        sampler_config=replace(PGHDR_DEFAULT_CONFIG, anchor_probability=0.0),
        tags=("ablation", "no_anchor"),
    ),
    "pgh_dr_wo_joint_eval": MethodSpec(
        key="pgh_dr_wo_joint_eval",
        display_name="w/o JointEval",
        family="ablation",
        description="PGH-DR without joint vulnerability evaluation or fragile-pair replay.",
        sampler_config=replace(PGHDR_DEFAULT_CONFIG, fragile_probability=0.0, eval_interval=10**9),
        tags=("ablation", "no_joint_eval"),
    ),
}


CHAPTER2_METHODS: Mapping[str, MethodSpec] = {
    **BASELINE_METHODS,
    **ABLATION_METHODS,
}


def get_method_spec(key: str) -> MethodSpec:
    normalized = normalize_method_key(key)
    try:
        return CHAPTER2_METHODS[normalized]
    except KeyError as exc:
        known = ", ".join(sorted(CHAPTER2_METHODS))
        raise KeyError(f"unknown chapter2 method '{key}'. Known methods: {known}") from exc


def normalize_method_key(value: str) -> str:
    normalized = value.strip().lower().replace("+", "_").replace("-", "_").replace(" ", "_")
    aliases = {
        "ppo_uniformdr": "ppo_uniform_dr",
        "ppo_adaptivedr": "ppo_adaptive_dr",
        "ppo_pghdr": "ppo_pgh_dr",
        "pgh_dr": "ppo_pgh_dr",
        "pghdr": "ppo_pgh_dr",
        "wo_hierarchy": "pgh_dr_wo_hierarchy",
        "without_hierarchy": "pgh_dr_wo_hierarchy",
        "wo_performance_guidance": "pgh_dr_wo_performance_guidance",
        "without_performance_guidance": "pgh_dr_wo_performance_guidance",
        "wo_clean_anchor": "pgh_dr_wo_clean_anchor",
        "without_clean_anchor": "pgh_dr_wo_clean_anchor",
        "wo_joint_eval": "pgh_dr_wo_joint_eval",
        "without_joint_eval": "pgh_dr_wo_joint_eval",
    }
    return aliases.get(normalized, normalized)


def method_catalog_as_dict() -> Dict[str, Dict[str, object]]:
    return {key: spec.as_dict() for key, spec in CHAPTER2_METHODS.items()}
