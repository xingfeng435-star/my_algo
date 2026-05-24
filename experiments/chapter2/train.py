from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.chapter2.pghdr import PGHDRSampler, PGHDRSamplerConfig, SampledConfiguration
from ugv_experiments.launcher import LearnRun
from ugv_experiments.results import filter_records, load_records_if_present, mean_return, require_mean_return


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiment_logs" / "chapter2"


@dataclass(frozen=True)
class PeriodArtifact:
    sample: SampledConfiguration
    run: LearnRun
    manifest_path: Path


@dataclass(frozen=True)
class FeedbackArtifact:
    run_id: str
    mean_return: float
    unlocked: Sequence[str]
    fragile_scores: Mapping[Tuple[int, int], float]


def build_chapter2_learn_run(
    sample: SampledConfiguration,
    *,
    run_id: str,
    seed: int,
    env_path: Optional[Path],
    output_dir: Path,
    max_steps: Optional[int],
) -> LearnRun:
    period_run_id = f"{run_id}_p{sample.period:03d}"
    period_seed = seed + sample.period - 1
    parameters = sample.to_unity_parameters(seed=period_seed)
    return LearnRun(
        run_id=period_run_id,
        parameters=parameters,
        generated_config_path=output_dir / "configs" / f"{period_run_id}.yaml",
        env_path=env_path,
        results_dir=output_dir / "runs",
        max_steps=max_steps,
    )


def write_chapter2_manifest(
    path: Path,
    *,
    sample: SampledConfiguration,
    run: LearnRun,
    sampler: PGHDRSampler,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "sample": sample.as_dict(),
        "run_id": run.run_id,
        "parameters": run.parameters.as_plain_dict(),
        "generated_config_path": str(run.generated_config_path),
        "env_path": str(run.env_path) if run.env_path else None,
        "command": run.command(),
        "joint_eval_due": sampler.is_joint_eval_due(sample.period),
        "joint_eval_pairs": [list(pair) for pair in sampler.select_joint_eval_pairs()]
        if sampler.is_joint_eval_due(sample.period)
        else [],
        "sampler_state": sampler.as_dict(),
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def generate_period_artifact(
    sampler: PGHDRSampler,
    *,
    run_id: str,
    seed: int,
    env_path: Optional[Path],
    output_dir: Path,
    max_steps: Optional[int],
) -> PeriodArtifact:
    sample = sampler.sample_period()
    run = build_chapter2_learn_run(
        sample,
        run_id=run_id,
        seed=seed,
        env_path=env_path,
        output_dir=output_dir,
        max_steps=max_steps,
    )
    run.write_config()
    manifest_path = output_dir / "manifests" / f"{run.run_id}.json"
    write_chapter2_manifest(manifest_path, sample=sample, run=run, sampler=sampler)
    return PeriodArtifact(sample=sample, run=run, manifest_path=manifest_path)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chapter 2 PGH-DR ML-Agents launcher.")
    parser.add_argument("--prepare-only", action="store_true", help="Generate configs and manifests for scheduled ML-Agents runs.")
    parser.add_argument("--run-id", default="ch2-pghdr", help="Base run id. Period suffixes are appended automatically.")
    parser.add_argument("--seed", type=int, default=0, help="Base random seed for sampler and Unity parameters.")
    parser.add_argument("--env-path", type=Path, default=None, help="Optional Unity executable path.")
    parser.add_argument("--periods", type=int, default=1, help="Number of fixed-configuration training periods to generate.")
    parser.add_argument("--max-steps", type=int, default=None, help="ML-Agents max_steps value written into each generated YAML.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for generated configs and manifests.")
    parser.add_argument(
        "--episode-records",
        type=Path,
        default=None,
        help="JSON, JSONL, or CSV episode records exported by the Unity run.",
    )
    return parser


def default_episode_records_path(output_dir: Path) -> Path:
    return output_dir / "records" / "chapter2_episode_records.jsonl"


def apply_period_feedback(
    *,
    artifact: PeriodArtifact,
    sampler: PGHDRSampler,
    records: Sequence[Mapping[str, object]],
) -> FeedbackArtifact:
    run_records = filter_records(records, run_id=artifact.run.run_id)
    if not run_records:
        run_records = filter_records(
            records,
            perception_config_id=artifact.sample.perception_config_id,
            scene_config_id=artifact.sample.scene_config_id,
        )
    if run_records:
        period_return = mean_return(run_records)
        if period_return is None:
            raise RuntimeError(f"Episode records for {artifact.run.run_id} do not contain returns.")
    else:
        period_return = require_mean_return(records, artifact.run.run_id)

    unlocked = sampler.record_feedback(artifact.sample, period_return)
    fragile_scores: Dict[Tuple[int, int], float] = {}
    if sampler.is_joint_eval_due(artifact.sample.period):
        joint_returns: Dict[Tuple[int, int], float] = {}
        for perception_id, scene_id in sampler.select_joint_eval_pairs():
            pair_records = filter_records(
                records,
                perception_config_id=perception_id,
                scene_config_id=scene_id,
            )
            pair_return = mean_return(pair_records)
            if pair_return is not None:
                joint_returns[(perception_id, scene_id)] = pair_return
        if joint_returns:
            fragile_scores = sampler.update_fragile_pairs(joint_returns)

    return FeedbackArtifact(
        run_id=artifact.run.run_id,
        mean_return=period_return,
        unlocked=tuple(unlocked),
        fragile_scores=fragile_scores,
    )


def run(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.periods <= 0:
        raise ValueError("--periods must be positive")

    output_dir = args.output_dir.resolve()
    records_path = args.episode_records.resolve() if args.episode_records is not None else default_episode_records_path(output_dir)
    sampler = PGHDRSampler(PGHDRSamplerConfig(seed=args.seed))
    artifacts: List[PeriodArtifact] = []
    feedback_artifacts: List[FeedbackArtifact] = []

    for _ in range(args.periods):
        artifact = generate_period_artifact(
            sampler,
            run_id=args.run_id,
            seed=args.seed,
            env_path=args.env_path,
            output_dir=output_dir,
            max_steps=args.max_steps,
        )
        artifacts.append(artifact)
        sample = artifact.sample
        print(
            f"{artifact.run.run_id}: p{sample.perception_config_id} "
            f"s{sample.scene_config_id} ({sample.reason}) -> {artifact.run.generated_config_path}"
        )

        if not args.prepare_only:
            exit_code = artifact.run.launch(prepare_only=False)
            if exit_code != 0:
                return exit_code
            feedback_records = load_records_if_present(records_path)
            if not feedback_records:
                raise RuntimeError(
                    f"No episode records were found at {records_path}. "
                    "Export run-level episode records before continuing the PGH-DR schedule."
                )
            feedback = apply_period_feedback(artifact=artifact, sampler=sampler, records=feedback_records)
            feedback_artifacts.append(feedback)
            print(f"{artifact.run.run_id}: mean_return={feedback.mean_return:.6f}")
            if feedback.unlocked:
                print(f"{artifact.run.run_id}: unlocked={','.join(feedback.unlocked)}")
            if feedback.fragile_scores:
                print(f"{artifact.run.run_id}: fragile_pairs={len(sampler.fragile_pairs)}")

    summary_path = output_dir / f"{args.run_id}_schedule.json"
    summary = {
        "run_id": args.run_id,
        "prepare_only": args.prepare_only,
        "periods": [artifact.sample.as_dict() for artifact in artifacts],
        "generated_configs": [str(artifact.run.generated_config_path) for artifact in artifacts],
        "manifests": [str(artifact.manifest_path) for artifact in artifacts],
        "episode_records": str(records_path),
        "feedback": [
            {
                "run_id": feedback.run_id,
                "mean_return": feedback.mean_return,
                "unlocked": list(feedback.unlocked),
                "fragile_scores": {f"{pair[0]}:{pair[1]}": score for pair, score in feedback.fragile_scores.items()},
            }
            for feedback in feedback_artifacts
        ],
        "sampler_state": sampler.as_dict(),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"schedule -> {summary_path}")
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
