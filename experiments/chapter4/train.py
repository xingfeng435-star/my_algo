from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ugv_experiments.launcher import LearnRun
from ugv_experiments.parameters import CHAPTER4_MODE, UnityParameterSet, build_unity_parameters
from ugv_experiments.trainer_config import PROJECT_ROOT

from experiments.chapter4.rcpa import DEFAULT_FORBID_PENALTY, DEFAULT_SOFT_PENALTY
from experiments.chapter4.rcpa_training import RCPATrainingConfig, train_rcpa_from_path


def build_chapter4_parameters(
    *,
    seed: Optional[int],
    rule_id: int,
    soft_penalty: float,
    forbid_penalty: float,
) -> UnityParameterSet:
    """Build Unity parameters for RCPA rule-layer training."""

    return build_unity_parameters(
        CHAPTER4_MODE,
        seed=seed,
        rule_id=rule_id,
        extras={
            "rule_soft_penalty": float(soft_penalty),
            "rule_forbid_penalty": float(forbid_penalty),
        },
    )


def build_chapter4_run(
    *,
    run_id: str,
    seed: Optional[int],
    env_path: Optional[Path],
    rule_id: int,
    soft_penalty: float,
    forbid_penalty: float,
    max_steps: Optional[int],
    output_dir: Path,
) -> LearnRun:
    parameters = build_chapter4_parameters(
        seed=seed,
        rule_id=rule_id,
        soft_penalty=soft_penalty,
        forbid_penalty=forbid_penalty,
    )
    output_dir = output_dir.resolve()
    return LearnRun(
        run_id=run_id,
        parameters=parameters,
        generated_config_path=output_dir / "configs" / f"{run_id}.yaml",
        env_path=env_path.resolve() if env_path is not None else None,
        results_dir=output_dir / "runs",
        max_steps=max_steps,
    )


def manifest_path_for(run: LearnRun) -> Path:
    return run.generated_config_path.parent.parent / "manifests" / f"{run.run_id}.json"


def write_run_artifacts(run: LearnRun) -> Path:
    run.write_config()
    manifest_path = manifest_path_for(run)
    run.write_manifest(manifest_path)
    return manifest_path


def train_rcpa_checkpoint(args: argparse.Namespace) -> None:
    if args.rcpa_records is None:
        return
    checkpoint_path = args.rcpa_checkpoint or (args.output_dir.resolve() / "checkpoints" / f"{args.run_id}_rcpa.pt")
    result = train_rcpa_from_path(
        args.rcpa_records.resolve(),
        checkpoint_path.resolve(),
        config=RCPATrainingConfig(
            epochs=args.rcpa_epochs,
            batch_size=args.rcpa_batch_size,
            learning_rate=args.rcpa_learning_rate,
            seed=args.seed,
            device=args.rcpa_device,
            soft_penalty=args.soft_penalty,
            forbid_penalty=args.forbid_penalty,
        ),
    )
    print(f"rcpa_checkpoint={result.checkpoint_path}")
    print(f"rcpa_final_loss={result.final_loss:.6f}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chapter 4 RCPA ML-Agents launcher.")
    parser.add_argument("--prepare-only", action="store_true", help="Write config and manifest for a scheduled ML-Agents run.")
    parser.add_argument("--run-id", default="ch4_rcpa", help="ML-Agents run id.")
    parser.add_argument("--seed", type=int, default=0, help="Unity environment seed.")
    parser.add_argument("--env-path", type=Path, default=None, help="Path to a Unity executable.")
    parser.add_argument("--rule-id", type=int, choices=(0, 1, 2), default=0, help="Rule mode: 0=R0, 1=R1, 2=R2.")
    parser.add_argument("--soft-penalty", type=float, default=DEFAULT_SOFT_PENALTY, help="Per-step penalty for R1.")
    parser.add_argument("--forbid-penalty", type=float, default=DEFAULT_FORBID_PENALTY, help="Per-step penalty for R2.")
    parser.add_argument("--max-steps", type=int, default=None, help="Override trainer max_steps.")
    parser.add_argument("--rcpa-records", type=Path, default=None, help="Rule-adaptation records for RCPA adapter training.")
    parser.add_argument("--rcpa-checkpoint", type=Path, default=None, help="Output checkpoint for the trained RCPA adapter.")
    parser.add_argument("--rcpa-epochs", type=int, default=50, help="RCPA adapter training epochs.")
    parser.add_argument("--rcpa-batch-size", type=int, default=256, help="RCPA adapter training batch size.")
    parser.add_argument("--rcpa-learning-rate", type=float, default=3.0e-4, help="RCPA adapter training learning rate.")
    parser.add_argument("--rcpa-device", default="cpu", help="Torch device for RCPA adapter training.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiment_logs" / "chapter4",
        help="Directory for generated YAML, manifest, and ML-Agents results.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run = build_chapter4_run(
        run_id=args.run_id,
        seed=args.seed,
        env_path=args.env_path,
        rule_id=args.rule_id,
        soft_penalty=args.soft_penalty,
        forbid_penalty=args.forbid_penalty,
        max_steps=args.max_steps,
        output_dir=args.output_dir,
    )

    if args.prepare_only:
        manifest_path = write_run_artifacts(run)
        print(f"wrote_config={run.generated_config_path}")
        print(f"wrote_manifest={manifest_path}")
        print("command=" + " ".join(run.command()))
        train_rcpa_checkpoint(args)
        return 0

    write_run_artifacts(run)
    exit_code = run.launch(prepare_only=False)
    if exit_code != 0:
        return exit_code

    train_rcpa_checkpoint(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
