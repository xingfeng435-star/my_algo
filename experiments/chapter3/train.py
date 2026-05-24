from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.chapter3.arc_training import ARCTrainingConfig, train_arc_from_path
from experiments.chapter3.config import DEFAULT_CHAPTER3_OUTPUT_DIR, create_chapter3_learn_run


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _default_run_id(seed: Optional[int], dynamics_shift_id: int) -> str:
    seed_part = "none" if seed is None else str(seed)
    return f"ch3_arc_shift{dynamics_shift_id}_seed{seed_part}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chapter 3 ARC ML-Agents launcher.")
    parser.add_argument("--prepare-only", action="store_true", help="Write config and manifest for a scheduled ML-Agents run.")
    parser.add_argument("--run-id", default=None, help="ML-Agents run id. Defaults to a chapter 3 ARC id.")
    parser.add_argument("--seed", type=int, default=0, help="Unity environment seed.")
    parser.add_argument("--env-path", type=Path, default=None, help="Path to the Unity executable.")
    parser.add_argument("--dynamics-shift-id", type=int, default=0, help="Target-domain dynamics shift id.")
    parser.add_argument("--max-steps", type=_positive_int, default=None, help="Override PPO max_steps in the YAML.")
    parser.add_argument("--arc-records", type=Path, default=None, help="Rollout records for ARC residual-branch training.")
    parser.add_argument("--arc-checkpoint", type=Path, default=None, help="Output checkpoint for the trained ARC residual branch.")
    parser.add_argument("--arc-epochs", type=_positive_int, default=50, help="ARC residual training epochs.")
    parser.add_argument("--arc-batch-size", type=_positive_int, default=256, help="ARC residual training batch size.")
    parser.add_argument("--arc-learning-rate", type=float, default=3.0e-4, help="ARC residual training learning rate.")
    parser.add_argument("--arc-device", default="cpu", help="Torch device for ARC residual training.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_CHAPTER3_OUTPUT_DIR,
        help="Directory for generated configs, manifests, and ML-Agents results.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir.resolve()
    run_id = args.run_id or _default_run_id(args.seed, args.dynamics_shift_id)

    learn_run = create_chapter3_learn_run(
        run_id=run_id,
        seed=args.seed,
        dynamics_shift_id=args.dynamics_shift_id,
        env_path=args.env_path.resolve() if args.env_path is not None else None,
        max_steps=args.max_steps,
        output_dir=output_dir,
    )
    manifest_path = output_dir / "manifests" / f"{run_id}.json"

    exit_code = learn_run.launch(prepare_only=args.prepare_only)
    learn_run.write_manifest(manifest_path)

    if args.arc_records is not None:
        checkpoint_path = args.arc_checkpoint or (output_dir / "checkpoints" / f"{run_id}_arc.pt")
        result = train_arc_from_path(
            args.arc_records.resolve(),
            checkpoint_path.resolve(),
            config=ARCTrainingConfig(
                epochs=args.arc_epochs,
                batch_size=args.arc_batch_size,
                learning_rate=args.arc_learning_rate,
                seed=args.seed,
                device=args.arc_device,
            ),
        )
        print(f"arc_checkpoint={result.checkpoint_path}")
        print(f"arc_final_loss={result.final_loss:.6f}")

    print(f"generated_config={learn_run.generated_config_path}")
    print(f"manifest={manifest_path}")
    print("command=" + " ".join(learn_run.command()))
    if args.prepare_only:
        print("prepare_only=1")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
