from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence

from .parameters import UnityParameterSet
from .trainer_config import DEFAULT_TRAINER_CONFIG, PROJECT_ROOT, write_trainer_config


@dataclass
class LearnRun:
    run_id: str
    parameters: UnityParameterSet
    generated_config_path: Path
    base_config_path: Path = DEFAULT_TRAINER_CONFIG
    env_path: Optional[Path] = None
    results_dir: Path = PROJECT_ROOT / "results"
    no_graphics: bool = True
    force: bool = False
    resume: bool = False
    max_steps: Optional[int] = None
    summary_freq: Optional[int] = None
    extra_args: Sequence[str] = field(default_factory=tuple)

    def write_config(self) -> None:
        write_trainer_config(
            self.parameters,
            self.generated_config_path,
            base_config_path=self.base_config_path,
            max_steps=self.max_steps,
            summary_freq=self.summary_freq,
        )

    def command(self) -> List[str]:
        cmd = [
            "mlagents-learn",
            str(self.generated_config_path),
            "--run-id",
            self.run_id,
            "--results-dir",
            str(self.results_dir),
        ]
        if self.env_path is not None:
            cmd.extend(["--env", str(self.env_path)])
        if self.no_graphics:
            cmd.append("--no-graphics")
        if self.force:
            cmd.append("--force")
        if self.resume:
            cmd.append("--resume")
        cmd.extend(self.extra_args)
        return cmd

    def write_manifest(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "run_id": self.run_id,
            "parameters": self.parameters.as_plain_dict(),
            "generated_config_path": str(self.generated_config_path),
            "base_config_path": str(self.base_config_path),
            "env_path": str(self.env_path) if self.env_path else None,
            "command": self.command(),
        }
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def launch(self, *, prepare_only: bool = False) -> int:
        self.write_config()
        if prepare_only:
            return 0
        if shutil.which("mlagents-learn") is None:
            raise RuntimeError("mlagents-learn was not found on PATH. Install Unity ML-Agents Python package first.")
        return subprocess.call(self.command(), cwd=str(PROJECT_ROOT))
