"""Compatibility entry point for Method A centralized fine-tuning."""

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data/processed"))
    parser.add_argument("--split-manifest", type=Path, default=Path("../data/split_manifest.json"))
    parser.add_argument("--config", type=Path, default=Path("../configs/finetune.json"))
    parser.add_argument("--pretrain-checkpoint", type=Path, default=Path("runs/pretrain/phase1.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config.is_file() else {}
    runner = PACKAGE_ROOT / "ma2sa_cloud" / "run.py"
    sys.argv = [str(runner), "--out", str(args.output), "--fork-phase1", str(args.pretrain_checkpoint),
                "--data-dir", str(args.data_dir), "--split-manifest", str(args.split_manifest),
                "--seed", str(args.seed), "--actor-estimator", "gaussian_score",
                "--phase2-episodes", str(config.get("joint_episodes", 6)),
                "--phase2-updates-per-episode", str(config.get("updates_per_episode", 64)),
                "--batch-size", str(config.get("batch_size", 4)),
                "--replay-capacity", str(config.get("replay_capacity", 512)),
                "--exploration-std", str(config.get("collection_noise", 0.05)),
                "--exploration-std-end", str(config.get("collection_noise", 0.05)),
                "--actor-lr", str(config.get("actor_lr", 1e-5)),
                "--critic-lr", str(config.get("critic_lr", 1e-4)),
                "--critic-shared-lr-scale", "0"]
    from ma2sa_cloud.run import main as run_main
    run_main()


if __name__ == "__main__":
    main()
