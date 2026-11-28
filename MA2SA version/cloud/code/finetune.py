"""Fine-tune a MA2SA Cloud policy on the frozen CPU and host-memory replay."""

import argparse
import json
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_ROOT.parent / "configs"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        help="directory containing the frozen machines.csv, tasks.csv and MANIFEST.json")
    parser.add_argument("--split-manifest", type=Path, help="frozen train/validation split manifest")
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "finetune.json")
    parser.add_argument("--pretrain-config", type=Path, default=CONFIG_DIR / "pretrain.json",
                        help="configuration used to produce the Phase 1 checkpoint")
    parser.add_argument("--checkpoint", "--pretrain-checkpoint", type=Path,
                        default=Path("runs/pretrain/phase1.pt"),
                        help="phase1.pt produced by MA2SA Cloud pretraining")
    parser.add_argument("--output", type=Path, default=Path("runs/finetune"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}. Pass the phase1.pt from MA2SA Cloud pretraining.")
    config = json.loads(args.config.read_text()) if args.config.is_file() else {}
    pretrain = json.loads(args.pretrain_config.read_text()) if args.pretrain_config.is_file() else {}
    runner = PACKAGE_ROOT / "ma2sa_cloud" / "run.py"
    sys.argv = [str(runner), "--out", str(args.output), "--fork-phase1", str(args.checkpoint),
                "--seed", str(args.seed), "--actor-estimator", "gaussian_score",
                "--phase1-episodes", str(pretrain.get("episodes", 12)),
                "--phase1-updates-per-episode", str(pretrain.get("updates_per_episode", 128)),
                "--epsilon-start", str(pretrain.get("epsilon_start", 0.5)),
                "--epsilon-end", str(pretrain.get("epsilon_end", 0.1)),
                "--phase2-episodes", str(config.get("joint_episodes", 6)),
                "--phase2-updates-per-episode", str(config.get("updates_per_episode", 64)),
                "--batch-size", str(config.get("batch_size", 4)),
                "--replay-capacity", str(config.get("replay_capacity", 512)),
                "--exploration-std", str(config.get("collection_noise", 0.05)),
                "--exploration-std-end", str(config.get("collection_noise", 0.05)),
                "--actor-lr", str(config.get("actor_lr", 1e-5)),
                "--critic-lr", str(config.get("critic_lr", 1e-4)),
                "--critic-shared-lr-scale", "0"]
    if args.data_dir is not None:
        sys.argv.extend(["--data-dir", str(args.data_dir)])
    if args.split_manifest is not None:
        sys.argv.extend(["--split-manifest", str(args.split_manifest)])
    from ma2sa_cloud.run import main as run_main
    run_main()


if __name__ == "__main__":
    main()
