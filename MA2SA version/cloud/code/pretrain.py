"""Compatibility entry point for the Cloud Phase 1 pretraining stage."""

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
    parser.add_argument("--config", type=Path, default=Path("../configs/pretrain.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/pretrain"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) if args.config.is_file() else {}
    runner = PACKAGE_ROOT / "ma2sa_cloud" / "run.py"
    sys.argv = [str(runner), "--out", str(args.output), "--phase1-only",
                "--data-dir", str(args.data_dir), "--split-manifest", str(args.split_manifest),
                "--seed", str(args.seed),
                "--phase1-episodes", str(config.get("episodes", 12)),
                "--phase1-updates-per-episode", str(config.get("updates_per_episode", 128)),
                "--batch-size", str(config.get("batch_size", 4)),
                "--replay-capacity", str(config.get("replay_capacity", 512)),
                "--epsilon-start", str(config.get("epsilon_start", 0.5)),
                "--epsilon-end", str(config.get("epsilon_end", 0.1))]
    from ma2sa_cloud.run import main as run_main
    run_main()


if __name__ == "__main__":
    main()
