"""Run one Method A centralized fine-tuning job with the project defaults.

The paths below are the same Cloud data and parent-checkpoint paths used by
the earlier training scripts.  Run this file without arguments.
"""

from pathlib import Path
import sys


PACKAGE_ROOT = Path(__file__).resolve().parent
CLOUD_ROOT = Path(__file__).resolve().parents[1] / "data"
DATA_DIR = CLOUD_ROOT / "processed"
SPLIT_MANIFEST = CLOUD_ROOT / "split_manifest.json"
PHASE1_CHECKPOINT = CLOUD_ROOT / "phase1.pt"
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "runs" / "method_a_seed0"

# Locked Method A defaults.  These are the values passed to the underlying
# runner, rather than implicit values that can drift with a package revision.
SEED = 0
PHASE1_EPISODES = 12
PHASE2_EPISODES = 6
PHASE1_UPDATES_PER_EPISODE = 128
PHASE2_UPDATES_PER_EPISODE = 64
BATCH_SIZE = 4
REPLAY_CAPACITY = 512
SIGMA = 0.05
ACTOR_LR = 1e-5
CRITIC_LR = 1e-4
CRITIC_SHARED_LR_SCALE = 0.0
MAX_WALL_SECONDS = 3600.0


def _missing_inputs():
    missing = []
    for path in (PHASE1_CHECKPOINT, SPLIT_MANIFEST):
        if not path.is_file():
            missing.append(str(path))
    for name in ("machines.csv", "tasks.csv", "MANIFEST.json"):
        path = DATA_DIR / name
        if not path.is_file():
            missing.append(str(path))
    return missing


def main():
    missing = _missing_inputs()
    if missing:
        joined = "\n  ".join(missing)
        raise SystemExit(
            "Missing Method A inputs at the project-default paths. Check the "
            "existing Cloud checkout or edit the constants at the top of "
            "run_method_a.py:\n  " + joined
        )

    # Make ``ma2sa_cloud`` importable regardless of the caller's working
    # directory, while preserving the runner's normal module entry point.
    sys.path.insert(0, str(PACKAGE_ROOT))
    from ma2sa_cloud.run import main as runner_main

    sys.argv = [
        str(PACKAGE_ROOT / "run_method_a.py"),
        "--out", str(OUTPUT_DIR),
        "--fork-phase1", str(PHASE1_CHECKPOINT),
        "--seed", str(SEED),
        "--phase2-episodes", str(PHASE2_EPISODES),
        "--phase1-episodes", str(PHASE1_EPISODES),
        "--phase1-updates-per-episode", str(PHASE1_UPDATES_PER_EPISODE),
        "--phase2-updates-per-episode", str(PHASE2_UPDATES_PER_EPISODE),
        "--batch-size", str(BATCH_SIZE),
        "--replay-capacity", str(REPLAY_CAPACITY),
        "--data-dir", str(DATA_DIR),
        "--split-manifest", str(SPLIT_MANIFEST),
        "--exploration-std", str(SIGMA),
        "--exploration-std-end", str(SIGMA),
        "--actor-estimator", "gaussian_score",
        "--actor-lr", str(ACTOR_LR),
        "--critic-lr", str(CRITIC_LR),
        "--critic-shared-lr-scale", str(CRITIC_SHARED_LR_SCALE),
        "--evaluation-scope", "train_only",
        "--max-wall-seconds", str(MAX_WALL_SECONDS),
    ]
    runner_main()


if __name__ == "__main__":
    main()
