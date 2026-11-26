# Method A: Gaussian Perturb-and-MAP centralized fine-tuning

This directory is a copy of the Round 8 Cloud candidate. The original Round 8 source and the earlier truncated estimator are preserved separately. Method A changes only the centralized actor estimator and the associated target-action noise. Phase 1 pretraining, Actor-BERT, QK scoring, feasible matching, state, reward and simulator are retained.

Method A defines the stochastic policy by the code path actually used during training

```text
M_theta(s) -> M_theta(s) + sigma * Gaussian noise -> exact feasible matching
```

The actor loss uses the same Gaussian draw returned by `solve_action`. Infeasible real edges and forced-null rows are excluded from the score mask. Null entries in rows with at least one feasible real edge remain active. The initial configuration uses `sigma=0.05`, `gamma=0.99`, no noise clipping, no row-centering and no antithetic sampling. Shared actor features are detached from critic updates with `--critic-shared-lr-scale 0` in the command below, so the diagnostic isolates the new actor estimator.

## Files

- `ma2sa_cloud/actions.py` returns the matching, the Gaussian draw and the active score mask.
- `ma2sa_cloud/trainer.py` supports the original `truncated` estimator and `gaussian_score` Method A.
- `ma2sa_cloud/run.py` adds `--actor-estimator gaussian_score` and fixed-sigma validation.
- `method_a_gradcheck.py` checks the one-server/one-task Gaussian gradient. Both real and null scores are perturbed, so the closed form uses `sqrt(2)*sigma`.

## Package layout and server command

The release deliberately excludes data and weights.  The portable runner uses
these paths under the task directory:

```text
data      data/processed
split     data/split_manifest.json
parent    data/phase1.pt
output    runs/method_a_seed0
```

The dataset and manifest are checked by their pinned SHA256 hashes.  The
parent checkpoint is a completed Phase 1 checkpoint. If an existing Cloud
checkout is mounted elsewhere, set `MA2SA_CLOUD_ROOT` or pass `--data-dir` and
`--split-manifest` to the command wrappers.

The server environment must provide Python 3 with PyTorch, NumPy and pandas.

Run the one-shot job with no command-line arguments:

```bash
conda activate zzj
cd /path/to/method_a_code
python method_a_gradcheck.py
python run_method_a.py
```

`run_method_a.py` uses the retained 12-episode Phase 1 parent configuration,
then six Phase 2 episodes with 64 scheduled updates per episode, batch size 4,
replay capacity 512, fixed Gaussian noise
`sigma=0.05`, actor learning rate `1e-5`, critic learning rate `1e-4`, a zero
critic-to-shared-actor learning-rate scale, training-only evaluation, and a
one-hour wall budget.  These defaults and the project paths are visible at
the top of the script.  No data or checkpoint copying is required.

The equivalent explicit command is:

```bash
python -m ma2sa_cloud.run \
  --out runs/method_a_seed0 \
  --fork-phase1 /path/to/phase1.pt \
  --seed 0 \
  --phase2-episodes 6 \
  --phase2-updates-per-episode 64 \
  --batch-size 4 \
  --replay-capacity 512 \
  --exploration-std 0.05 \
  --exploration-std-end 0.05 \
  --actor-estimator gaussian_score \
  --actor-lr 0.00001 \
  --critic-lr 0.0001 \
  --critic-shared-lr-scale 0 \
  --evaluation-scope train_only \
  --max-wall-seconds 3600
```

`--evaluation-scope train_only` avoids using validation outcomes while checking
the estimator.  If you run a different seed, use a separate output directory.

Resume only at a completed episode boundary

```bash
python -m ma2sa_cloud.run \
  --out runs/method_a_seed0 \
  --resume \
  --seed 0 \
  --actor-estimator gaussian_score \
  --exploration-std 0.05 \
  --exploration-std-end 0.05 \
  --critic-shared-lr-scale 0 \
  --evaluation-scope train_only
```

Run seeds in separate output directories. Do not select a checkpoint using a test result. The first full experiment should report the initial parent, every final checkpoint, the fixed-sigma configuration, actor gradient norms before clipping, action agreement between noisy and clean matching, deterministic evaluation reward, and stochastic rollout reward.

