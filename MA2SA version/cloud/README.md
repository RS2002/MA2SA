# Cloud scheduling

This task keeps the existing `code/` and `configs/` layout. Download the
Alibaba cluster-trace files and the frozen split manifest from the project
sources, then place them under `data/processed/` and `data/split_manifest.json`.
The release does not contain those data or any checkpoint. The loader verifies
the pinned SHA256 values before opening the replay.

Phase 1 pretraining:

```bash
cd cloud
python -m code.pretrain --data-dir data/processed \
  --split-manifest data/split_manifest.json \
  --config configs/pretrain.json --output runs/pretrain --seed 0
```

Centralized Method A fine-tuning:

```bash
python -m code.finetune --data-dir data/processed \
  --split-manifest data/split_manifest.json \
  --config configs/finetune.json \
  --pretrain-checkpoint runs/pretrain/phase1.pt \
  --output runs/finetune --seed 0
```

The Cloud implementation uses the Gaussian score estimator with fixed noise
standard deviation `0.05`, twin critics, feasible matching, and no state-value
head. The Cloud source did not contain the ride/ambulance row-entropy term, so
it is kept as the task-specific implementation instead of being silently
introduced here. Training and evaluation are kept separate in the runner. Use
separate output directories for different seeds.
