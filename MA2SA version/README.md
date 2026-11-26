# MA2SA version

This directory contains the latest centralized fine-tuning implementation for
the three tasks in `Triple-BERT version`. The pretraining code and task
preprocessing layout are retained. The fine-tuning stage uses Gaussian
perturb-and-MAP Method A with row-level assignment entropy enabled by default.

The optional state-value baseline is disabled by default. For the ride-sharing
and ambulance scripts, add `--train_v` only when that ablation is required.
No dataset, checkpoint, routing service image, or generated result is included.
Each task README gives the official download links and the commands.

## Tasks

- `ride-sharing` uses the NYC TLC trip-record dataset.
- `ambulance-dispatch` uses the public New York EMS, hospital, and ZIP-code
  sources listed in its README.
- `cloud` uses the verified Alibaba cluster-trace inputs and frozen split
  manifest. Its Phase 1 and Method A Phase 2 entry points retain the original
  `code/` and `configs/` layout.
