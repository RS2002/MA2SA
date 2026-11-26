"""Verified frozen train/validation splits; no test-split loading interface.

This loader reuses the machine-corrected segment replay dataset and the exact
round-2 task-ID lists. It does not choose windows by observed performance.
Byte hashes are checked against both pinned expected values and the dataset
manifest. Machine CSV row order is retained, including simultaneous events.
Task DataFrame row order is the frozen split-ID order.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .env import CloudClusterEnv


# Keep the release portable.  Put the downloaded, verified files under
# ``cloud/data/processed`` or set ``MA2SA_CLOUD_ROOT`` to an existing Cloud
# experiment directory.  No local machine path is embedded in the package.
DEFAULT_CLOUD = Path(os.environ.get(
    "MA2SA_CLOUD_ROOT", Path(__file__).resolve().parents[2] / "data"
))
DEFAULT_DATA_DIR = DEFAULT_CLOUD / "processed"
DEFAULT_SPLIT_MANIFEST = DEFAULT_CLOUD / "split_manifest.json"
EXPECTED_CSV_HASHES = {
    "machines.csv": "30f49c8ee8034a114aa8519bdcff50dd3b4326a2c06126c9575a28b22863b771",
    "tasks.csv": "31a906ff2dd8975a63fdf97aeae2f3c0138f815ef395b850028d5a567072c6ad",
}
EXPECTED_SPLIT_MANIFEST_SHA256 = "e3f36f5667f3ff1e6c6a9dd0ff1801606448402763b1a29321267d389a3df8b2"
EPOCH_S = 60.


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def task_ids_sha256(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class FrozenSplit:
    split: str
    machines: pd.DataFrame
    tasks: pd.DataFrame
    metadata: dict
    epoch_s: float = EPOCH_S

    def make_env(self):
        """Return a fresh empty-system replay; native t0 is first arrival."""
        return CloudClusterEnv(self.machines.copy(deep=True), self.tasks.copy(deep=True),
                               epoch_s=self.epoch_s)

    new_env = make_env


def _ids(value, name):
    if not isinstance(value, list) or not value or not all(isinstance(x, str) and x for x in value):
        raise ValueError(f"{name} must be a nonempty list of string IDs")
    if len(set(value)) != len(value):
        raise ValueError(f"{name} contains duplicate IDs")
    return value


def load_frozen_split(split="train", data_dir=DEFAULT_DATA_DIR,
                      split_manifest=DEFAULT_SPLIT_MANIFEST, *,
                      expected_csv_hashes=None,
                      expected_split_manifest_sha256=EXPECTED_SPLIT_MANIFEST_SHA256):
    """Load only train or val after byte-hash and frozen-ID verification.

    Default pins identify the current real dataset. Explicit alternative pins
    allow a separately frozen fixture or future version; hashes cannot be
    disabled. Returned metadata records every actual/pinned hash. Test is
    rejected before opening any file.
    """
    if split not in ("train", "val"):
        raise ValueError("only frozen train and val are available; test is sealed")
    data_dir, split_manifest = Path(data_dir), Path(split_manifest)
    pins = dict(EXPECTED_CSV_HASHES if expected_csv_hashes is None else expected_csv_hashes)
    if set(pins) != {"machines.csv", "tasks.csv"} or not all(
            isinstance(v, str) and len(v) == 64 for v in pins.values()):
        raise ValueError("explicit 64-character CSV SHA256 pins are required")
    if not isinstance(expected_split_manifest_sha256, str) or len(expected_split_manifest_sha256) != 64:
        raise ValueError("an explicit split-manifest SHA256 pin is required")
    split_hash = sha256(split_manifest)
    if split_hash != expected_split_manifest_sha256:
        raise ValueError("split manifest SHA256 differs from the pinned version")
    config = json.loads(split_manifest.read_text())
    data_manifest_path = data_dir / "MANIFEST.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    actual_hashes = {name: sha256(data_dir / name) for name in pins}
    declared = data_manifest.get("corrected_inputs", {})
    if actual_hashes != pins or any(declared.get(name) != digest for name, digest in actual_hashes.items()):
        raise ValueError("dataset CSV SHA256 mismatch against pin or dataset manifest")
    try:
        split_configs = config["splits"]
        train_ids = _ids(split_configs["train"]["task_ids"], "train task_ids")
        val_ids = _ids(split_configs["val"]["task_ids"], "val task_ids")
        selected_ids = split_configs[split]["task_ids"]
        raw_machine_ids = config["machine_ids"]
    except (KeyError, TypeError) as error:
        raise ValueError("invalid frozen split manifest") from error
    if set(train_ids) & set(val_ids):
        raise ValueError("train and val frozen task IDs overlap")
    for name, ids in (("train", train_ids), ("val", val_ids)):
        if task_ids_sha256(ids) != split_configs[name].get("task_ids_sha256"):
            raise ValueError(f"{name} task-ID sequence hash mismatch")
    if (not isinstance(raw_machine_ids, list) or not raw_machine_ids
            or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_machine_ids)
            or len(set(raw_machine_ids)) != len(raw_machine_ids)):
        raise ValueError("machine_ids must be unique integer IDs")
    machines = pd.read_csv(data_dir / "machines.csv", dtype={"machine_id": "int64"})
    tasks = pd.read_csv(data_dir / "tasks.csv", dtype={"task_id": str})
    required_m = {"machine_id", "time", "capacity_cpu", "capacity_memory", "up"}
    required_t = {"task_id", "submit_time", "duration", "cpu_req", "mem_req", "priority"}
    if not required_m <= set(machines) or not required_t <= set(tasks):
        raise ValueError("missing required machine/task CSV columns")
    if tasks.task_id.isna().any() or tasks.task_id.duplicated().any():
        raise ValueError("task table IDs must be present and unique")
    missing = (set(train_ids) | set(val_ids)) - set(tasks.task_id)
    if missing:
        raise ValueError(f"frozen task IDs missing from CSV: {len(missing)}")
    machines = machines[machines.machine_id.isin(raw_machine_ids)].copy().reset_index(drop=True)
    if set(machines.machine_id) != set(raw_machine_ids):
        raise ValueError("frozen machine IDs missing from CSV")
    tasks = tasks.set_index("task_id", drop=False).loc[selected_ids].copy().reset_index(drop=True)
    if tasks.task_id.tolist() != selected_ids:
        raise RuntimeError("frozen task order was not preserved")
    numeric_m = machines[["time", "capacity_cpu", "capacity_memory", "up"]].to_numpy(dtype=float)
    numeric_t = tasks[["submit_time", "duration", "cpu_req", "mem_req", "priority"]].to_numpy(dtype=float)
    if not np.isfinite(numeric_m).all() or not np.isfinite(numeric_t).all():
        raise ValueError("selected replay inputs must be finite")
    if (tasks.duration <= 0).any() or (tasks.cpu_req <= 0).any() or (tasks.mem_req <= 0).any():
        raise ValueError("selected task durations and requests must be positive")
    if (machines.capacity_cpu < 0).any() or (machines.capacity_memory < 0).any() or not machines.up.isin((0, 1)).all():
        raise ValueError("machine capacities/up flags are invalid")
    metadata = dict(split=split, data_dir=str(data_dir.resolve()),
        split_manifest=str(split_manifest.resolve()), csv_sha256=actual_hashes,
        split_manifest_sha256=split_hash, dataset_manifest_sha256=sha256(data_manifest_path),
        task_ids_sha256=task_ids_sha256(selected_ids), n_tasks=len(tasks),
        n_machines=len(raw_machine_ids), machine_ids=tuple(raw_machine_ids),
        task_order="split-manifest task_ids sequence; environment applies its fixed submit-time sort",
        machine_event_order="original CSV order; environment stable-sorts by time",
        epoch_s=EPOCH_S, candidate_cap=1000,
        scope=data_manifest.get("scope", "Frozen synthetic segment replay; known service times."))
    return FrozenSplit(split=split, machines=machines, tasks=tasks, metadata=metadata)
