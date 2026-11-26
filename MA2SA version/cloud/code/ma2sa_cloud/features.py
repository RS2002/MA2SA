"""Causal Cloud observations with semantic, non-spatial global tokens.

Call after ``env.begin_epoch``. Static task metadata are accessed only at
current pending indices. Running finish times rely on known service durations
and the simulator's continuing-through-machine-removal lifecycle. They are
scheduled releases, not predictions of future arrivals or capacity changes.
This finite observation is not claimed to be a complete Markov state.

``hist['observed_arrivals']`` is an append-only log populated by the environment
as arrivals become visible; each record contains time, cpu_req, mem_req,
duration, priority. Missing history gives a zero arrival token, so an older
environment remains usable but does not supply arrival-history information.
No future arrival/event table, task total, or terminal horizon is read here.
"""

from dataclasses import dataclass
import math

import numpy as np
import torch


MACHINE_DIM = 15
TASK_DIM = 7
GLOBAL_DIM = 12
GLOBAL_TOKENS = 4
RUNNING_DIM = 3
N_MACHINE_FEATURES = MACHINE_DIM
N_TASK_FEATURES = TASK_DIM
N_GLOBAL_FEATURES = GLOBAL_DIM
N_GLOBAL_TOKENS = GLOBAL_TOKENS
RELEASE_HORIZONS_S = (60., 300., 900.)
TIME_SCALE_S = 900.
GLOBAL_TOKEN_NAMES = (
    "cluster_resources", "pending_queue", "scheduled_releases", "observed_arrivals",
)
GLOBAL_FEATURE_NAMES = (
    ("cpu_online_fraction", "cpu_cap_per_machine_squashed", "mem_cap_per_machine_squashed",
     "free_cpu_fraction", "free_mem_fraction", "used_cpu_fraction", "used_mem_fraction",
     "running_per_machine_squashed", "free_cpu_cv_squashed", "free_mem_cv_squashed",
     "cpu_cap_cv_squashed", "mem_cap_cv_squashed"),
    ("pending_per_machine_squashed", "pending_cpu_demand_share", "pending_mem_demand_share",
     "pending_cpu_work_share_900s", "pending_mem_work_share_900s",
     "mean_duration_squashed_900s", "max_duration_squashed_900s",
     "mean_age_squashed_900s", "max_age_squashed_900s", "mean_priority_squashed_10",
     "mean_cpu_request_squashed", "mean_mem_request_squashed"),
    ("cpu_release_60s_fraction", "mem_release_60s_fraction",
     "cpu_release_300s_fraction", "mem_release_300s_fraction",
     "cpu_release_900s_fraction", "mem_release_900s_fraction",
     "earliest_remaining_squashed_900s", "latest_remaining_squashed_900s",
     "mean_remaining_squashed_900s", "median_remaining_squashed_900s",
     "running_fraction_due_60s", "running_fraction_due_300s"),
    tuple(f"observed_arrivals_{int(h)}s_{suffix}" for h in RELEASE_HORIZONS_S
          for suffix in ("count_per_machine_squashed", "cpu_work_share_900s",
                         "mem_work_share_900s", "mean_duration_squashed_900s")),
)
RUNNING_FEATURE_NAMES = ("remaining_over_remaining_plus_900s",
                         "cpu_over_current_capacity_clipped", "mem_over_current_capacity_clipped")
MACHINE_FEATURE_NAMES = (
    "free_cpu_fraction", "free_mem_fraction", "used_cpu_fraction_clipped",
    "used_mem_fraction_clipped", "cpu_online", "log1p_cpu_capacity",
    "running_count_over_current_max",
    "cpu_release_60s_fraction", "mem_release_60s_fraction",
    "cpu_release_300s_fraction", "mem_release_300s_fraction",
    "cpu_release_900s_fraction", "mem_release_900s_fraction",
    "earliest_remaining_squashed_900s", "latest_remaining_squashed_900s",
)


@dataclass
class Observation:
    mf: torch.Tensor
    tf: torch.Tensor
    gf: torch.Tensor
    running: torch.Tensor
    running_lengths: torch.Tensor
    feasible: torch.Tensor
    candidates: tuple[int, ...]

    @property
    def n_machines(self):
        return int(self.mf.shape[0])

    @property
    def n_tasks(self):
        return int(self.tf.shape[0])

    @property
    def running_mask(self):
        """True denotes a real running entry; False denotes padding."""
        positions = torch.arange(self.running.shape[1], device=self.running_lengths.device)
        return positions[None, :] < self.running_lengths[:, None]

    def clone(self):
        return Observation(*(getattr(self, name).clone() for name in
            ("mf", "tf", "gf", "running", "running_lengths", "feasible")),
            candidates=tuple(self.candidates))

    def to(self, device):
        """Return an observation on device, preserving float/long/bool dtypes."""
        return Observation(*(getattr(self, name).to(device=device) for name in
            ("mf", "tf", "gf", "running", "running_lengths", "feasible")),
            candidates=tuple(self.candidates))


def _positive(values):
    x = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(x) & (x > 0), x, 0.)


def _squash(x, scale=1.):
    x = float(x)
    if not math.isfinite(x) or x <= 0:
        return 0.
    return x / (x + max(float(scale), 1e-12))


def _fraction(value, capacity):
    if not math.isfinite(float(capacity)) or capacity <= 0:
        return 0.
    return float(np.clip(value / capacity, 0., 1.))


def _cv(values):
    mean = float(np.mean(values)) if len(values) else 0.
    return _squash(float(np.std(values)) / mean) if mean > 0 else 0.


def _running_rows(env):
    rows = [[] for _ in range(env.n_machines)]
    for end, i, cpu, mem in env._heap:
        i = int(i)
        if not 0 <= i < env.n_machines:
            raise ValueError("running heap has an invalid machine index")
        if not math.isfinite(float(end)):
            continue
        cpu, mem = _positive((cpu, mem))
        rows[i].append((max(0., float(end) - float(env.t)), float(cpu), float(mem)))
    for row in rows:
        row.sort(key=lambda x: (x[0], x[1], x[2]))
    return rows


def _machine_and_running(env, rows):
    n = env.n_machines
    # Preserve the valid-data arithmetic of the historical 7 machine columns.
    mf = np.zeros((n, MACHINE_DIM), dtype=np.float32)
    up = np.asarray(env.cap_cpu) > 0
    cap_cpu = np.maximum(env.cap_cpu, 1e-9)
    cap_mem = np.maximum(env.cap_mem, 1e-9)
    mf[:, 0] = np.where(up, env.free_cpu / cap_cpu, 0.)
    mf[:, 1] = np.where(up, env.free_mem / cap_mem, 0.)
    mf[:, 2] = np.where(up, np.clip(env.used_cpu / cap_cpu, 0., 1.), 0.)
    mf[:, 3] = np.where(up, np.clip(env.used_mem / cap_mem, 0., 1.), 0.)
    mf[:, 4] = up.astype(np.float32)
    mf[:, 5] = np.log1p(env.cap_cpu)
    counts = np.asarray([len(row) for row in rows], dtype=np.float32)
    mf[:, 6] = counts / max(float(counts.max()) if n else 0., 1.)
    max_len = max(1, max((len(row) for row in rows), default=0))
    running = np.zeros((n, max_len, RUNNING_DIM), dtype=np.float32)
    lengths = np.asarray([len(row) for row in rows], dtype=np.int64)
    for i, row in enumerate(rows):
        for k, (remain, cpu, mem) in enumerate(row):
            running[i, k] = (_squash(remain, TIME_SCALE_S),
                             _fraction(cpu, env.cap_cpu[i]), _fraction(mem, env.cap_mem[i]))
        for k, horizon in enumerate(RELEASE_HORIZONS_S):
            due = [(c, m) for r, c, m in row if r <= horizon]
            cpu_due = sum(x[0] for x in due)
            mem_due = sum(x[1] for x in due)
            mf[i, 7 + 2*k:9 + 2*k] = (_fraction(cpu_due, env.cap_cpu[i]),
                                       _fraction(mem_due, env.cap_mem[i]))
        if row:
            mf[i, 13:] = (_squash(row[0][0], TIME_SCALE_S),
                          _squash(row[-1][0], TIME_SCALE_S))
    return mf, running, lengths


def _task_features(env, candidates):
    selected = np.asarray(candidates, dtype=int)
    tf = np.zeros((len(selected), TASK_DIM), dtype=np.float32)
    if not len(selected):
        return tf
    tf[:, 0] = env.cpu_req[selected]
    tf[:, 1] = env.mem_req[selected]
    tf[:, 2] = np.log1p(env.dur[selected]) / 12.
    tf[:, 3] = env.prio[selected] / 10.
    tf[:, 4] = (float(env.t) - env.submit[selected]) / float(env.epoch_s) / 60.
    tf[:, 5] = env.cpu_req[selected] / max(float(np.max(env.free_cpu)), 1e-9)
    tf[:, 6] = env.mem_req[selected] / max(float(np.max(env.free_mem)), 1e-9)
    return tf


def _global_features(env, rows, pending):
    n = max(int(env.n_machines), 1)
    caps_c, caps_m = _positive(env.cap_cpu), _positive(env.cap_mem)
    free_c, free_m = _positive(env.free_cpu), _positive(env.free_mem)
    used_c, used_m = _positive(env.used_cpu), _positive(env.used_mem)
    cap_c, cap_m = float(caps_c.sum()), float(caps_m.sum())
    flat_running = [x for row in rows for x in row]
    count_running = len(flat_running)
    gf = np.zeros((GLOBAL_TOKENS, GLOBAL_DIM), dtype=np.float32)
    gf[0] = (float(np.count_nonzero(caps_c)) / n, _squash(cap_c/n), _squash(cap_m/n),
             _fraction(free_c.sum(), cap_c), _fraction(free_m.sum(), cap_m),
             _fraction(used_c.sum(), cap_c), _fraction(used_m.sum(), cap_m),
             _squash(count_running, n), _cv(free_c), _cv(free_m), _cv(caps_c), _cv(caps_m))
    if pending:
        p = np.asarray(pending, dtype=int)
        cpu, mem = _positive(env.cpu_req[p]), _positive(env.mem_req[p])
        dur = _positive(env.dur[p])
        age = _positive(float(env.t) - env.submit[p])
        prio = _positive(env.prio[p])
        gf[1] = (_squash(len(p), n), _squash(cpu.sum(), cap_c), _squash(mem.sum(), cap_m),
                 _squash(np.dot(cpu, dur), cap_c * TIME_SCALE_S),
                 _squash(np.dot(mem, dur), cap_m * TIME_SCALE_S),
                 _squash(dur.mean(), TIME_SCALE_S), _squash(dur.max(), TIME_SCALE_S),
                 _squash(age.mean(), TIME_SCALE_S), _squash(age.max(), TIME_SCALE_S),
                 _squash(prio.mean(), 10.), _squash(cpu.mean()), _squash(mem.mean()))
    if flat_running:
        remain = np.asarray([x[0] for x in flat_running])
        for k, horizon in enumerate(RELEASE_HORIZONS_S):
            cpu = sum(c for r, c, _m in flat_running if r <= horizon)
            mem = sum(m for r, _c, m in flat_running if r <= horizon)
            gf[2, 2*k:2*k+2] = (_fraction(cpu, cap_c), _fraction(mem, cap_m))
        gf[2, 6:] = (_squash(remain.min(), TIME_SCALE_S), _squash(remain.max(), TIME_SCALE_S),
                      _squash(remain.mean(), TIME_SCALE_S), _squash(np.median(remain), TIME_SCALE_S),
                      np.mean(remain <= 60.), np.mean(remain <= 300.))
    arrivals = env.hist.get("observed_arrivals", [])
    for k, horizon in enumerate(RELEASE_HORIZONS_S):
        recent = [r for r in arrivals if math.isfinite(float(r["time"]))
                  and 0. <= float(env.t) - float(r["time"]) <= horizon]
        if recent:
            cpu = _positive([r["cpu_req"] for r in recent])
            mem = _positive([r["mem_req"] for r in recent])
            dur = _positive([r["duration"] for r in recent])
            gf[3, 4*k:4*k+4] = (_squash(len(recent), n),
                _squash(np.dot(cpu, dur), cap_c * TIME_SCALE_S),
                _squash(np.dot(mem, dur), cap_m * TIME_SCALE_S),
                _squash(dur.mean(), TIME_SCALE_S))
    return gf


def build_observation(env, max_tasks=1000):
    """Build CPU float32/long/bool tensors using information visible now.

    Candidates use oldest observed arrival first, with task index as a
    deterministic tie break. Queue tokens summarize every current pending
    task, even when the candidate cap is smaller. Running lengths may be zero;
    one padded row is retained so batch encoders can safely clamp empty
    sequence lengths while masking their representations.
    """
    if isinstance(max_tasks, bool) or not isinstance(max_tasks, (int, np.integer)) or max_tasks < 0:
        raise ValueError("max_tasks must be a nonnegative integer")
    if env.n_machines <= 0:
        raise ValueError("at least one machine is required")
    if not math.isfinite(float(env.t)) or not math.isfinite(float(env.epoch_s)) or env.epoch_s <= 0:
        raise ValueError("current time and positive epoch length must be finite")
    pending = sorted((int(j) for j in env.pending), key=lambda j: (float(env.submit[j]), j))
    candidates = tuple(pending[:int(max_tasks)])
    rows = _running_rows(env)
    mf, running, lengths = _machine_and_running(env, rows)
    tf = _task_features(env, candidates)
    gf = _global_features(env, rows, pending)
    feasible = np.zeros((env.n_machines, len(candidates)), dtype=bool)
    if candidates:
        selected = np.asarray(candidates, dtype=int)
        feasible = ((env.free_cpu[:, None] + 1e-12 >= env.cpu_req[selected][None, :])
                    & (env.free_mem[:, None] + 1e-12 >= env.mem_req[selected][None, :])
                    & (env.cap_cpu[:, None] > 0))
    return Observation(torch.from_numpy(mf), torch.from_numpy(tf), torch.from_numpy(gf),
                       torch.from_numpy(running), torch.from_numpy(lengths),
                       torch.from_numpy(feasible), candidates)
