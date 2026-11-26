"""Bounded off-policy replay with immutable-copy transition boundaries.

Sampling replayed transitions does not make them on-policy. Observation and
action are stored together; no action is recomputed from a later network.
All stored tensors are detached CPU clones. Samples and serialized states
are cloned again so callers cannot mutate the buffer through an alias.
"""

from dataclasses import dataclass, fields, is_dataclass
import copy
import math
import operator

import numpy as np
import torch

from .features import Observation


@dataclass(frozen=True)
class Transition:
    obs: "Observation"
    cols: torch.Tensor
    reward: float
    next_obs: "Observation"
    done: bool
    epoch: int
    episode: int
    local_reward: torch.Tensor | None = None


def _cpu_clone(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(**{field.name: _cpu_clone(getattr(value, field.name))
                              for field in fields(value)})
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {key: _cpu_clone(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    return copy.deepcopy(value)


def _positive_int(value, name, allow_zero=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if result < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return result


def _validate_observation(obs):
    if not isinstance(obs, Observation):
        raise ValueError("replay observations must be Observation instances")
    if (not isinstance(obs.candidates, tuple)
            or any(isinstance(j, (bool, np.bool_)) or not isinstance(j, (int, np.integer)) or j < 0
                   for j in obs.candidates)
            or len(set(obs.candidates)) != len(obs.candidates)):
        raise ValueError("observation candidates must be unique nonnegative integer tuple")
    for name in ("mf", "tf", "gf", "running"):
        tensor = getattr(obs, name)
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point() or not torch.isfinite(tensor).all():
            raise ValueError(f"observation {name} must be finite floating tensor")
    if obs.mf.ndim != 2 or obs.tf.ndim != 2 or obs.gf.ndim != 2 or obs.running.ndim != 3:
        raise ValueError("invalid observation feature ranks")
    n, m = obs.mf.shape[0], len(obs.candidates)
    if obs.tf.shape[0] != m or obs.running.shape[0] != n or obs.running.shape[1] < 1:
        raise ValueError("observation entity dimensions disagree")
    if (not isinstance(obs.running_lengths, torch.Tensor)
            or obs.running_lengths.dtype != torch.long or obs.running_lengths.shape != (n,)
            or torch.any(obs.running_lengths < 0)
            or torch.any(obs.running_lengths > obs.running.shape[1])):
        raise ValueError("invalid observation running lengths")
    if (not isinstance(obs.feasible, torch.Tensor) or obs.feasible.dtype != torch.bool
            or obs.feasible.shape != (n, m)):
        raise ValueError("observation feasible must be boolean [machines,real candidates]")


def _validate_transition(value):
    if not isinstance(value, Transition):
        raise ValueError("ReplayBuffer accepts Transition instances")
    if value.obs is None or value.next_obs is None:
        raise ValueError("both observations are retained, including terminal next_obs")
    _validate_observation(value.obs)
    _validate_observation(value.next_obs)
    if value.obs.mf.shape[0] != value.next_obs.mf.shape[0]:
        raise ValueError("transition observations must retain the same machine identities")
    if not isinstance(value.cols, torch.Tensor) or value.cols.dtype != torch.long or value.cols.ndim != 1:
        raise ValueError("cols must be a one-dimensional torch.long tensor")
    feasible = torch.as_tensor(value.obs.feasible)
    if feasible.dtype != torch.bool or feasible.ndim != 2:
        raise ValueError("observation feasibility must be a boolean matrix")
    candidates = value.obs.candidates
    m = len(candidates)
    n = feasible.shape[0]
    feasible = torch.cat((feasible, torch.ones((n, 1), dtype=torch.bool, device=feasible.device)), dim=1)
    cols = value.cols.detach().to(device=feasible.device)
    if tuple(cols.shape) != (n,) or torch.any(cols < 0) or torch.any(cols > m):
        raise ValueError("transition columns do not match its observation")
    real = cols[cols < m]
    if len(torch.unique(real)) != len(real):
        raise ValueError("transition repeats a real task")
    if not feasible[torch.arange(n, device=feasible.device), cols].all():
        raise ValueError("transition action is infeasible at its stored observation")
    if not math.isfinite(float(value.reward)):
        raise ValueError("reward must be finite")
    if not isinstance(value.done, (bool, np.bool_)):
        raise ValueError("done must be boolean")
    _positive_int(value.epoch, "epoch", allow_zero=True)
    _positive_int(value.episode, "episode", allow_zero=True)
    if value.local_reward is not None:
        if (not isinstance(value.local_reward, torch.Tensor)
                or value.local_reward.shape != (n,)
                or not value.local_reward.is_floating_point()
                or not torch.isfinite(value.local_reward).all()):
            raise ValueError("local_reward must be a finite floating [machines] tensor")


class ReplayBuffer:
    """Uniform sampling without replacement from a fixed-capacity ring."""

    SCHEMA = "ma2sa_cloud_replay_v1"

    def __init__(self, capacity=1000):
        self.capacity = _positive_int(capacity, "capacity")
        self._storage = []
        self._next_index = 0

    def __len__(self):
        return len(self._storage)

    @property
    def next_index(self):
        return self._next_index

    def add(self, transition):
        _validate_transition(transition)
        stored = _cpu_clone(transition)
        if len(self._storage) < self.capacity:
            self._storage.append(stored)
        else:
            self._storage[self._next_index] = stored
        self._next_index = (self._next_index + 1) % self.capacity

    append = add
    push = add

    def sample(self, batch, rng):
        batch = _positive_int(batch, "batch")
        if batch > len(self):
            raise ValueError("sample batch exceeds stored transitions")
        if not isinstance(rng, np.random.Generator):
            raise ValueError("sampling requires an explicit NumPy Generator")
        indices = rng.choice(len(self), size=batch, replace=False)
        return [_cpu_clone(self._storage[int(index)]) for index in indices]

    def state_dict(self):
        def encode(item):
            raw = {field.name: _cpu_clone(getattr(item, field.name)) for field in fields(Transition)}
            for key in ("obs", "next_obs"):
                raw[key] = {field.name: _cpu_clone(getattr(getattr(item, key), field.name))
                            for field in fields(Observation)}
                raw[key]["candidates"] = tuple(int(j) for j in raw[key]["candidates"])
            raw["reward"], raw["done"] = float(raw["reward"]), bool(raw["done"])
            raw["epoch"], raw["episode"] = int(raw["epoch"]), int(raw["episode"])
            return raw
        return dict(schema=self.SCHEMA, capacity=self.capacity, size=len(self),
                    next_index=self._next_index,
                    storage=[encode(item) for item in self._storage])

    def load_state_dict(self, state):
        expected = {"schema", "capacity", "size", "next_index", "storage"}
        if not isinstance(state, dict) or set(state) != expected or state.get("schema") != self.SCHEMA:
            raise ValueError("invalid replay state schema")
        capacity = _positive_int(state["capacity"], "capacity")
        size = _positive_int(state["size"], "size", allow_zero=True)
        next_index = _positive_int(state["next_index"], "next_index", allow_zero=True)
        if capacity != self.capacity or size > capacity or not 0 <= next_index < capacity:
            raise ValueError("replay ring dimensions differ from configured capacity")
        if size < capacity and next_index != size:
            raise ValueError("partially filled replay insertion index must equal size")
        if not isinstance(state["storage"], list) or len(state["storage"]) != size:
            raise ValueError("replay storage length differs from size")
        transitions = []
        field_names = {field.name for field in fields(Transition)}
        for raw in state["storage"]:
            if not isinstance(raw, dict) or set(raw) != field_names:
                raise ValueError("replay transition fields differ from schema")
            decoded = dict(raw)
            observation_fields = {field.name for field in fields(Observation)}
            for key in ("obs", "next_obs"):
                if not isinstance(decoded[key], dict) or set(decoded[key]) != observation_fields:
                    raise ValueError("serialized observation fields differ from schema")
                decoded[key] = Observation(**decoded[key])
            transition = Transition(**decoded)
            _validate_transition(transition)
            transitions.append(_cpu_clone(transition))
        # Commit only after the ENTIRE incoming state has been validated.
        self._storage = transitions
        self._next_index = next_index


__all__ = ["Transition", "ReplayBuffer"]
