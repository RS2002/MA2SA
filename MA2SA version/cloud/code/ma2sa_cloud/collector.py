"""Chronological full-native-epoch rollout collection with exact cost accounting.

Policy sees current observations only. Every native epoch contributes one
transition, including empty queues. A nonterminal next observation is built
after exactly one begin_epoch for the next epoch and then reused for its
action. after_transition runs before that next action, permitting online
updates. Terminal ages are charged exactly once on the last transition.
"""

from dataclasses import dataclass
import math
import operator
import time

import numpy as np
import torch

from .actions import Action
from .features import build_observation
from .replay import Transition


@dataclass(frozen=True)
class EpisodeResult:
    metrics: dict
    reward_sum: float
    n_epochs: int
    transitions: tuple[Transition, ...]
    local_reward_sum: torch.Tensor
    n_assignments: int
    elapsed_s: float


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a nonnegative integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a nonnegative integer") from error
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _action_assignments(obs, action):
    if not isinstance(action, Action):
        raise ValueError("policy must return Action")
    cols = action.cols
    if not isinstance(cols, torch.Tensor) or cols.dtype != torch.long or cols.shape != (obs.n_machines,):
        raise ValueError("action.cols must be torch.long[n_machines]")
    cols = cols.detach().cpu().clone()
    if torch.any(cols < 0) or torch.any(cols > obs.n_tasks):
        raise ValueError("action contains an invalid candidate column")
    real = cols[cols < obs.n_tasks]
    if len(torch.unique(real)) != len(real):
        raise ValueError("action repeats a real task")
    assignments = tuple((int(obs.candidates[int(col)]), i)
                        for i, col in enumerate(cols.tolist()) if col < obs.n_tasks)
    if len(action.assignments) != len(assignments) or set(action.assignments) != set(assignments):
        raise ValueError("action assignments disagree with its stored full columns")
    for _j, i in assignments:
        if not bool(obs.feasible[i, int(cols[i])]):
            raise ValueError("action selected an infeasible edge")
    return cols, assignments


def _copy_transition(value):
    return Transition(value.obs.clone(), value.cols.clone(), value.reward,
                      value.next_obs.clone(), value.done, value.epoch,
                      value.episode, value.local_reward.clone())


def collect_episode(env, policy, *, episode=0, max_tasks=1000,
                    after_transition=None, retain_transitions=False):
    """Reset and collect one complete native episode.

    Scalar reward is Phase2's negative all-task waiting/service objective.
    Phase1 local_reward is a separate vector: for each accepted task its
    machine gets min(epoch_s/duration,10), otherwise zero. No scalar reward is
    broadcast. Callbacks receive private clones, so mutating one cannot alter
    the next policy input or a retained trajectory. No rollout is retained by
    default; the caller can stream transitions to replay via the callback.
    """
    episode = _integer(episode, "episode")
    max_tasks = _integer(max_tasks, "max_tasks")
    if not isinstance(retain_transitions, bool):
        raise ValueError("retain_transitions must be boolean")
    if env.n_tasks <= 0 or not np.all(np.isfinite(env.dur)) or np.any(env.dur <= 0):
        raise ValueError("a nonempty window with finite positive durations is required")
    if not math.isfinite(float(env.epoch_s)) or env.epoch_s <= 0:
        raise ValueError("epoch length must be finite and positive")
    started = time.monotonic()
    env.reset()
    env.begin_epoch()
    obs = build_observation(env, max_tasks=max_tasks)
    rewards, retained = [], []
    local_total = torch.zeros(env.n_machines, dtype=torch.float64)
    n_epochs, n_assignments = 0, 0
    while not env.done:
        epoch = int(env.epoch)
        action = policy(obs.clone())
        cols, assignments = _action_assignments(obs, action)
        env.apply(assignments)
        if any(not env.assigned[j] for j, _i in assignments):
            raise RuntimeError("environment did not accept a validated current action")
        reward = -math.fsum(float(env.wait[j] / env.dur[j]) for j, _i in assignments) / env.n_tasks
        local = torch.zeros(env.n_machines, dtype=torch.float32)
        for j, i in assignments:
            local[i] = min(float(env.epoch_s / env.dur[j]), 10.)
        done = bool(env.done)
        if done:
            env.finalize()
            reward -= math.fsum(float(env.wait[j] / env.dur[j]) for j in env.pending) / env.n_tasks
        else:
            env.begin_epoch()
        next_obs = build_observation(env, max_tasks=max_tasks)
        transition = Transition(obs.clone(), cols, float(reward), next_obs.clone(),
                                done, epoch, episode, local)
        if retain_transitions:
            retained.append(_copy_transition(transition))
        if after_transition is not None:
            after_transition(_copy_transition(transition))
        rewards.append(float(reward))
        local_total += local.double()
        n_assignments += len(assignments)
        n_epochs += 1
        obs = next_obs
    metrics = env.metrics()
    cost = float(np.mean(env.wait / env.dur))
    if not np.isfinite(env.wait).all() or not math.isfinite(cost):
        raise RuntimeError("full episode did not assign finite terminal waits to all tasks")
    reward_sum = math.fsum(rewards)
    error = abs(reward_sum + cost)
    if error > 1e-10 * max(1., abs(cost)):
        raise RuntimeError("transition rewards do not equal the negative full-task objective")
    if n_epochs != env.n_epochs or n_assignments != int(env.assigned.sum()):
        raise RuntimeError("collector lost native epochs or actual admissions")
    metrics = dict(metrics, all_task_cost=cost, reward_identity_abs_error=error)
    return EpisodeResult(metrics, reward_sum, n_epochs, tuple(retained), local_total,
                         n_assignments, time.monotonic() - started)


__all__ = ["EpisodeResult", "collect_episode"]
