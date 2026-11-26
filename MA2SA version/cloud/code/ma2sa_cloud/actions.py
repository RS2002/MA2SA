"""Exact complete matching actions with explicit score-level exploration.

Every machine chooses a feasible real candidate or its own null alternative.
Scores supplied here are full edge potentials, including the null column.
Gaussian noise is iid at that supplied score level; it is neither a Gibbs
sample nor noise on normalized probabilities. Infeasible real edges are
ignored. Null entries receive the same noise distribution as real entries.
"""

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

if TYPE_CHECKING:
    from .features import Observation


@dataclass(frozen=True)
class Action:
    """Full action in candidate-column and environment-task coordinates.

    ``full_score`` sums the scores ACTUALLY solved, including perturbation or
    epsilon-Q replacement and all selected null entries. For a clean score or
    differentiable actor objective, call ``full_action_score(clean, cols)``.
    """

    cols: torch.Tensor
    assignments: tuple[tuple[int, int], ...]
    full_score: float
    noise_std: float
    # The exact iid Gaussian draw used by solve_action. It is returned so a
    # score-function actor update can use the same latent sample that produced
    # this matching. Infeasible entries are present in the draw but excluded
    # by score_mask.
    noise: torch.Tensor | None = None
    score_mask: torch.Tensor | None = None


def _integer_vector(value, name):
    if isinstance(value, torch.Tensor):
        if value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
            raise ValueError(f"{name} must contain integers")
        raw = value.detach().cpu().numpy()
    else:
        raw = np.asarray(value)
    if raw.ndim != 1 or (raw.size and raw.dtype.kind not in "iu"):
        raise ValueError(f"{name} must be a one-dimensional integer sequence")
    return raw.astype(np.int64, copy=False)


def _score_array(scores):
    if isinstance(scores, torch.Tensor):
        if scores.is_complex() or not scores.is_floating_point():
            raise ValueError("scores must be a real floating tensor")
        values = scores.detach().cpu().to(torch.float64).numpy().copy()
    else:
        raw = np.asarray(scores)
        if raw.dtype.kind not in "fiu":
            raise ValueError("scores must be a real numeric matrix")
        values = np.asarray(raw, dtype=np.float64).copy()
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("scores must have shape [machines, candidates+1]")
    return values


def _problem(obs, scores):
    values = _score_array(scores)
    n, columns = values.shape
    candidates = _integer_vector(obs.candidates, "obs.candidates")
    m = len(candidates)
    if columns != m + 1 or len(set(candidates.tolist())) != m or np.any(candidates < 0):
        raise ValueError("score columns must match unique candidate IDs plus null")
    raw_feasible = obs.feasible
    if isinstance(raw_feasible, torch.Tensor):
        if raw_feasible.dtype != torch.bool:
            raise ValueError("obs.feasible must be boolean")
        feasible = raw_feasible.detach().cpu().numpy()
    else:
        feasible = np.asarray(raw_feasible)
        if feasible.dtype != np.bool_:
            raise ValueError("obs.feasible must be boolean")
    if feasible.shape != (n, m):
        raise ValueError("obs.feasible must cover exactly the real candidate edges")
    feasible = np.concatenate((feasible, np.ones((n, 1), dtype=bool)), axis=1)
    if not np.isfinite(values[feasible]).all():
        raise ValueError("all feasible real and null scores must be finite")
    return values, candidates, feasible


def full_action_score(logpot, cols):
    """Sum one original score per machine, retaining torch autograd.

    This does not validate environmental feasibility; ``solve_action`` and
    ReplayBuffer do. It validates full columns and real-task uniqueness.
    """
    indices = _integer_vector(cols, "cols")
    if isinstance(logpot, torch.Tensor):
        if logpot.ndim != 2 or logpot.shape[1] < 1 or logpot.is_complex():
            raise ValueError("logpot must be a real [machines,candidates+1] matrix")
        n, columns = logpot.shape
        if indices.shape != (n,) or np.any(indices < 0) or np.any(indices >= columns):
            raise ValueError("cols must select one valid entry per machine")
        real = indices[indices < columns - 1]
        if len(real) != len(set(real.tolist())):
            raise ValueError("real task columns must be unique")
        index = torch.as_tensor(indices.copy(), dtype=torch.long, device=logpot.device)
        chosen = logpot[torch.arange(n, device=logpot.device), index]
        if not torch.isfinite(chosen).all():
            raise ValueError("selected scores must be finite")
        return chosen.sum()
    values = _score_array(logpot)
    n, columns = values.shape
    if indices.shape != (n,) or np.any(indices < 0) or np.any(indices >= columns):
        raise ValueError("cols must select one valid entry per machine")
    real = indices[indices < columns - 1]
    if len(real) != len(set(real.tolist())):
        raise ValueError("real task columns must be unique")
    selected = values[np.arange(n), indices]
    if not np.isfinite(selected).all():
        raise ValueError("selected scores must be finite")
    total = math.fsum(float(value) for value in selected)
    if not math.isfinite(total):
        raise OverflowError("selected full score overflows")
    return total


def _solve(values, candidates, feasible, noise_std, noise=None, score_mask=None):
    n, columns = values.shape
    m = columns - 1
    if not n:
        return Action(torch.empty(0, dtype=torch.long), (), 0.0, float(noise_std),
                      noise=noise, score_mask=score_mask)
    # One private dummy per row makes null reusable while real tasks remain
    # globally unique. A finite complete assignment always exists.
    cost = np.full((n, m + n), np.inf, dtype=np.float64)
    cost[:, :m] = np.where(feasible[:, :m], -values[:, :m], np.inf)
    rows = np.arange(n)
    cost[rows, m + rows] = -values[:, m]
    selected_rows, expanded_cols = linear_sum_assignment(cost)
    if not np.array_equal(selected_rows, rows):
        raise RuntimeError("exact solver did not assign every machine")
    cols = np.where(expanded_cols < m, expanded_cols, m).astype(np.int64)
    if not feasible[rows, cols].all():
        raise RuntimeError("solver returned an infeasible entry")
    assignments = tuple((int(candidates[cols[i]]), int(i)) for i in rows if cols[i] < m)
    return Action(torch.from_numpy(cols.copy()).long(), assignments,
                  full_action_score(values, cols), float(noise_std),
                  noise=noise, score_mask=score_mask)


def solve_action(obs: "Observation", scores, noise_std=0.0,
                 rng=None, noise_clip=None):
    """Solve exact full-score matching, optionally with iid Gaussian noise.

    Positive ``noise_std`` requires an explicit NumPy Generator. A positive
    scale draws a full score-shaped iid array, including infeasible entries
    which are subsequently ignored. A symmetric ``noise_clip`` clips that
    noise to [-clip,+clip], preserving zero mean but changing its distribution.
    With std=0 no random values are consumed. Inputs are never modified.
    """
    if not math.isfinite(float(noise_std)) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative")
    if noise_clip is not None and (not math.isfinite(float(noise_clip)) or noise_clip < 0):
        raise ValueError("noise_clip must be finite and nonnegative")
    values, candidates, feasible = _problem(obs, scores)
    # A row with no real feasible edge is forced to choose null. Its null noise
    # cannot change the action and must not create a spurious actor gradient.
    has_real = feasible[:, :-1].any(axis=1)
    score_mask = feasible.copy()
    score_mask[:, -1] &= has_real
    sampled_noise = None
    if noise_std > 0:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("positive noise requires an explicit NumPy Generator")
        noise = rng.normal(0.0, float(noise_std), size=values.shape)
        sampled_noise = torch.from_numpy(noise.copy()).to(torch.float32)
        if noise_clip is not None:
            noise = np.clip(noise, -float(noise_clip), float(noise_clip))
        # Infeasible -inf/NaN values are irrelevant; do not let arithmetic on
        # them emit warnings or leak into the finite score problem.
        values[feasible] += noise[feasible]
        if not np.isfinite(values[feasible]).all():
            raise OverflowError("perturbed feasible scores overflow")
    return _solve(values, candidates, feasible, noise_std,
                  noise=sampled_noise,
                  score_mask=torch.from_numpy(score_mask.copy()))


def eps_q_action(obs: "Observation", raw, eps, rng, big=1000.0):
    """Paper-style Phase1 epsilon-Q replacement, followed by the same solver.

    Uniformly select exactly floor(eps*Nfinite) feasible elements WITHOUT
    replacement and SET them to ``big``. Every row's null is a finite option
    and is included. Infeasible real entries are excluded. This discretization
    of a proportion is explicit; it is not Bernoulli edge perturbation or an
    additive bonus. eps=0 consumes no RNG values. ``big`` must actually exceed
    all eligible clean values when any replacement is requested.
    """
    if not math.isfinite(float(eps)) or not 0 <= eps <= 1:
        raise ValueError("eps must be in [0,1]")
    if not math.isfinite(float(big)) or big <= 0:
        raise ValueError("big must be finite and positive")
    values, candidates, feasible = _problem(obs, raw)
    eligible = np.flatnonzero(feasible.ravel())
    count = int(math.floor(float(eps) * len(eligible)))
    if count:
        if not isinstance(rng, np.random.Generator):
            raise ValueError("epsilon replacements require an explicit NumPy Generator")
        if not big > float(values[feasible].max()):
            raise ValueError("big must exceed all eligible raw Q values")
        selected = rng.choice(eligible, size=count, replace=False)
        values.ravel()[selected] = float(big)
    return _solve(values, candidates, feasible, noise_std=0.0)


__all__ = ["Action", "solve_action", "eps_q_action", "full_action_score"]
