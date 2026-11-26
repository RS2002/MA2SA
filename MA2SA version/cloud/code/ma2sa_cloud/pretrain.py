"""Phase 1 per-machine DDQN and nonspatial global auxiliary learning.

Behavior actions are exact feasible matchings, selected by the acting layer.
Following the manuscript's individual DDQN target, each machine independently
selects its next feasible real task or null with the ONLINE raw Q scores; the
TARGET network evaluates that same row choice. These counterfactual next row
choices need not form a joint matching. This individual-value approximation
does not establish that coupled long-term matching values are additive.

The intended curriculum reward is a positive speed proxy on actual admission,
``min(60 / duration, 10)`` per admitting machine, zero for null. It differs from
the Phase 2 all-task waiting objective. ``Transition.local_reward`` supplies
this vector; a scalar global waiting reward is never silently broadcast.

Replay/collection owns chronology: store EVERY native epoch, including empty
candidate epochs, and give each nonterminal transition its next native-epoch
observation. This module neither skips idle observations nor splices episodes.
"""

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PretrainConfig:
    lr: float = 1e-4
    gamma: float = .99
    tau: float = .005
    aux_weight: float = 1.
    mask_fraction: float = .15
    grad_clip: float = 1.

    def __post_init__(self):
        for name in ("lr", "gamma", "tau", "aux_weight", "mask_fraction", "grad_clip"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.lr <= 0 or self.grad_clip <= 0:
            raise ValueError("lr and grad_clip must be positive")
        if not 0 <= self.gamma <= 1 or not 0 <= self.tau <= 1:
            raise ValueError("gamma and tau must lie in [0,1]")
        if self.aux_weight < 0 or not 0 <= self.mask_fraction <= 1:
            raise ValueError("aux_weight must be nonnegative and mask_fraction in [0,1]")


def _finite(tensor, name):
    if not bool(torch.isfinite(tensor).all()):
        raise ValueError(f"{name} must be finite")


def _cols(value, n, m, *, device, feasible):
    columns = torch.as_tensor(value, device=device)
    if (columns.shape != (n,) or columns.dtype == torch.bool
            or columns.is_floating_point() or columns.is_complex()):
        raise ValueError("transition cols must be integer [n_machines]")
    columns = columns.to(torch.long)
    if bool(torch.any(columns < 0)) or bool(torch.any(columns > m)):
        raise ValueError("transition action column outside tasks plus null")
    real = columns[columns < m]
    if real.numel() != torch.unique(real).numel():
        raise ValueError("stored behavior action repeats a real task")
    machine = torch.arange(n, device=device)
    real_rows = columns < m
    if bool(real_rows.any()) and not bool(feasible[machine[real_rows], columns[real_rows]].all()):
        raise ValueError("stored behavior action contains an infeasible real edge")
    return columns


def _feasible(obs, n, m, device):
    value = torch.as_tensor(obs.feasible, device=device)
    if value.dtype != torch.bool or value.shape != (n, m):
        raise ValueError("observation feasible must be bool [n_machines,n_tasks]")
    return value


def _scores(actor, obs, name):
    # Phase 1 trains the individual InputEncoder + shared QK path. The
    # relational Actor-BERT belongs to Phase 2 and must never be invoked here.
    pretraining_scores = getattr(actor, "pretraining_scores", None)
    scores = pretraining_scores(obs) if callable(pretraining_scores) else actor(obs).raw_scores
    if not isinstance(scores, Tensor):
        raise TypeError(f"{name} raw_scores must be a Tensor")
    n, m = int(obs.mf.shape[0]), int(obs.tf.shape[0])
    if n < 1 or scores.shape != (n, m + 1):
        raise ValueError(f"{name} raw_scores must be [n_machines,n_tasks+1]")
    _finite(scores, f"{name} raw_scores")
    return scores


@torch.no_grad()
def _soft_update(target, actor, tau):
    source_parameters, target_parameters = dict(actor.named_parameters()), dict(target.named_parameters())
    source_buffers, target_buffers = dict(actor.named_buffers()), dict(target.named_buffers())
    if source_parameters.keys() != target_parameters.keys() or source_buffers.keys() != target_buffers.keys():
        raise ValueError("online and target state structures differ")
    for name, source in source_parameters.items():
        destination = target_parameters[name]
        if source.shape != destination.shape:
            raise ValueError(f"online and target parameter shapes differ: {name}")
        destination.lerp_(source.to(destination), tau)
    for name, source in source_buffers.items():
        destination = target_buffers[name]
        if source.shape != destination.shape:
            raise ValueError(f"online and target buffer shapes differ: {name}")
        if destination.is_floating_point() or destination.is_complex():
            destination.lerp_(source.to(destination), tau)
        else:
            destination.copy_(source)


def pretrain_update(actor: nn.Module, target: nn.Module, opt: torch.optim.Optimizer,
                    transitions: Sequence[Any], config: PretrainConfig | None = None,
                    generator: torch.Generator | None = None) -> dict:
    """Apply one replay-batch update and then one Polyak target update.

    Each transition provides ``obs, cols, local_reward, next_obs, done`` and
    may contain scalar global ``reward`` plus episode/epoch metadata. Only the
    explicit per-machine local reward enters DDQN. ``done`` means the native
    finite-horizon terminal, not a wall-time collector interruption. An empty
    next candidate pool still bootstraps that next observation's null scores.

    Aux reconstruction uses current gf; next-gf prediction only uses a real
    nonterminal next native-epoch observation. A terminal next observation is
    retained for reward/audit but has no next begin_epoch global state, so
    terminal auxiliary learning includes reconstruction only. Targets detach.
    ``config.lr`` is the recommended construction value; the supplied optimizer
    owns its actual learning rates, which this update never silently changes.
    Actors exposing ``pretraining_scores`` use that raw individual-value API
    for current scores and both next-state networks, bypassing Actor-BERT.
    """
    config = PretrainConfig() if config is None else config
    if not isinstance(config, PretrainConfig):
        raise TypeError("config must be PretrainConfig")
    transitions = list(transitions)
    if not transitions:
        raise ValueError("pretraining requires a nonempty replay batch")
    actor_parameters, target_parameters = list(actor.parameters()), list(target.parameters())
    if not actor_parameters:
        raise ValueError("online actor has no parameters")
    if {id(p) for p in actor_parameters} & {id(p) for p in target_parameters}:
        raise ValueError("online and target networks must not share parameters")
    actor_ids, target_ids = {id(p) for p in actor_parameters}, {id(p) for p in target_parameters}
    optimized_parameters = []
    for group in opt.param_groups:
        for parameter in group["params"]:
            if id(parameter) not in actor_ids or id(parameter) in target_ids:
                raise ValueError("optimizer may only contain online actor parameters")
            optimized_parameters.append(parameter)
    if not optimized_parameters:
        raise ValueError("optimizer has no online actor parameters")
    # Validate structure before the optimizer can mutate either network.
    for key, target_value in target.state_dict().items():
        if key not in actor.state_dict() or actor.state_dict()[key].shape != target_value.shape:
            raise ValueError("online and target state structures differ")
    if actor.state_dict().keys() != target.state_dict().keys():
        raise ValueError("online and target state structures differ")

    modes = [(module, module.training) for model in (actor, target) for module in model.modules()]
    # A subset optimizer must not inherit stale gradients on other actor paths.
    actor.zero_grad(set_to_none=True)
    td_losses, aux_losses, reconstruction_losses, prediction_losses = [], [], [], []
    absolute_errors, selected_q, targets = [], [], []
    empty_transitions, bootstrap_transitions, prediction_transitions = 0, 0, 0
    try:
        # Dropout/layer behavior is deterministic, while online autograd remains on.
        actor.eval()
        target.eval()
        for transition in transitions:
            obs = transition.obs
            next_obs = transition.next_obs
            done = transition.done
            if not isinstance(done, (bool, np.bool_)):
                raise ValueError("transition done must be bool")
            if not done and next_obs is None:
                raise ValueError("a nonterminal epoch needs its next native-epoch observation")
            local_reward = getattr(transition, "local_reward", None)
            if local_reward is None:
                raise ValueError("Phase1 requires explicit per-machine local_reward; scalar reward is not a substitute")
            q = _scores(actor, obs, "current")
            n, m1 = q.shape
            m = m1 - 1
            feasible = _feasible(obs, n, m, q.device)
            columns = _cols(transition.cols, n, m, device=q.device, feasible=feasible)
            reward = torch.as_tensor(local_reward, device=q.device, dtype=q.dtype).detach()
            if reward.shape != (n,):
                raise ValueError("local_reward must have one value per machine")
            _finite(reward, "local_reward")
            q_selected = q.gather(1, columns[:, None]).squeeze(1)
            with torch.no_grad():
                y = reward.clone()
                if not done:
                    q_next_online = _scores(actor, next_obs, "next online")
                    q_next_target = _scores(target, next_obs, "next target")
                    if q_next_online.shape != q_next_target.shape or q_next_online.shape[0] != n:
                        raise ValueError("next online/target shape or machine identity count differs")
                    next_feasible = _feasible(next_obs, n, q_next_online.shape[1] - 1, q_next_online.device)
                    legal = torch.cat((next_feasible, torch.ones((n, 1), dtype=torch.bool,
                                                                device=q_next_online.device)), dim=1)
                    # Manuscript individual DDQN: row choices may compete for a task.
                    next_columns = q_next_online.masked_fill(~legal, -torch.inf).argmax(dim=1)
                    continuation = q_next_target.gather(1, next_columns[:, None]).squeeze(1)
                    y.add_(continuation.to(y), alpha=config.gamma)
                    bootstrap_transitions += 1
            td_losses.append(F.mse_loss(q_selected, y))
            absolute_errors.append((q_selected.detach() - y).abs().mean())
            selected_q.append(q_selected.detach().mean())
            targets.append(y.mean())
            empty_transitions += int(m == 0)
            if config.aux_weight:
                has_next_global = not done and next_obs is not None
                next_gf = next_obs.gf if has_next_global else obs.gf
                auxiliary = actor.auxiliary_global_loss(
                    obs.gf.detach(), next_gf.detach(), generator=generator,
                    mask_fraction=config.mask_fraction)
                reconstruction = auxiliary.reconstruction_loss
                prediction = auxiliary.prediction_loss if has_next_global else reconstruction * 0.
                for value in (reconstruction, prediction):
                    if value.ndim != 0:
                        raise ValueError("global auxiliary losses must be scalar")
                    _finite(value, "global auxiliary loss")
                reconstruction_losses.append(reconstruction)
                prediction_losses.append(prediction)
                aux_losses.append(reconstruction + prediction)
                prediction_transitions += int(has_next_global)

        td_loss = torch.stack(td_losses).mean()
        aux_loss = torch.stack(aux_losses).mean() if aux_losses else td_loss * 0.
        loss = td_loss + config.aux_weight * aux_loss
        _finite(loss, "Phase1 loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            optimized_parameters, config.grad_clip, error_if_nonfinite=True)
        opt.step()
        _soft_update(target, actor, config.tau)
        return dict(
            loss=float(loss.detach()), td_loss=float(td_loss.detach()),
            aux_loss=float(aux_loss.detach()),
            reconstruction_loss=float(torch.stack(reconstruction_losses).mean().detach()) if reconstruction_losses else 0.,
            prediction_loss=float(torch.stack(prediction_losses).mean().detach()) if prediction_losses else 0.,
            td_abs=float(torch.stack(absolute_errors).mean()),
            q_mean=float(torch.stack(selected_q).mean()),
            target_mean=float(torch.stack(targets).mean()),
            gradient_norm_before_clip=float(grad_norm), transitions=len(transitions),
            empty_transitions=empty_transitions, bootstrap_transitions=bootstrap_transitions,
            prediction_transitions=prediction_transitions,
            target_rule="individual feasible row online argmax / target evaluation; null always legal",
            reward="explicit per-machine Phase1 proxy; distinct from Phase2 global cost",
        )
    finally:
        # Preserve mixed module modes too, rather than calling train() recursively.
        for module, training in modes:
            module.training = training
