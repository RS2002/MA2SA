"""Explicit, audited Phase1 import across source revisions.

This is a new-run initializer, not a relaxed resume or same-source fork.
The parent is validated in an isolated candidate, its RNG is restored before
fresh critic construction, and saved children retain the current source hash.
"""
from collections.abc import Mapping
import copy
from dataclasses import asdict, fields
import math
from pathlib import Path, PurePosixPath

import torch

from .checkpoint import read_checkpoint, sha, source_manifest
from .replay import ReplayBuffer
from .run import Experiment, RunConfig, completed_updates, update_epochs
from .networks import TwinCritic
from .trainer import CentralConfig, CentralTrainer


_PHASE2_BUDGET_FIELDS = frozenset({
    'phase2_episodes', 'phase2_updates_per_episode', 'exploration_std',
    'exploration_std_end', 'max_wall_seconds'})
_NEW_CENTRAL_DEFAULTS = {'critic_shared_lr_scale': 1.0}
_ROUND5_ACTOR_FIELDS = frozenset({
    'd', 'heads', 'layers', 'k', 'global_layers', 'critic_layers', 'qk_mode', 'bert_init'})


def _equal(left, right):
    """Exact container types and tensor bits, including signed zero."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return (left.dtype == right.dtype and left.shape == right.shape
                and torch.equal(left.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
                                right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_equal(x, y) for x, y in zip(left, right))
    return left == right


def _sources(value):
    if not isinstance(value, Mapping) or not value:
        raise ValueError('expected_parent_sources must be a nonempty source manifest')
    result = dict(value)
    for name, digest in result.items():
        if (not isinstance(name, str) or not name.endswith('.py')
                or PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts
                or not isinstance(digest, str) or len(digest) != 64
                or any(c not in '0123456789abcdef' for c in digest)):
            raise ValueError('invalid expected parent source manifest')
    return result


def _new_experiment(experiment):
    if not isinstance(experiment, Experiment):
        raise TypeError('experiment must be an Experiment')
    if (experiment.phase1_completed or experiment.phase2_completed or experiment.phase1_updates
            or experiment.central is not None or len(experiment.replay) or experiment.history
            or experiment.evaluations or experiment.fork_provenance is not None
            or experiment.session_started is not None or experiment.elapsed_seconds != 0.
            or experiment.phase1_optimizer.state):
        raise ValueError('Phase1 import requires a new, unstarted Experiment')
    if experiment.out.exists() and any(experiment.out.iterdir()):
        raise FileExistsError('Phase1 import requires an empty output directory')


def _actor_config(parent, current, permitted):
    if isinstance(permitted, (str, bytes)):
        raise ValueError('permitted_actor_config_changes must contain named new fields')
    try:
        names = tuple(permitted)
    except TypeError as error:
        raise ValueError('invalid permitted actor fields') from error
    if (any(not isinstance(name, str) for name in names) or len(set(names)) != len(names)
            or not set(names) <= set(current) or set(names) & _ROUND5_ACTOR_FIELDS):
        raise ValueError('invalid permitted actor_config fields; only new fields may be added')
    if type(parent) is not dict or set(parent) - set(current):
        raise ValueError('parent actor_config contains unexpected fields')
    if not _ROUND5_ACTOR_FIELDS <= set(parent):
        raise ValueError('parent actor_config lacks original Round5 fields')
    missing = set(current) - set(parent)
    if not missing <= set(names):
        raise ValueError('parent actor_config lacks unpermitted fields')
    # Existing fields, including architecture and QK semantics, never change.
    for name in parent:
        if not _equal(parent[name], current[name]):
            raise ValueError(f'parent actor_config {name} differs')
    return ({name: dict(parent_missing=True, child_value=current[name]) for name in sorted(missing)}, names)


def _parent_central(raw):
    if type(raw) is not dict:
        raise ValueError('invalid parent central_config')
    names = {field.name for field in fields(CentralConfig)}
    missing = names - set(raw)
    if set(raw) - names or not missing <= set(_NEW_CENTRAL_DEFAULTS):
        raise ValueError('parent central_config fields differ')
    additions = {name: _NEW_CENTRAL_DEFAULTS[name] for name in missing}
    config = CentralConfig(**{**raw, **additions})
    config.validate()
    return config, additions


def _finite(value, name, *, nonnegative=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (nonnegative and value < 0)):
        raise ValueError(f'invalid parent {name}')


def _history(state, config, n_epochs):
    history = state['history']
    if type(history) is not list or len(history) != config.phase1_episodes:
        raise ValueError('parent Phase1 history episode count differs')
    step = 0
    schedule = sorted(update_epochs(n_epochs, config.phase1_updates_per_episode, config.batch_size))
    for index, entry in enumerate(history):
        if (type(entry) is not dict or entry.get('stage') != 'phase1'
                or type(entry.get('episode')) is not int or entry['episode'] != index + 1):
            raise ValueError('invalid parent Phase1 history episode')
        _finite(entry.get('seconds'), 'episode seconds', nonnegative=True)
        epsilon = config.epsilon_start + index / max(config.phase1_episodes - 1, 1) * (config.epsilon_end - config.epsilon_start)
        if not _equal(entry.get('epsilon'), epsilon):
            raise ValueError('parent Phase1 history epsilon differs')
        updates = entry.get('updates')
        epochs = [epoch for epoch in schedule if index * n_epochs + epoch + 1 >= config.batch_size]
        if type(updates) is not list or len(updates) != len(epochs):
            raise ValueError('parent Phase1 history update schedule differs')
        for update, epoch in zip(updates, epochs):
            step += 1
            if (type(update) is not dict or type(update.get('step')) is not int
                    or update['step'] != step or type(update.get('epoch')) is not int
                    or update['epoch'] != epoch):
                raise ValueError('parent Phase1 history update identity differs')
            for name in ('loss', 'td_loss', 'aux_loss', 'gradient_norm_before_clip'):
                _finite(update.get(name), name, nonnegative=True)
        rollout = entry.get('rollout')
        if type(rollout) is not dict or rollout.get('n_epochs') != n_epochs:
            raise ValueError('parent Phase1 history rollout differs')
    if step != state['phase1_updates']:
        raise ValueError('parent Phase1 history update count differs')
    evaluations = state['evaluations']
    if type(evaluations) is not dict or not {'trained_phase1', 'phase2_zero_update'} <= set(evaluations):
        raise ValueError('parent lacks completed Phase1 evaluation records')
    split_names = {'train'} if config.evaluation_scope == 'train_only' else {'train', 'val'}
    for name in ('trained_phase1', 'phase2_zero_update'):
        if type(evaluations[name]) is not dict or set(evaluations[name]) != split_names:
            raise ValueError('parent evaluation scope differs')


def _adam_metadata(optimizer, state, completed):
    reference = optimizer.state_dict()
    if type(state) is not dict or not _equal(state.get('param_groups'), reference['param_groups']):
        raise ValueError('parent Phase1 Adam settings or types differ')
    if type(state.get('state')) is not dict:
        raise ValueError('invalid parent Phase1 Adam state')
    for index, moments in state['state'].items():
        if type(index) is not int or type(moments) is not dict:
            raise ValueError('invalid parent Phase1 Adam parameter identity')
        step = moments.get('step')
        if (type(step) is not torch.Tensor or step.dtype != torch.float32 or step.shape != torch.Size([])
                or not torch.isfinite(step) or not 0 <= float(step) <= completed
                or not float(step).is_integer()):
            raise ValueError('invalid parent Phase1 Adam step metadata')


def import_phase1(experiment, parent_path, expected_parent_sources,
                  permitted_actor_config_changes=(), *, expected_parent_sha256=None):
    """Import intact completed Phase1 into a NEW run with fresh central state.

    Sources must match the caller's complete trusted parent manifest. Optional
    ``expected_parent_sha256`` additionally pins the checkpoint bytes. Actor
    permissions name newly introduced fields missing from the old config;
    existing field changes, unknown fields and tensor conversions are rejected.
    Old central configs may only gain the documented shared-LR default of1.

    Parent target, Adam, replay, counters/history, provenance and RNG are all
    validated. The replay is then discarded as in the normal stage transfer.
    No evaluation or training is performed. Returns the initialized experiment.
    """
    _new_experiment(experiment)
    expected_sources = _sources(expected_parent_sources)
    parent_path = Path(parent_path).resolve()
    parent_digest = sha(parent_path)
    if expected_parent_sha256 is not None and parent_digest != expected_parent_sha256:
        raise ValueError('parent checkpoint SHA256 differs from pinned bytes')
    state = read_checkpoint(parent_path)
    if sha(parent_path) != parent_digest:
        raise ValueError('parent checkpoint changed while being read')
    if set(state) != set(experiment.state_dict()):
        raise ValueError('parent checkpoint fields differ from the run schema')
    if not _equal(state['source_hashes'], expected_sources):
        raise ValueError('parent source_hashes differ from expected_parent_sources')
    child_sources = source_manifest()
    if not _equal(experiment.sources, child_sources):
        raise ValueError('new Experiment source manifest is stale')
    if type(state['config']) is not dict or set(state['config']) != set(asdict(experiment.config)):
        raise ValueError('parent RunConfig fields differ')
    parent_config = RunConfig(**state['config'])
    for name, value in asdict(experiment.config).items():
        if name not in _PHASE2_BUDGET_FIELDS and not _equal(state['config'][name], value):
            raise ValueError(f'Phase1 import {name} differs from parent')
    if (state['central'] is not None or type(state['phase2_completed']) is not int
            or state['phase2_completed'] != 0 or type(state['phase1_completed']) is not int
            or state['phase1_completed'] != parent_config.phase1_episodes):
        raise ValueError('import requires completed Phase1 without central training')
    if not _equal(state['pretrain_config'], asdict(experiment.pretrain_config)):
        raise ValueError('parent pretrain_config differs')
    if not _equal(state['provenance'], experiment.provenance):
        raise ValueError('parent data provenance differs')
    actor_changes, permitted_names = _actor_config(state['actor_config'], asdict(experiment.actor_config),
                                                  permitted_actor_config_changes)
    parent_central, central_additions = _parent_central(state['central_config'])
    n_epochs = experiment.train.make_env().n_epochs
    if (type(state['phase1_updates']) is not int or state['phase1_updates'] != completed_updates(
            n_epochs, parent_config.phase1_updates_per_episode, parent_config.batch_size,
            parent_config.phase1_episodes)):
        raise ValueError('parent Phase1 update count differs')
    _history(state, parent_config, n_epochs)
    live_torch = torch.get_rng_state().clone()
    try:
        candidate = Experiment(experiment.out, parent_config, experiment.train, experiment.val,
            experiment.actor_config, experiment.pretrain_config, parent_central)
        _adam_metadata(candidate.phase1_optimizer, state['phase1_optimizer'], state['phase1_updates'])
        normalized = copy.deepcopy(state)
        normalized['actor_config'] = asdict(experiment.actor_config)
        normalized['central_config'] = asdict(parent_central)
        # Strict restore still checks the ORIGINAL, independently verified
        # parent manifest. The saved child later records its real new sources.
        candidate.sources = copy.deepcopy(expected_sources)
        candidate._restore(normalized)
        if not _equal(candidate.actor.state_dict(), state['actor']):
            raise ValueError('actor import did not preserve tensor bytes')
        if not _equal(candidate.phase1_target.state_dict(), state['phase1_target']):
            raise ValueError('Phase1 target import did not preserve tensor bytes')
        if not _equal(candidate.phase1_optimizer.state_dict(), state['phase1_optimizer']):
            raise ValueError('Phase1 Adam import did not preserve state')
        candidate.config = experiment.config
        candidate.central_config = copy.deepcopy(experiment.central_config)
        candidate.central = CentralTrainer(candidate.actor, TwinCritic(candidate.actor_config), candidate.central_config)
        candidate.replay = ReplayBuffer(experiment.config.replay_capacity)
        candidate.sources = copy.deepcopy(child_sources)
        candidate.elapsed_seconds = 0.
        candidate.session_started = None
        candidate.fork_provenance = dict(
            schema='ma2sa_cloud_explicit_cross_source_phase1_import_v1',
            parent_checkpoint=str(parent_path), parent_checkpoint_sha256=parent_digest,
            parent_source_hashes=copy.deepcopy(state['source_hashes']),
            child_source_hashes=copy.deepcopy(child_sources),
            parent_config=copy.deepcopy(state['config']), parent_actor_config=copy.deepcopy(state['actor_config']),
            parent_pretrain_config=copy.deepcopy(state['pretrain_config']),
            parent_central_config=copy.deepcopy(state['central_config']),
            parent_data_provenance=copy.deepcopy(state['provenance']),
            parent_elapsed_seconds=state['elapsed_seconds'],
            permitted_actor_config_changes=sorted(permitted_names),
            actor_config_additions=actor_changes, parent_central_default_additions=central_additions,
            actor_tensor_bytes_preserved=True, phase1_target_tensor_bytes_preserved=True,
            phase1_optimizer_state_preserved=True, parent_fork_provenance=copy.deepcopy(state['fork_provenance']),
            phase1_rng='restored before normal fresh TwinCritic/CentralTrainer construction',
            phase2_replay='parent replay strictly validated, then replaced by empty replay')
        if source_manifest() != child_sources or sha(parent_path) != parent_digest:
            raise ValueError('source or parent bytes changed during initialization')
        _new_experiment(experiment)
    except BaseException:
        torch.set_rng_state(live_torch)
        raise
    experiment.__dict__.update(candidate.__dict__)
    experiment._prepare_output()
    experiment.save()
    return experiment


__all__ = ['import_phase1']
