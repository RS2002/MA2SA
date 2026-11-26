"""Atomic local checkpoints containing tensors and ordinary Python containers.

No pickle fallback or custom-object allowlisting is used. Model, optimizer,
replay, RNG and provenance states must remain compatible with weights_only=True.
"""
from collections import OrderedDict
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch


RUN_SCHEMA = 'ma2sa_cloud_run_v1'
RNG_SCHEMA = 'ma2sa_cloud_rng_v1'
_PCG_TYPES = (np.random.PCG64, np.random.PCG64DXSM)


def sha(path):
    """SHA256 of file bytes, read in bounded chunks."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_manifest(package_dir=None):
    """Sorted package-relative .py file hashes, recursively excluding pycache."""
    root = Path(package_dir) if package_dir is not None else Path(__file__).parent
    if not root.is_dir():
        raise ValueError('source manifest requires a package directory')
    paths = sorted(path for path in root.rglob('*.py')
                   if path.is_file() and '__pycache__' not in path.relative_to(root).parts)
    return {path.relative_to(root).as_posix(): sha(path) for path in paths}


def _safe_payload(value, stack=None, location='payload'):
    """Reject custom pickle objects before serializing an otherwise safe tree.

    OrderedDict is needed for state_dict, including its ordinary _metadata.
    No numpy objects are necessary: PCG states are Python integer dictionaries.
    Tensor-only data buffers use torch tensors instead of numpy arrays.
    """
    kind = type(value)
    if value is None or kind in (str, bytes, bool, int, float):
        return
    if kind is torch.Tensor:
        if vars(value):
            raise ValueError(f'{location} Tensor has unsupported custom attributes')
        return
    if kind not in (dict, OrderedDict, list, tuple):
        raise ValueError(f'{location} contains unsupported checkpoint type {kind.__name__}')
    stack = set() if stack is None else stack
    identity = id(value)
    if identity in stack:
        raise ValueError(f'{location} contains a recursive container')
    stack.add(identity)
    try:
        if kind in (dict, OrderedDict):
            for key, item in value.items():
                if type(key) not in (str, bytes, bool, int, float, tuple):
                    raise ValueError(f'{location} contains an unsupported dictionary key')
                _safe_payload(key, stack, location + '.key')
                _safe_payload(item, stack, location + '[value]')
            if kind is OrderedDict:
                attributes = vars(value)
                if set(attributes) - {'_metadata'}:
                    raise ValueError(f'{location} OrderedDict has unsupported custom attributes')
                if '_metadata' in attributes:
                    _safe_payload(attributes['_metadata'], stack, location + '._metadata')
        else:
            for item in value:
                _safe_payload(item, stack, location + '[]')
    finally:
        stack.remove(identity)


def _atomic_write(path, writer, *, binary):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        mode = 'w+b' if binary else 'w+'
        kwargs = {} if binary else {'encoding': 'utf-8', 'newline': '\n'}
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent,
                prefix='.' + path.name + '.', suffix='.tmp', delete=False, **kwargs) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory replacement is atomic for readers and preserves the
        # previous complete file if serialization/flush fails before this point.
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def atomic_save(payload, path):
    """Atomically save a weights_only-compatible payload, preserving old files."""
    _safe_payload(payload)
    _atomic_write(path, lambda stream: torch.save(payload, stream), binary=True)


def write_json(value, path):
    """Strict UTF-8 JSON; reject NaN/Infinity before changing the destination."""
    rendered = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    _atomic_write(path, lambda stream: stream.write(rendered), binary=False)


def read_checkpoint(path, expected_schema=RUN_SCHEMA):
    """Load on CPU with weights_only=True and validate the run schema."""
    if not isinstance(expected_schema, str) or not expected_schema:
        raise ValueError('expected_schema must be a nonempty string')
    payload = torch.load(Path(path), map_location='cpu', weights_only=True)
    _safe_payload(payload)
    if type(payload) is not dict or payload.get('schema') != expected_schema:
        raise ValueError('checkpoint schema does not match the expected run schema')
    return payload


def _validate_generators(rng, generator):
    if not isinstance(rng, np.random.Generator) or type(rng.bit_generator) not in _PCG_TYPES:
        raise ValueError('an explicit NumPy PCG64 or PCG64DXSM Generator is required')
    if not isinstance(generator, torch.Generator):
        raise ValueError('an explicit torch.Generator is required')


def capture_rng(rng, generator):
    """Capture CPU PyTorch global RNG, explicit PCG and explicit torch RNG."""
    _validate_generators(rng, generator)
    return dict(schema=RNG_SCHEMA,
                torch_global=torch.get_rng_state().detach().cpu().clone(),
                numpy=copy.deepcopy(rng.bit_generator.state),
                torch_generator=generator.get_state().detach().cpu().clone(),
                torch_generator_device=str(generator.device))


def _rng_bytes(value, name):
    if type(value) is not torch.Tensor or value.dtype != torch.uint8 or value.ndim != 1 or value.device.type != 'cpu':
        raise ValueError(f'{name} must be a one-dimensional CPU uint8 tensor')
    return value.detach().clone()


def _validate_pcg_state(state, family):
    """Native older NumPy setters wrap negative integers; reject them first."""
    expected = {'bit_generator', 'state', 'has_uint32', 'uinteger'}
    if type(state) is not dict or set(state) != expected or state['bit_generator'] != family:
        raise ValueError('invalid NumPy PCG state schema or bit-generator family')
    inner = state['state']
    if type(inner) is not dict or set(inner) != {'state', 'inc'}:
        raise ValueError('invalid NumPy PCG internal state')
    for name in ('state', 'inc'):
        if type(inner[name]) is not int or not 0 <= inner[name] < (1 << 128):
            raise ValueError('PCG state and increment must be unsigned 128-bit integers')
    if not inner['inc'] % 2:
        raise ValueError('PCG increment must be odd')
    if type(state['has_uint32']) is not int or state['has_uint32'] not in (0, 1):
        raise ValueError('PCG has_uint32 must be zero or one')
    if type(state['uinteger']) is not int or not 0 <= state['uinteger'] < (1 << 32):
        raise ValueError('PCG uinteger must be an unsigned 32-bit integer')


def restore_rng(state, rng, generator):
    """Validate every incoming state before restoring any live random generator.

    Temporary generators exercise native state parsers first. Invalid schema,
    RNG family/device, state dtype/length or contents leave all live RNGs alone.
    """
    _validate_generators(rng, generator)
    expected = {'schema', 'torch_global', 'numpy', 'torch_generator', 'torch_generator_device'}
    if type(state) is not dict or set(state) != expected or state.get('schema') != RNG_SCHEMA:
        raise ValueError('invalid RNG state schema')
    if state['torch_generator_device'] != str(generator.device):
        raise ValueError('explicit torch generator device differs from the saved state')
    global_state = _rng_bytes(state['torch_global'], 'torch_global')
    explicit_state = _rng_bytes(state['torch_generator'], 'torch_generator')
    _validate_pcg_state(state['numpy'], type(rng.bit_generator).__name__)
    numpy_state = copy.deepcopy(state['numpy'])
    try:
        torch.Generator(device='cpu').set_state(global_state)
        torch.Generator(device=generator.device).set_state(explicit_state)
        trial_numpy = type(rng.bit_generator)()
        trial_numpy.state = numpy_state
    except (TypeError, ValueError, RuntimeError, OverflowError, KeyError) as error:
        raise ValueError('malformed random-generator state') from error
    previous = capture_rng(rng, generator)
    try:
        torch.set_rng_state(global_state)
        rng.bit_generator.state = numpy_state
        generator.set_state(explicit_state)
    except BaseException:
        # Unexpected commit-time errors still preserve the caller's prior RNGs.
        torch.set_rng_state(previous['torch_global'])
        rng.bit_generator.state = previous['numpy']
        generator.set_state(previous['torch_generator'])
        raise


__all__ = ['atomic_save', 'write_json', 'sha', 'source_manifest',
           'capture_rng', 'restore_rng', 'read_checkpoint']
