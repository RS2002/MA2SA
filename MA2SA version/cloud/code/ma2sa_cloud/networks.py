"""Cloud instance of the manuscript's input, Actor-BERT and twin critics.

Cloud has no route sequence or spatial image. A machine's currently running
jobs form its observed release sequence; tasks use static features only. The
four global summary tokens use a nonspatial self-attention encoder. No future
global information is a policy input: next_gf is an auxiliary training target.

The matching layer, rather than this module, enforces feasibility. Potentials
are exactly log_softmax(raw_scores), without the fixed training temperature b.
"""
from dataclasses import dataclass, fields
import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass(frozen=True)
class ActorConfig:
    d: int = 32
    heads: int = 4
    layers: int = 2
    k: int = 16
    global_layers: int = 1
    critic_layers: int = 1
    qk_mode: str = 'positive_l2'
    bert_init: str = 'standard'
    critic_context: str = 'matched_only'

    def __post_init__(self):
        for name in ('d', 'heads', 'layers', 'k', 'global_layers', 'critic_layers'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.d % self.heads:
            raise ValueError('d must be divisible by heads')
        if not isinstance(self.qk_mode, str) or self.qk_mode not in ('positive_l2', 'signed_l2', 'scaled_dot'):
            raise ValueError('qk_mode must be positive_l2, signed_l2, or scaled_dot')
        if not isinstance(self.bert_init, str) or self.bert_init not in ('standard', 'identity'):
            raise ValueError('bert_init must be standard or identity')
        if not isinstance(self.critic_context, str) or self.critic_context not in ('matched_only', 'global_residual'):
            raise ValueError('critic_context must be matched_only or global_residual')


@dataclass
class ActorOutput:
    raw_scores: Tensor               # [n,m+1], last column is null
    log_potentials: Tensor           # log_softmax(raw_scores), without b
    tokens: Tensor                   # [1,T,d], Actor-BERT output
    input_tokens: Tensor             # [1,T,d], before Actor-BERT
    machine_tokens: Tensor           # [n,d], slice of tokens
    task_tokens: Tensor              # [m+1,d], real tasks then null
    global_embeddings: Tensor        # [4,d], global encoder before Actor-BERT

    def detach(self):
        """Stop every actor path when fitting action critics on shared features."""
        return type(self)(**{field.name: getattr(self, field.name).detach()
                             for field in fields(self)})


@dataclass
class GlobalAuxiliaryLoss:
    loss: Tensor
    reconstruction_loss: Tensor
    prediction_loss: Tensor
    reconstruction: Tensor           # [4,12]
    prediction: Tensor               # [4,12]
    mask: Tensor                     # boolean [4,12]
    masked_gf: Tensor                # Gaussian replacements at masked entries


def _encoder(config, layers):
    # All entity order information comes from observed features, not positions.
    layer = nn.TransformerEncoderLayer(
        d_model=config.d, nhead=config.heads, dim_feedforward=4 * config.d,
        dropout=0., activation='gelu', batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, num_layers=layers,
                                 enable_nested_tensor=False)


def _mlp(input_size, output_size):
    return nn.Sequential(nn.Linear(input_size, 2 * output_size), nn.GELU(),
                         nn.Linear(2 * output_size, output_size))


def normalized_softplus(logits):
    """Unit-norm Softplus keys, retaining direction under extreme negatives.

    The usual expression is used unchanged in its well-scaled range. If its
    norm reaches normalize's epsilon, compute the equivalent direction in log
    space: log(softplus(x)) ~= x for x<-20. The approximation error there is
    below float32 precision and avoids all-zero keys after exp underflow.
    """
    positive = F.softplus(logits)
    ordinary = F.normalize(positive, p=2, dim=-1)
    log_positive = torch.where(logits < -20, logits,
                               torch.log(F.softplus(logits.clamp_min(-20))))
    scaled = torch.exp(log_positive - log_positive.amax(dim=-1, keepdim=True))
    stable = F.normalize(scaled, p=2, dim=-1)
    return torch.where(positive.norm(p=2, dim=-1, keepdim=True) > 1e-12,
                       ordinary, stable)


def qk_scores(queries, key_logits, mode='positive_l2'):
    """Shared Phase 1/2 QK scores; L2 variants normalize only the keys.

    ``positive_l2`` preserves the original positive Softplus direction.
    ``signed_l2`` permits signed key directions, while ``scaled_dot`` uses
    unrestricted key logits with the standard square-root dimension scale.
    """
    if mode == 'positive_l2':
        keys = normalized_softplus(key_logits)
    elif mode == 'signed_l2':
        keys = F.normalize(key_logits, p=2, dim=-1, eps=1e-12)
    elif mode == 'scaled_dot':
        return (queries @ key_logits.transpose(0, 1)) / math.sqrt(key_logits.shape[-1])
    else:
        raise ValueError('unknown QK mode')
    return queries @ keys.transpose(0, 1)


class AdaptiveReweighting(nn.Module):
    """Manuscript ARL: y=x*Omega(x), with Omega given by an MLP."""
    def __init__(self, d):
        super().__init__()
        self.weights = _mlp(d, d)

    def forward(self, x):
        return x * self.weights(x)


class MachineEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.static_input_norm = nn.LayerNorm(15)
        self.static = _mlp(15, d)
        hidden = (d + 1) // 2
        self.running = nn.LSTM(3, hidden, batch_first=True, bidirectional=True)
        self.running_projection = nn.Linear(2 * hidden, d)
        self.combine = nn.Linear(2 * d, d)
        self.norm = nn.LayerNorm(d)
        self.arl = AdaptiveReweighting(d)

    def forward(self, mf, running, lengths):
        n = mf.shape[0]
        # Zero-length machines have no synthetic job and no padded-job influence.
        sequence = mf.new_zeros((n, self.running_projection.in_features))
        nonempty = torch.nonzero(lengths > 0, as_tuple=False).flatten()
        if nonempty.numel():
            packed = pack_padded_sequence(
                running.index_select(0, nonempty),
                lengths.index_select(0, nonempty).detach().cpu(),
                batch_first=True, enforce_sorted=False)
            _, (hidden, _) = self.running(packed)
            # Last forward/backward states of the one-layer bidirectional LSTM.
            encoded = torch.cat((hidden[-2], hidden[-1]), dim=-1)
            sequence = sequence.index_copy(0, nonempty, encoded)
        sequence = self.running_projection(sequence)
        mixed = self.combine(torch.cat((self.static(self.static_input_norm(mf)), sequence), dim=-1))
        return self.arl(self.norm(mixed))


class TaskEncoder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.static_input_norm = nn.LayerNorm(7)
        self.static = _mlp(7, d)
        self.norm = nn.LayerNorm(d)
        self.arl = AdaptiveReweighting(d)

    def forward(self, tf):
        return self.arl(self.norm(self.static(self.static_input_norm(tf))))


class ActorBERT(nn.Module):
    """Typed entity encoders followed by a position-free Actor-BERT.

    Token order is [w_cls, machines, o_cls, tasks, null, four globals].
    Observation is duck typed to avoid coupling the model to replay storage.
    Both numpy arrays and tensors are accepted, with tensors retaining autograd.
    """
    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else ActorConfig()
        if not isinstance(self.config, ActorConfig):
            raise TypeError('config must be ActorConfig')
        c = self.config
        self.machine_encoder = MachineEncoder(c.d)
        self.task_encoder = TaskEncoder(c.d)
        self.global_projection = nn.Linear(12, c.d)
        # Four heterogeneous summary types, not positions on a spatial grid.
        self.global_type_embedding = nn.Parameter(torch.empty(4, c.d))
        nn.init.normal_(self.global_type_embedding, mean=0., std=.02)
        self.global_encoder = _encoder(c, c.global_layers)
        self.reconstruction_head = _mlp(c.d, 12)
        self.prediction_head = _mlp(c.d, 12)
        self.w_cls = nn.Parameter(torch.empty(1, 1, c.d))
        self.o_cls = nn.Parameter(torch.empty(1, 1, c.d))
        self.o_pad = nn.Parameter(torch.empty(1, 1, c.d))
        for token in (self.w_cls, self.o_cls, self.o_pad):
            nn.init.normal_(token, mean=0., std=.02)
        self.bert = _encoder(c, c.layers)
        if c.bert_init == 'identity':
            # Pre-LN residual layers are initially exact identities when the
            # two branch output projections vanish. Their gradients remain
            # available to learn cross-entity/global interactions in Phase 2.
            for layer in self.bert.layers:
                for projection in (layer.self_attn.out_proj, layer.linear2):
                    nn.init.zeros_(projection.weight)
                    nn.init.zeros_(projection.bias)
        self.f = nn.Linear(c.d, c.k)
        self.h = nn.Linear(c.d, c.k)

    def _float_tensor(self, value):
        parameter = self.w_cls
        return torch.as_tensor(value, device=parameter.device, dtype=parameter.dtype)

    def _global_tensor(self, gf):
        gf = self._float_tensor(gf)
        if gf.shape != (4, 12) or not torch.isfinite(gf).all():
            raise ValueError('gf must be finite [4,12]')
        return gf

    def encode_global(self, gf):
        """Encode current (possibly masked) nonspatial summaries, [4,12]->[4,d]."""
        gf = self._global_tensor(gf)
        inputs = self.global_projection(gf) + self.global_type_embedding
        return self.global_encoder(inputs.unsqueeze(0))[0]

    def auxiliary_global_loss(self, gf, next_gf, *, generator=None, mask_fraction=.15):
        """Masked-current reconstruction plus next-global prediction, both MSE.

        Sample exactly round(48*mask_fraction) elements without replacement,
        at least one when the fraction is positive. Replace them by N(0,1).
        The two full-target mean squared errors match the manuscript's dense
        continuous recovery/prediction objectives. Targets are detached. A CPU
        or device torch.Generator makes masking and noise reproducible.
        """
        if not 0 <= mask_fraction <= 1:
            raise ValueError('mask_fraction must lie in [0,1]')
        gf, next_gf = self._global_tensor(gf), self._global_tensor(next_gf)
        draw_device = torch.device('cpu') if generator is None else torch.device(generator.device)
        count = round(gf.numel() * float(mask_fraction))
        if mask_fraction > 0:
            count = max(count, 1)
        mask = torch.zeros(gf.numel(), dtype=torch.bool, device=draw_device)
        order = torch.randperm(gf.numel(), generator=generator, device=draw_device)
        mask[order[:count]] = True
        mask = mask.reshape(gf.shape).to(gf.device)
        noise = torch.randn(gf.shape, generator=generator, device=draw_device,
                            dtype=gf.dtype).to(gf.device)
        masked = torch.where(mask, noise, gf)
        embedding = self.encode_global(masked)
        reconstruction = self.reconstruction_head(embedding)
        prediction = self.prediction_head(embedding)
        reconstruction_loss = F.mse_loss(reconstruction, gf.detach())
        prediction_loss = F.mse_loss(prediction, next_gf.detach())
        return GlobalAuxiliaryLoss(reconstruction_loss + prediction_loss,
            reconstruction_loss, prediction_loss, reconstruction, prediction, mask, masked)

    def _observation(self, obs):
        mf, tf, running = (self._float_tensor(getattr(obs, key)) for key in ('mf', 'tf', 'running'))
        gf = self._global_tensor(obs.gf)
        if mf.ndim != 2 or mf.shape[1] != 15:
            raise ValueError('mf must be [n,15]')
        if tf.ndim != 2 or tf.shape[1] != 7:
            raise ValueError('tf must be [m,7]')
        n, m = len(mf), len(tf)
        if running.ndim != 3 or running.shape[0] != n or running.shape[2] != 3:
            raise ValueError('running must be [n,Lmax,3]')
        raw_lengths = torch.as_tensor(obs.running_lengths, device=mf.device)
        if raw_lengths.shape != (n,) or (raw_lengths.numel() and
                (raw_lengths.dtype == torch.bool or raw_lengths.is_floating_point() or raw_lengths.is_complex())):
            raise ValueError('running_lengths must be integer [n]')
        lengths = raw_lengths.to(torch.long)
        if torch.any(lengths < 0) or torch.any(lengths > running.shape[1]):
            raise ValueError('running_lengths must lie in [0,Lmax]')
        if torch.as_tensor(obs.feasible).shape != (n, m):
            raise ValueError('feasible must be [n,m]')
        if len(obs.candidates) != m:
            raise ValueError('one candidate identity per task feature required')
        if not all(bool(torch.isfinite(x).all()) for x in (mf, tf, running)):
            raise ValueError('observation features must be finite')
        return mf, tf, gf, running, lengths

    def forward(self, obs: Any):
        mf, tf, gf, running, lengths = self._observation(obs)
        n, m = len(mf), len(tf)
        machines = self.machine_encoder(mf, running, lengths)
        tasks = self.task_encoder(tf)
        globals_ = self.encode_global(gf)
        inputs = torch.cat((self.w_cls, machines[None], self.o_cls,
                            tasks[None], self.o_pad, globals_[None]), dim=1)
        tokens = self.bert(inputs)
        machine_tokens = tokens[0, 1:1+n]
        task_tokens = tokens[0, n+2:n+3+m]
        raw_scores = qk_scores(self.f(machine_tokens), self.h(task_tokens),
                               self.config.qk_mode)
        return ActorOutput(raw_scores, F.log_softmax(raw_scores, dim=-1), tokens,
                           inputs, machine_tokens, task_tokens, globals_)

    def pretraining_scores(self, obs: Any):
        """Phase 1 individual DDQN: InputEncoder + shared QK, without Actor-BERT.

        Global information is trained through the separate auxiliary objective.
        Using forward(obs).raw_scores here would centralize the Phase 1 model
        and train the relational Actor-BERT instead of the stated curriculum.
        """
        mf, tf, _, running, lengths = self._observation(obs)
        machines = self.machine_encoder(mf, running, lengths)
        tasks = torch.cat((self.task_encoder(tf), self.o_pad[0]), dim=0)
        return qk_scores(self.f(machines), self.h(tasks), self.config.qk_mode)


class _ZeroContextLinear(nn.Linear):
    """Linear projection whose construction consumes no random draws.

    nn.Linear creates weight with torch.empty; overriding reset_parameters
    avoids its usual random initialization. The context branch is zero at
    initialization, preserving all legacy outputs and downstream RNG state.
    """
    def reset_parameters(self):
        nn.init.zeros_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class MatchingCritic(nn.Module):
    """One independent critic over residual matched entity pairs, including null."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.pair_projection = nn.Linear(2 * config.d, config.d)
        self.bert = _encoder(config, config.critic_layers)
        self.attention = nn.Linear(config.d, config.k)
        self.head = nn.Linear(config.d * config.k, 1)
        if config.critic_context == 'global_residual':
            self.context_projection = _ZeroContextLinear(4 * config.d, config.d, bias=False)

    def forward(self, output, cols):
        n, action_columns = output.raw_scores.shape
        if output.tokens.shape != output.input_tokens.shape or output.tokens.shape != (1, n + action_columns + 6, self.config.d):
            raise ValueError('invalid ActorOutput token layout')
        raw_cols = torch.as_tensor(cols, device=output.tokens.device)
        if raw_cols.shape != (n,) or (raw_cols.numel() and
                (raw_cols.dtype == torch.bool or raw_cols.is_floating_point() or raw_cols.is_complex())):
            raise ValueError('cols must be integer [n]')
        cols = raw_cols.to(torch.long)
        if torch.any(cols < 0) or torch.any(cols >= action_columns):
            raise ValueError('action column outside real tasks plus null')
        real = cols[cols < action_columns - 1]
        if real.numel() != torch.unique(real).numel():
            raise ValueError('a real task cannot be matched twice; null may repeat')
        residual = output.tokens[0] + output.input_tokens[0]
        machines = residual[1:1+n]
        tasks = residual[n+2:n+2+action_columns]
        cls_pair = torch.cat((residual[0], residual[n+1]), dim=-1)[None]
        pairs = torch.cat((cls_pair, torch.cat((machines, tasks[cols]), dim=-1)), dim=0)
        projected = self.pair_projection(pairs)
        if self.config.critic_context == 'global_residual':
            if output.global_embeddings.shape != (4, self.config.d):
                raise ValueError('global_embeddings must be [4,d]')
            context = self.context_projection(output.global_embeddings.reshape(-1))
            # Context enters before attention so that it can interact with
            # the selected action, rather than only shifting every Q equally.
            projected = torch.cat((projected[:1] + context[None], projected[1:]), dim=0)
        encoded = self.bert(projected[None])[0]
        # Softmax over sequence length, separately for each attention channel.
        weights = F.softmax(self.attention(encoded), dim=0)
        pooled = (weights.transpose(0, 1) @ encoded).reshape(-1)
        return self.head(pooled).squeeze(-1)


class TwinCritic(nn.Module):
    """Separate parameters throughout both critics; Actor encodings are shared."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else ActorConfig()
        if not isinstance(self.config, ActorConfig):
            raise TypeError('config must be ActorConfig')
        self.q1 = MatchingCritic(self.config)
        self.q2 = MatchingCritic(self.config)

    def forward(self, actor_output, cols):
        # Caller chooses whether to detach shared actor features before this call.
        return self.q1(actor_output, cols), self.q2(actor_output, cols)
