"""Paper-aligned TD3-inspired CENTRAL learning for discrete matchings.

The actor uses the paper's truncated full-potential surrogate, not DPG and
not an exact Gibbs policy gradient. Perturb-and-MAP is a behavior rule, not
exact Gibbs sampling. Critics use replay; actor updates use a fresh action
at the latest online state, without replaying old matching actions as on-policy.
Shared actor representations also receive critic gradients, as documented.
"""
from dataclasses import asdict, dataclass
import copy
import math
import numbers

import numpy as np
import torch
import torch.nn.functional as F

from .actions import full_action_score, solve_action


@dataclass
class CentralConfig:
    actor_lr: float = 1e-4
    critic_lr: float = 1e-4
    critic_shared_lr_scale: float = 1.0
    gamma: float = 1.0
    tau: float = .005
    policy_delay: int = 2
    target_noise: float = .1
    target_noise_clip: float = .2
    inverse_temperature: float = 1.0
    actor_baseline: float = 0.0
    grad_clip: float = 1.0
    actor_estimator: str = 'truncated'

    def validate(self):
        if isinstance(self.policy_delay, (bool,np.bool_)) or not isinstance(self.policy_delay,numbers.Integral):
            raise ValueError('policy_delay must be a positive integer')
        for name,value in asdict(self).items():
            if name == 'actor_estimator':
                continue
            if (isinstance(value,(bool,np.bool_)) or not isinstance(value,numbers.Real)
                    or not math.isfinite(float(value))):
                raise ValueError(f'{name} must be a finite real number')
        if min(self.actor_lr,self.critic_lr,self.inverse_temperature,self.grad_clip) <= 0:
            raise ValueError('positive learning rates, temperature and gradient cap required')
        if self.critic_shared_lr_scale < 0:
            raise ValueError('critic shared learning-rate scale must be nonnegative')
        if not 0<=self.gamma<=1 or not 0<self.tau<=1 or self.policy_delay<1:
            raise ValueError('invalid discount, Polyak rate or update delay')
        if self.target_noise<0 or self.target_noise_clip<0:
            raise ValueError('noise scales must be nonnegative')
        if self.actor_estimator not in ('truncated', 'gaussian_score'):
            raise ValueError('actor_estimator must be truncated or gaussian_score')
        if self.actor_estimator == 'gaussian_score' and self.target_noise_clip != 0:
            raise ValueError('The Gaussian score estimator requires unclipped target noise')


@torch.no_grad()
def polyak_update(target, online, tau):
    if isinstance(tau,(bool,np.bool_)) or not isinstance(tau,numbers.Real) or not math.isfinite(tau) or not 0<tau<=1:
        raise ValueError('Polyak rate must lie in (0,1]')
    ts,os=target.state_dict(),online.state_dict()
    if ts.keys()!=os.keys():
        raise ValueError('target and online networks differ')
    if any(value.shape!=os[name].shape or value.dtype!=os[name].dtype for name,value in ts.items()):
        raise ValueError('target and online tensor layouts differ')
    for name,value in ts.items():
        other=os[name]
        if value.is_floating_point():
            value.mul_(1-tau).add_(other,alpha=tau)
        else:
            value.copy_(other)


class CentralTrainer:
    """Actor/independent twin critics plus frozen target copies.

    Two Adam optimizers have separate moments for shared representation
    parameters: the critic objective and actor objective both train them.
    Delayed updates refer to the actor OBJECTIVE and targets; shared encoding
    updates can alter the policy between those actor steps. No claim of a
    wholly frozen behavior policy during intervening critic steps is made.
    """
    def __init__(self,actor,critics,config=None):
        self.actor,self.critics=actor,critics
        if config is not None and not isinstance(config,CentralConfig):
            raise TypeError('config must be CentralConfig')
        self.config=copy.deepcopy(config) if config is not None else CentralConfig()
        self.config.validate()
        # Accepted NumPy real/integer scalars must not introduce arbitrary
        # pickle globals into an otherwise weights_only-compatible checkpoint.
        for name,value in asdict(self.config).items():
            if name == 'actor_estimator':
                continue
            setattr(self.config,name,int(value) if name=='policy_delay' else float(value))
        self.actor.eval()
        self.critics.eval()
        self.target_actor=copy.deepcopy(actor).eval().requires_grad_(False)
        self.target_critics=copy.deepcopy(critics).eval().requires_grad_(False)
        # QK output heads are unused by the matched-token critic.
        self.shared=[p for name,p in actor.named_parameters()
                     if not name.startswith(('f.','h.')) and name!='null_bias']
        self.critic_parameters=(list(critics.parameters())+self.shared
                                 if self.config.critic_shared_lr_scale > 0
                                 else list(critics.parameters()))
        self.actor_optimizer=torch.optim.Adam(actor.parameters(),lr=self.config.actor_lr)
        # A positive multiplier controls critic-induced policy drift without
        # freezing shared actor representations. Scale 1 retains the original
        # one-group optimizer layout and exact behavior for existing callers.
        critic_groups=(self.critic_parameters if self.config.critic_shared_lr_scale==1.0 else
            [{'params':list(critics.parameters()),'lr':self.config.critic_lr},
             *([{'params':self.shared,'lr':self.config.critic_lr*self.config.critic_shared_lr_scale}]
                if self.config.critic_shared_lr_scale > 0 else [])])
        self.critic_optimizer=torch.optim.Adam(critic_groups,lr=self.config.critic_lr)
        self.critic_steps=0
        self.actor_steps=0
        self.target_updates=0

    @torch.no_grad()
    def td_targets(self,transitions,rng):
        ys=[]
        self.target_actor.eval()
        self.target_critics.eval()
        for tr in transitions:
            value=float(tr.reward)
            if not tr.done:
                output=self.target_actor(tr.next_obs)
                action=solve_action(tr.next_obs,
                    output.log_potentials*self.config.inverse_temperature,
                    noise_std=self.config.target_noise,rng=rng,
                    noise_clip=(None if self.config.actor_estimator == 'gaussian_score'
                                else self.config.target_noise_clip))
                q1,q2=self.target_critics(output,action.cols)
                value+=self.config.gamma*float(torch.minimum(q1,q2))
            ys.append(value)
        targets=torch.tensor(ys,dtype=torch.float32)
        if not torch.isfinite(targets).all():
            raise FloatingPointError('nonfinite TD target')
        return targets

    def critic_update(self,transitions,rng):
        if not transitions:
            raise ValueError('nonempty critic batch required')
        self.actor.eval()
        self.critics.eval()
        targets=self.td_targets(transitions,rng)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        errors,q1s,q2s=[],[],[]
        # Backprop per transition to bound memory for variable-length inputs.
        for index,tr in enumerate(transitions):
            output=(self.actor(tr.obs) if self.config.critic_shared_lr_scale > 0
                    else self.actor(tr.obs).detach())
            q1,q2=self.critics(output,tr.cols)
            target=targets[index].to(q1.device)
            loss=F.mse_loss(q1,target)+F.mse_loss(q2,target)
            (loss/len(transitions)).backward()
            errors.append(float(loss.detach()))
            q1s.append(float(q1.detach()))
            q2s.append(float(q2.detach()))
        norm=torch.nn.utils.clip_grad_norm_(self.critic_parameters,self.config.grad_clip,error_if_nonfinite=True)
        self.critic_optimizer.step()
        self.critic_steps+=1
        return dict(critic_loss=float(np.mean(errors)),critic_gradient_norm=float(norm),
                    q1_mean=float(np.mean(q1s)),q2_mean=float(np.mean(q2s)),
                    target_mean=float(targets.mean()),critic_steps=self.critic_steps)

    def actor_update(self,online_obs,rng,exploration_std):
        """Fresh CURRENT actor output/action, after the preceding critic step.

        Q1 and constant B are detached weights. Every machine's selected
        potential, including null, contributes. No task-minus-pad rewrite,
        within-rollout advantage fit/normalization, or advantage clipping.
        """
        self.actor.eval()
        self.critics.eval()
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.actor_optimizer.zero_grad(set_to_none=True)
        output=self.actor(online_obs)
        mean = output.log_potentials * self.config.inverse_temperature
        action=solve_action(online_obs,
            mean.detach(), noise_std=exploration_std, rng=rng,
            noise_clip=None if self.config.actor_estimator == 'gaussian_score' else None)
        with torch.no_grad():
            q1,_=self.critics(output.detach(),action.cols)
            advantage=q1-float(self.config.actor_baseline)
        if self.config.actor_estimator == 'gaussian_score':
            if action.noise is None or action.score_mask is None:
                raise AssertionError('Gaussian action did not preserve its noise and mask')
            # Action.noise stores the actual Gaussian perturbation
            # delta~N(0,sigma^2), so the normal score is delta/sigma^2.
            score = (action.noise.detach().to(mean.device)
                     * mean * action.score_mask.to(mean.device, dtype=mean.dtype)).sum() / (exploration_std ** 2)
            loss = -advantage * score
        else:
            score=full_action_score(output.log_potentials,action.cols)
            loss=-advantage*self.config.inverse_temperature*score
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite actor surrogate')
        loss.backward()
        if any(p.grad is not None for p in self.critics.parameters()):
            raise AssertionError('actor surrogate leaked gradient into critics')
        norm=torch.nn.utils.clip_grad_norm_(self.actor.parameters(),self.config.grad_clip,error_if_nonfinite=True)
        self.actor_optimizer.step()
        self.actor_steps+=1
        polyak_update(self.target_actor,self.actor,self.config.tau)
        polyak_update(self.target_critics,self.critics,self.config.tau)
        self.target_updates+=1
        return dict(actor_loss=float(loss.detach()),actor_gradient_norm=float(norm),
                    actor_advantage=float(advantage),full_matching_score=float(score.detach()),
                    actor_estimator=self.config.actor_estimator,
                    actor_score_sigma=float(exploration_std),
                    actor_steps=self.actor_steps,target_updates=self.target_updates)

    def step(self,transitions,online_obs,rng,exploration_std):
        stats=self.critic_update(transitions,rng)
        stats['actor_updated']=self.critic_steps%self.config.policy_delay==0
        if stats['actor_updated']:
            stats.update(self.actor_update(online_obs,rng,exploration_std))
        return stats

    def state_dict(self):
        return dict(schema='ma2sa_cloud_central_trainer_v1',config=asdict(self.config),actor=self.actor.state_dict(),
            critics=self.critics.state_dict(),target_actor=self.target_actor.state_dict(),
            target_critics=self.target_critics.state_dict(),
            actor_optimizer=self.actor_optimizer.state_dict(),critic_optimizer=self.critic_optimizer.state_dict(),
            critic_steps=self.critic_steps,actor_steps=self.actor_steps,target_updates=self.target_updates)

    def load_state_dict(self,state):
        expected={'schema','config','actor','critics','target_actor','target_critics',
                  'actor_optimizer','critic_optimizer','critic_steps','actor_steps','target_updates'}
        if not isinstance(state,dict) or set(state)!=expected or state.get('schema')!='ma2sa_cloud_central_trainer_v1':
            raise ValueError('invalid central trainer state schema')
        try:
            restored_config=CentralConfig(**state['config'])
            restored_config.validate()
        except (TypeError,ValueError) as error:
            raise ValueError('invalid restored training configuration') from error
        if state['config']!=asdict(self.config):
            raise ValueError('training configuration mismatch on restore')
        counters={}
        for name in ['critic_steps','actor_steps','target_updates']:
            value=state[name]
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,numbers.Integral) or value<0:
                raise ValueError('training counters must be nonnegative integers')
            counters[name]=int(value)
        if counters['actor_steps']!=counters['critic_steps']//self.config.policy_delay or counters['target_updates']!=counters['actor_steps']:
            raise ValueError('inconsistent training counters')
        # Validate EVERYTHING on isolated copies before touching live models or
        # optimizer moments. A corrupt restore must not partially alter a run.
        candidate=CentralTrainer(copy.deepcopy(self.actor),copy.deepcopy(self.critics),self.config)
        for name in ['actor','critics','target_actor','target_critics']:
            reference=getattr(candidate,name).state_dict()
            raw=state[name]
            if not isinstance(raw,dict) or raw.keys()!=reference.keys():
                raise ValueError(f'{name} checkpoint tensor keys differ')
            for key,value in raw.items():
                if (not isinstance(value,torch.Tensor) or value.shape!=reference[key].shape
                        or value.dtype!=reference[key].dtype
                        or (value.is_floating_point() and not torch.isfinite(value).all())):
                    raise ValueError(f'invalid {name} checkpoint tensor: {key}')
            getattr(candidate,name).load_state_dict(raw,strict=True)
        for name in ['actor_optimizer','critic_optimizer']:
            optimizer=getattr(candidate,name)
            incoming=state[name]
            # The optimizer settings are part of the fixed algorithm, not an
            # unrecorded schedule hidden in its serialized parameter groups.
            groups=optimizer.state_dict()['param_groups']
            if not isinstance(incoming,dict) or set(incoming)!={'state','param_groups'}:
                raise ValueError(f'invalid {name} schema')
            if not isinstance(incoming['param_groups'],list) or len(groups)!=len(incoming['param_groups']):
                raise ValueError(f'{name} parameter groups differ')
            for expected_group,raw_group in zip(groups,incoming['param_groups']):
                if not isinstance(raw_group,dict) or raw_group!=expected_group:
                    raise ValueError(f'{name} settings or parameter identities differ')
            if not isinstance(incoming['state'],dict):
                raise ValueError(f'{name} moment storage must be a dictionary')
            parameter_map={index:parameter
                for group,raw_group in zip(optimizer.param_groups,incoming['param_groups'])
                for parameter,index in zip(group['params'],raw_group['params'])}
            if not set(incoming['state']).issubset(parameter_map):
                raise ValueError(f'{name} moment parameter identities differ')
            for index,moments in incoming['state'].items():
                if not isinstance(moments,dict) or set(moments)!={'step','exp_avg','exp_avg_sq'}:
                    raise ValueError(f'{name} invalid raw Adam moment schema')
                for key in ['exp_avg','exp_avg_sq']:
                    value=moments[key]
                    if not isinstance(value,torch.Tensor) or value.dtype!=parameter_map[index].dtype:
                        raise ValueError(f'{name} Adam moment dtype differs')
            optimizer.load_state_dict(incoming)
            for parameter,moments in optimizer.state.items():
                if not isinstance(parameter,torch.Tensor) or set(moments)!={'step','exp_avg','exp_avg_sq'}:
                    raise ValueError(f'{name} invalid Adam moment schema')
                for key in ['exp_avg','exp_avg_sq']:
                    value=moments[key]
                    if not isinstance(value,torch.Tensor) or value.shape!=parameter.shape or not torch.isfinite(value).all():
                        raise ValueError(f'{name} invalid Adam {key}')
                    if key=='exp_avg_sq' and torch.any(value<0):
                        raise ValueError(f'{name} Adam second moment must be nonnegative')
                step=moments['step']
                if not isinstance(step,torch.Tensor) or step.numel()!=1 or not torch.isfinite(step).all() or float(step)<0 or not float(step).is_integer():
                    raise ValueError(f'{name} invalid Adam step')
        for name in ['actor','critics','target_actor','target_critics']:
            getattr(self,name).load_state_dict(state[name],strict=True)
        self.actor_optimizer.load_state_dict(state['actor_optimizer'])
        self.critic_optimizer.load_state_dict(state['critic_optimizer'])
        for name,value in counters.items():
            setattr(self,name,value)
        for net in [self.target_actor,self.target_critics]:
            net.eval().requires_grad_(False)
