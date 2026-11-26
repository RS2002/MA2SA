"""CPU two-stage Cloud runner. Resume is exact at completed episode boundaries.

No validation-selected checkpoints or test rollouts. All native epochs enter
replay; a bounded, predeclared set of epochs receives optimizer updates.
"""
import argparse
import copy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from .actions import Action, eps_q_action, solve_action
from .baselines import restricted_rule
from .checkpoint import atomic_save, capture_rng, read_checkpoint, restore_rng, sha, source_manifest, write_json
from .collector import collect_episode
from .data import load_frozen_split
from .networks import ActorBERT, ActorConfig, TwinCritic
from .pretrain import PretrainConfig, pretrain_update
from .replay import ReplayBuffer
from .trainer import CentralConfig, CentralTrainer


@dataclass(frozen=True)
class RunConfig:
    seed: int = 0
    phase1_episodes: int = 3
    phase2_episodes: int = 2
    phase1_updates_per_episode: int = 16
    phase2_updates_per_episode: int = 32
    batch_size: int = 4
    replay_capacity: int = 512
    max_tasks: int = 1000
    epsilon_start: float = .5
    epsilon_end: float = .1
    exploration_std: float = .1
    exploration_std_end: float = .05
    actor_estimator: str = 'truncated'
    max_wall_seconds: float = 1200.
    evaluation_scope: str = 'train_val'

    def __post_init__(self):
        if self.evaluation_scope not in ('train_only','train_val'):
            raise ValueError('evaluation_scope must be train_only or train_val')
        for name in ('seed','phase1_episodes','phase2_episodes','phase1_updates_per_episode',
                     'phase2_updates_per_episode','batch_size','replay_capacity','max_tasks'):
            v=getattr(self,name)
            if isinstance(v,bool) or not isinstance(v,int) or v < (0 if name=='seed' else 1):
                raise ValueError(f'invalid integer {name}')
        if self.replay_capacity<self.batch_size:
            raise ValueError('replay capacity must cover batch')
        if not 0<=self.epsilon_end<=self.epsilon_start<=1:
            raise ValueError('invalid epsilon range')
        if (not math.isfinite(self.exploration_std) or not math.isfinite(self.exploration_std_end)
                or not 0<=self.exploration_std_end<=self.exploration_std):
            raise ValueError('invalid exploration standard deviation')
        if self.actor_estimator not in ('truncated', 'gaussian_score'):
            raise ValueError('actor_estimator must be truncated or gaussian_score')
        if self.actor_estimator == 'gaussian_score' and self.exploration_std_end != self.exploration_std:
            raise ValueError('Method A uses one fixed sigma throughout the run')
        if not math.isfinite(self.max_wall_seconds) or self.max_wall_seconds<=0:
            raise ValueError('positive wall budget required')


def clean_json(value):
    """Undefined assigned-only diagnostics become null; primary cost is checked."""
    if isinstance(value,torch.Tensor):
        return clean_json(value.detach().cpu().tolist())
    if isinstance(value,dict):
        return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value,np.integer):
        return int(value)
    return value


def update_epochs(n_epochs, requested, batch_size):
    """Evenly spread updates, leaving terminal bookkeeping out of acting steps."""
    if n_epochs<2:
        return set()
    first=min(max(batch_size-1,0),n_epochs-2)
    count=min(requested,n_epochs-1-first)
    return set(np.linspace(first,n_epochs-2,count,dtype=int).tolist())


def completed_updates(n_epochs,requested,batch_size,episodes):
    """Count actual scheduled updates, including replay warmup across episodes.

    Replay capacity is always >= batch_size. Each stage starts empty, so its
    sample availability at an epoch is determined by native transitions seen.
    """
    schedule=update_epochs(n_epochs,requested,batch_size)
    return sum(ep*n_epochs+epoch+1>=batch_size for ep in range(episodes) for epoch in schedule)


def _result(result):
    cost=result.metrics['mean_wait_over_duration_incl_pending']
    if not math.isfinite(cost) or not math.isclose(result.reward_sum,-cost,abs_tol=1e-8):
        raise AssertionError('rollout reward and endpoint objective differ')
    return clean_json(dict(metrics=result.metrics,reward_sum=result.reward_sum,
        n_epochs=result.n_epochs,local_reward_sum=result.local_reward_sum))


def _restore_model(model,state):
    reference=model.state_dict()
    if not isinstance(state,dict) or state.keys()!=reference.keys():
        raise ValueError('model checkpoint fields differ')
    for name,value in state.items():
        if (not isinstance(value,torch.Tensor) or value.shape!=reference[name].shape
                or value.dtype!=reference[name].dtype or not torch.isfinite(value).all()):
            raise ValueError('invalid model checkpoint tensor')
    model.load_state_dict(state,strict=True)


def _restore_adam(optimizer,state):
    expected=optimizer.state_dict()
    if (not isinstance(state,dict) or set(state)!={'state','param_groups'}
            or state['param_groups']!=expected['param_groups'] or not isinstance(state['state'],dict)):
        raise ValueError('Phase1 Adam settings or fields differ')
    parameters={index:p for group,raw in zip(optimizer.param_groups,state['param_groups'])
        for p,index in zip(group['params'],raw['params'])}
    if not set(state['state']).issubset(parameters):
        raise ValueError('Phase1 Adam parameter identities differ')
    for index,moments in state['state'].items():
        if not isinstance(moments,dict) or set(moments)!={'step','exp_avg','exp_avg_sq'}:
            raise ValueError('Phase1 Adam moments differ')
        for name in ['exp_avg','exp_avg_sq']:
            value=moments[name]
            if (not isinstance(value,torch.Tensor) or value.shape!=parameters[index].shape
                    or value.dtype!=parameters[index].dtype or not torch.isfinite(value).all()
                    or (name=='exp_avg_sq' and (value<0).any())):
                raise ValueError('invalid Phase1 Adam moment')
        step=moments['step']
        if (not isinstance(step,torch.Tensor) or step.numel()!=1 or not torch.isfinite(step).all()
                or float(step)<0 or not float(step).is_integer()):
            raise ValueError('invalid Phase1 Adam step')
    optimizer.load_state_dict(state)


@torch.no_grad()
def evaluate(actor,split,mode,max_tasks=1000):
    actor.eval()
    env=split.make_env()
    def policy(obs):
        if mode=='spt_best_fit':
            pairs=tuple(restricted_rule(env,mode,obs.candidates))
            columns=torch.full((obs.n_machines,),obs.n_tasks,dtype=torch.long)
            positions={j:k for k,j in enumerate(obs.candidates)}
            for j,i in pairs:
                columns[i]=positions[j]
            return Action(columns,pairs,0.,0.)
        if mode=='phase1':
            return solve_action(obs,actor.pretraining_scores(obs))
        if mode=='phase2':
            return solve_action(obs,actor(obs).log_potentials)
        raise ValueError('unknown evaluation mode')
    return _result(collect_episode(env,policy,max_tasks=max_tasks))


class Experiment:
    """An episode-boundary checkpoint contains optimizers, replay and all RNGs."""
    SCHEMA='ma2sa_cloud_run_v1'

    def __init__(self,out,config,train,val,actor_config=None,pretrain_config=None,central_config=None):
        self.out=Path(out)
        self.config=config
        self.train,self.val=train,val
        self.actor_config=actor_config or ActorConfig()
        self.pretrain_config=pretrain_config or PretrainConfig()
        self.central_config=central_config or CentralConfig()
        torch.set_num_threads(1)
        torch.manual_seed(config.seed)
        self.rng=np.random.default_rng(config.seed+101)
        self.generator=torch.Generator().manual_seed(config.seed+202)
        self.actor=ActorBERT(self.actor_config).eval()
        self.phase1_target=copy.deepcopy(self.actor).eval().requires_grad_(False)
        self.phase1_optimizer=torch.optim.Adam(self.actor.parameters(),lr=self.pretrain_config.lr)
        self.replay=ReplayBuffer(config.replay_capacity)
        self.central=None
        self.phase1_completed=0
        self.phase2_completed=0
        self.phase1_updates=0
        self.history=[]
        self.evaluations={}
        self.elapsed_seconds=0.
        self.session_started=None
        self.sources=source_manifest()
        if config.evaluation_scope=='train_val' and val is None:
            raise ValueError('train_val evaluation requires a validation split')
        self.provenance=dict(train=train.metadata)
        if config.evaluation_scope=='train_val':
            self.provenance['val']=val.metadata
        self.fork_provenance=None

    def evaluation_splits(self):
        """Training-only development never dereferences the validation object."""
        return [('train',self.train)] if self.config.evaluation_scope=='train_only' else [('train',self.train),('val',self.val)]

    def state_dict(self):
        return dict(schema=self.SCHEMA,config=asdict(self.config),actor_config=asdict(self.actor_config),
            pretrain_config=asdict(self.pretrain_config),central_config=asdict(self.central_config),
            actor=self.actor.state_dict(),phase1_target=self.phase1_target.state_dict(),
            phase1_optimizer=self.phase1_optimizer.state_dict(),
            central=None if self.central is None else self.central.state_dict(),
            replay=self.replay.state_dict(),rng=capture_rng(self.rng,self.generator),
            phase1_completed=self.phase1_completed,phase2_completed=self.phase2_completed,
            phase1_updates=self.phase1_updates,history=self.history,evaluations=self.evaluations,
            source_hashes=self.sources,provenance=self.provenance,elapsed_seconds=self.elapsed(),
            fork_provenance=self.fork_provenance)

    def elapsed(self):
        return self.elapsed_seconds+(0. if self.session_started is None else time.monotonic()-self.session_started)

    def load(self,path):
        state=read_checkpoint(path)
        live_torch=torch.get_rng_state().clone()
        try:
            candidate=Experiment(self.out,self.config,self.train,self.val,self.actor_config,
                self.pretrain_config,self.central_config)
            candidate._restore(state)
        except BaseException:
            torch.set_rng_state(live_torch)
            raise
        self.__dict__.update(candidate.__dict__)

    def _restore(self,state):
        state_config = dict(state['config'])
        state_config.setdefault('actor_estimator', 'truncated')
        state_actor_config = dict(state['actor_config'])
        state_actor_config.setdefault('critic_context', 'matched_only')
        for key,expected in [('config',asdict(self.config)),('actor_config',asdict(self.actor_config)),
            ('pretrain_config',asdict(self.pretrain_config)),('central_config',asdict(self.central_config)),
            ('source_hashes',self.sources),('provenance',self.provenance)]:
            actual = (state_config if key == 'config' else
                      state_actor_config if key == 'actor_config' else state[key])
            if actual!=expected:
                raise ValueError(f'checkpoint {key} differs from current run')
        p1,p2=state['phase1_completed'],state['phase2_completed']
        for name in ['phase1_completed','phase2_completed','phase1_updates']:
            if isinstance(state[name],bool) or not isinstance(state[name],int) or state[name]<0:
                raise ValueError('invalid integer checkpoint counter')
        if not (0<=p1<=self.config.phase1_episodes and 0<=p2<=self.config.phase2_episodes):
            raise ValueError('invalid completed episode counters')
        if ((state['central'] is not None and p1!=self.config.phase1_episodes)
                or (p2 and state['central'] is None)):
            raise ValueError('Phase2 cannot precede completed Phase1')
        expected_p1=completed_updates(self.train.make_env().n_epochs,
            self.config.phase1_updates_per_episode,self.config.batch_size,p1)
        if state['phase1_updates']!=expected_p1:
            raise ValueError('Phase1 update count differs from locked schedule')
        elapsed=state['elapsed_seconds']
        if isinstance(elapsed,bool) or not isinstance(elapsed,(float,int)) or not math.isfinite(elapsed) or elapsed<0:
            raise ValueError('invalid elapsed wall time')
        _restore_model(self.actor,state['actor'])
        _restore_model(self.phase1_target,state['phase1_target'])
        _restore_adam(self.phase1_optimizer,state['phase1_optimizer'])
        if state['central'] is not None:
            self.central=CentralTrainer(self.actor,TwinCritic(self.actor_config),self.central_config)
            self.central.load_state_dict(state['central'])
            expected_c=completed_updates(self.train.make_env().n_epochs,
                self.config.phase2_updates_per_episode,self.config.batch_size,p2)
            if self.central.critic_steps!=expected_c:
                raise ValueError('Phase2 update count differs from locked schedule')
        self.replay.load_state_dict(state['replay'])
        restore_rng(state['rng'],self.rng,self.generator)
        self.phase1_completed,self.phase2_completed=p1,p2
        self.phase1_updates=int(state['phase1_updates'])
        self.history=state['history']
        self.evaluations=state['evaluations']
        self.fork_provenance=state.get('fork_provenance')
        self.elapsed_seconds=float(elapsed)
        self.session_started=time.monotonic()

    def save(self,name='last.pt'):
        atomic_save(self.state_dict(),self.out/name)
        status=('completed' if 'phase2_last' in self.evaluations else
                'phase1_completed' if self.central is None and 'phase2_zero_update' in self.evaluations else 'running')
        write_json(dict(status=status,
            phase1_completed=self.phase1_completed,phase2_completed=self.phase2_completed,
            phase1_updates=self.phase1_updates,
            critic_steps=0 if self.central is None else self.central.critic_steps,
            actor_steps=0 if self.central is None else self.central.actor_steps,
            elapsed_seconds=self.elapsed()),self.out/'progress.json')
        write_json(clean_json(self.history),self.out/'history.json')
        write_json(clean_json(self.evaluations),self.out/'evaluations.json')

    def start(self,resume=False):
        if resume:
            self.load(self.out/'last.pt')
            return
        self._prepare_output()
        self.evaluations['initial_phase1']={s:evaluate(self.actor,sp,'phase1',self.config.max_tasks)
            for s,sp in self.evaluation_splits()}
        self.evaluations['spt_best_fit']={s:evaluate(self.actor,sp,'spt_best_fit',self.config.max_tasks)
            for s,sp in self.evaluation_splits()}
        self.save()

    def _prepare_output(self):
        if self.out.exists() and any(self.out.iterdir()):
            raise FileExistsError('new run requires an empty output directory')
        self.out.mkdir(parents=True,exist_ok=True)
        self.session_started=time.monotonic()
        snap=self.out/'source_snapshot'/'ma2sa_cloud'
        snap.mkdir(parents=True)
        for relative in self.sources:
            target=snap/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(Path(__file__).parent/relative,target)
        write_json(dict(schema=self.SCHEMA,config=asdict(self.config),actor_config=asdict(self.actor_config),
            pretrain_config=asdict(self.pretrain_config),central_config=asdict(self.central_config),
            provenance=self.provenance,source_hashes=self.sources,
            fork_provenance=self.fork_provenance,evaluation_scope=self.config.evaluation_scope,
            scope=('training-only development; validation not evaluated; no test' if self.config.evaluation_scope=='train_only'
                   else 'bounded development; reused train/val; no test; no convergence or superiority claim'),
            updates='every epoch collected; fixed uniformly-spaced optimizer epochs; fresh current actor actions',
            checkpoint='last completed episode; no validation selection'),self.out/'protocol.json')

    def fork_phase1(self,path):
        """Branch an intact completed same-source Phase1 into fresh Phase2.

        Phase1 settings, actor architecture, preprocessing/data, evaluation
        scope and source bytes must match. Central hyperparameters and Phase2
        episodes/update/exploration budgets may differ. This is an explicit
        fork, not a relaxed resume. The original Phase1 replay is validated but
        replaced by an empty Phase2 replay. Branch elapsed time starts at zero.
        """
        if self.out.exists() and any(self.out.iterdir()):
            raise FileExistsError('Phase1 fork requires an empty output directory')
        state=read_checkpoint(path)
        original_source_hashes = copy.deepcopy(state.get('source_hashes'))
        parent_config_dict = dict(state['config'])
        parent_config_dict.setdefault('actor_estimator', 'truncated')
        parent_actor_config = dict(state['actor_config'])
        parent_actor_config.setdefault('critic_context', 'matched_only')
        parent_central_config = dict(state['central_config'])
        parent_central_config.setdefault('critic_shared_lr_scale', 1.0)
        parent_central_config.setdefault('actor_estimator', 'truncated')
        # This is an explicit compatibility import for the sealed Round 6
        # parent. It records original hashes below and does not relax normal
        # resume validation.
        legacy_state = copy.deepcopy(state)
        legacy_state['config'] = parent_config_dict
        legacy_state['actor_config'] = parent_actor_config
        legacy_state['central_config'] = parent_central_config
        legacy_state['source_hashes'] = self.sources
        parent_config=RunConfig(**parent_config_dict)
        allowed={'phase2_episodes','phase2_updates_per_episode','exploration_std',
                 'exploration_std_end','max_wall_seconds','actor_estimator'}
        for key,value in asdict(self.config).items():
            parent_value = parent_config_dict.get(key, RunConfig.__dataclass_fields__[key].default)
            if key not in allowed and parent_value!=value:
                raise ValueError(f'Phase1 fork {key} differs from parent')
        if (state['central'] is not None or state['phase2_completed']!=0
                or state['phase1_completed']!=parent_config.phase1_episodes):
            raise ValueError('fork requires completed Phase1 without any central training')
        if not {'trained_phase1','phase2_zero_update'}<=set(state['evaluations']):
            raise ValueError('fork requires saved completed Phase1 and zero-update actor evaluations')
        live_torch=torch.get_rng_state().clone()
        try:
            parent_central=CentralConfig(**parent_central_config)
            parent_central.validate()
            candidate=Experiment(self.out,parent_config,self.train,self.val,self.actor_config,
                self.pretrain_config,parent_central)
            candidate._restore(legacy_state)
            candidate.config=self.config
            candidate.central_config=copy.deepcopy(self.central_config)
            candidate.central=CentralTrainer(candidate.actor,TwinCritic(candidate.actor_config),candidate.central_config)
            candidate.replay=ReplayBuffer(self.config.replay_capacity)
            candidate.elapsed_seconds=0.
            candidate.session_started=None
            candidate.fork_provenance=dict(parent_checkpoint=str(Path(path).resolve()),
                parent_checkpoint_sha256=sha(path),parent_central_config=state['central_config'],
                parent_source_hashes=original_source_hashes,
                compatibility_import='round6 parent fields normalized with explicit defaults',
                parent_phase2_budget={key:parent_config_dict[key] for key in sorted(allowed)},
                parent_elapsed_seconds=state['elapsed_seconds'],
                phase1_rng='restored before deterministic twin-critic initialization',
                parent_fork_provenance=state.get('fork_provenance'))
        except BaseException:
            torch.set_rng_state(live_torch)
            raise
        self.__dict__.update(candidate.__dict__)
        self._prepare_output()
        self.save()

    def _phase1_episode(self,episode):
        env=self.train.make_env()
        schedule=update_epochs(env.n_epochs,self.config.phase1_updates_per_episode,self.config.batch_size)
        frac=episode/max(self.config.phase1_episodes-1,1)
        eps=self.config.epsilon_start+frac*(self.config.epsilon_end-self.config.epsilon_start)
        updates=[]
        @torch.no_grad()
        def policy(obs):
            return eps_q_action(obs,self.actor.pretraining_scores(obs),eps,self.rng)
        def observe(transition):
            self.replay.add(transition)
            if transition.epoch in schedule and len(self.replay)>=self.config.batch_size:
                stats=pretrain_update(self.actor,self.phase1_target,self.phase1_optimizer,
                    self.replay.sample(self.config.batch_size,self.rng),self.pretrain_config,self.generator)
                self.phase1_updates+=1
                updates.append(dict(epoch=transition.epoch,step=self.phase1_updates,**stats))
        begin=time.monotonic()
        result=collect_episode(env,policy,episode=episode,max_tasks=self.config.max_tasks,after_transition=observe)
        self.phase1_completed+=1
        self.history.append(dict(stage='phase1',episode=episode+1,epsilon=eps,
            seconds=time.monotonic()-begin,rollout=_result(result),updates=updates))
        self.save()

    def _finish_phase1(self):
        if self.central is not None:
            raise ValueError('cannot save a Phase1-only checkpoint after central training begins')
        if {'trained_phase1','phase2_zero_update'}<=set(self.evaluations):
            self.save('phase1.pt')
            return
        self.evaluations['trained_phase1']={s:evaluate(self.actor,sp,'phase1',self.config.max_tasks)
            for s,sp in self.evaluation_splits()}
        self.evaluations['phase2_zero_update']={s:evaluate(self.actor,sp,'phase2',self.config.max_tasks)
            for s,sp in self.evaluation_splits()}
        self.save('phase1.pt')

    def _transfer(self):
        self._finish_phase1()
        self.central=CentralTrainer(self.actor,TwinCritic(self.actor_config),self.central_config)
        # The two stages have different targets; Phase2 starts a fresh replay.
        self.replay=ReplayBuffer(self.config.replay_capacity)
        self.save()

    def _phase2_episode(self,episode):
        env=self.train.make_env()
        schedule=update_epochs(env.n_epochs,self.config.phase2_updates_per_episode,self.config.batch_size)
        updates=[]
        frac=episode/max(self.config.phase2_episodes-1,1)
        sigma=self.config.exploration_std+frac*(self.config.exploration_std_end-self.config.exploration_std)
        @torch.no_grad()
        def policy(obs):
            output=self.actor(obs)
            return solve_action(obs,output.log_potentials*self.central_config.inverse_temperature,
                noise_std=sigma,rng=self.rng)
        def observe(transition):
            self.replay.add(transition)
            if transition.epoch in schedule and len(self.replay)>=self.config.batch_size:
                if transition.done:
                    raise AssertionError('actor updates need a current nonterminal decision state')
                stats=self.central.step(self.replay.sample(self.config.batch_size,self.rng),
                    transition.next_obs,self.rng,sigma)
                updates.append(dict(epoch=transition.epoch,**stats))
        begin=time.monotonic()
        result=collect_episode(env,policy,episode=episode,max_tasks=self.config.max_tasks,after_transition=observe)
        self.phase2_completed+=1
        self.history.append(dict(stage='phase2',episode=episode+1,exploration_std=sigma,seconds=time.monotonic()-begin,
            rollout=_result(result),updates=updates))
        self.save()

    def run(self,stop_after_episodes=None):
        if (stop_after_episodes is not None and (isinstance(stop_after_episodes,bool)
                or not isinstance(stop_after_episodes,int) or stop_after_episodes<0)):
            raise ValueError('stop_after_episodes must be None or nonnegative integer')
        remaining=stop_after_episodes
        while self.phase1_completed<self.config.phase1_episodes:
            if remaining is not None and remaining<=0:
                return
            if self.elapsed()>self.config.max_wall_seconds:
                raise TimeoutError('episode-boundary wall budget exceeded; last complete episode preserved')
            self._phase1_episode(self.phase1_completed)
            if remaining is not None:
                remaining-=1
        if self.central is None:
            self._transfer()
        while self.phase2_completed<self.config.phase2_episodes:
            if remaining is not None and remaining<=0:
                return
            if self.elapsed()>self.config.max_wall_seconds:
                raise TimeoutError('episode-boundary wall budget exceeded; last complete episode preserved')
            self._phase2_episode(self.phase2_completed)
            if remaining is not None:
                remaining-=1
        if 'phase2_last' not in self.evaluations:
            self.evaluations['phase2_last']={s:evaluate(self.actor,sp,'phase2',self.config.max_tasks)
                for s,sp in self.evaluation_splits()}
            self.save()
        print(json.dumps(dict(status='completed',seed=self.config.seed,phase1_updates=self.phase1_updates,
            critic_steps=self.central.critic_steps,actor_steps=self.central.actor_steps,
            evaluation_scope=self.config.evaluation_scope,
            cost={name:result['metrics']['mean_wait_over_duration_incl_pending']
                  for name,result in self.evaluations['phase2_last'].items()})),flush=True)

    def run_phase1(self):
        """Complete Phase1 and stage evaluations, without constructing central."""
        if self.central is not None or self.phase2_completed:
            raise ValueError('Phase1-only execution cannot follow central initialization')
        while self.phase1_completed<self.config.phase1_episodes:
            if self.elapsed()>self.config.max_wall_seconds:
                raise TimeoutError('episode-boundary wall budget exceeded; last complete episode preserved')
            self._phase1_episode(self.phase1_completed)
        self._finish_phase1()
        # Resume from last.pt must retain the completed Phase1 evaluations.
        self.save()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data-dir',type=Path,default=None,
                        help='directory containing machines.csv, tasks.csv and MANIFEST.json')
    parser.add_argument('--split-manifest',type=Path,default=None,
                        help='frozen train/val split manifest JSON')
    parser.add_argument('--resume',action='store_true')
    for name,field in RunConfig.__dataclass_fields__.items():
        parser.add_argument('--'+name.replace('_','-'),type=field.type,default=field.default)
    parser.add_argument('--phase1-only',action='store_true')
    parser.add_argument('--fork-phase1',type=Path)
    parser.add_argument('--actor-lr',type=float,default=CentralConfig.actor_lr)
    parser.add_argument('--critic-lr',type=float,default=CentralConfig.critic_lr)
    parser.add_argument('--critic-shared-lr-scale',type=float,
                        default=CentralConfig.critic_shared_lr_scale)
    parser.add_argument('--phase1-lr',type=float,default=PretrainConfig.lr)
    for name in ('qk_mode','bert_init'):
        field=ActorConfig.__dataclass_fields__.get(name)
        if field is not None:
            parser.add_argument('--'+name.replace('_','-'),default=field.default)
    args=parser.parse_args()
    cfg=RunConfig(**{k:getattr(args,k) for k in RunConfig.__dataclass_fields__})
    if args.resume and args.fork_phase1:
        parser.error('--resume and --fork-phase1 are mutually exclusive')
    if args.phase1_only and args.fork_phase1:
        parser.error('--phase1-only cannot be combined with --fork-phase1')
    load_kwargs={}
    if args.data_dir is not None:
        load_kwargs['data_dir']=args.data_dir
    if args.split_manifest is not None:
        load_kwargs['split_manifest']=args.split_manifest
    train=load_frozen_split('train',**load_kwargs)
    val=load_frozen_split('val',**load_kwargs) if cfg.evaluation_scope=='train_val' else None
    actor_config=ActorConfig(**{name:getattr(args,name) for name in ('qk_mode','bert_init')
                                if name in ActorConfig.__dataclass_fields__})
    exp=Experiment(args.out,cfg,train,val,actor_config,PretrainConfig(lr=args.phase1_lr),
                   CentralConfig(actor_lr=args.actor_lr,critic_lr=args.critic_lr,
                                 critic_shared_lr_scale=args.critic_shared_lr_scale,
                                 gamma=.99,
                                 target_noise=(args.exploration_std if cfg.actor_estimator == 'gaussian_score'
                                               else .1),
                                 target_noise_clip=(0.0 if cfg.actor_estimator == 'gaussian_score' else .2),
                                 actor_estimator=cfg.actor_estimator))
    if args.fork_phase1:
        exp.fork_phase1(args.fork_phase1)
    else:
        exp.start(resume=args.resume)
    try:
        exp.run_phase1() if args.phase1_only else exp.run()
    except BaseException as error:
        write_json(dict(status='failed',error=type(error).__name__,message=str(error),
            phase1_completed=exp.phase1_completed,phase2_completed=exp.phase2_completed),args.out/'failure.json')
        raise


if __name__=='__main__':
    main()
