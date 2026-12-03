"""Adapt a bottleneck primitive at states physically reached by its predecessors."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from cogrow.robocasa.microwave_environment import MicrowaveRobocasaEnv
from cogrow.robocasa.button_environment import ButtonRobocasaEnv
from cogrow.robocasa.informed_planner import METRICS

def settings(path):
    x=json.loads(Path(path).read_text())
    for leaf in x['curriculum']['leaves']:
        for key in METRICS:leaf['reward'].setdefault(key,0.)
    return x

class ChainEntryEnv(gym.Env):
    def __init__(self, models, target='on', deterministic_entry=False, entry_noise_scale=1.):
        first=settings(models['TurnOnMicrowave']['settings'])
        second=settings(models['TurnOffMicrowave']['settings'])
        self.on_policy=PPO.load(models['TurnOnMicrowave']['checkpoint'],device='cpu')
        self.off_policy=PPO.load(models['TurnOffMicrowave']['checkpoint'],device='cpu')
        with torch.no_grad():
            for policy in (self.on_policy,self.off_policy):policy.policy.log_std.add_(np.log(entry_noise_scale))
        self.on=MicrowaveRobocasaEnv('TurnOnMicrowave',first['curriculum'],first['config'],
                                   horizon=2700,training=False)
        self.off=object.__new__(ButtonRobocasaEnv)
        self.off.__dict__=self.on.__dict__.copy()
        self.off.task='TurnOffMicrowave';self.off.curriculum=deepcopy(second['curriculum'])
        self.off.config=deepcopy(second['config'])
        self.action_space=self.off.action_space;self.observation_space=self.off.observation_space
        self.deterministic_entry=deterministic_entry;self.target=target
        self.target_env=self.on if target=='on' else self.off
        self.total_entry_steps=0

    def reset(self,seed=None,options=None):
        self.on.max_episode_steps=2700
        self.on._native.behavior='turn_on'
        obs,_=self.on.reset(seed=seed)
        self.entry_success=False
        for steps in range(900):
            action,_=self.on_policy.predict(obs,deterministic=self.deterministic_entry)
            obs,_,terminated,truncated,info=self.on.step(action)
            if info['is_success']:
                self.entry_success=True;break
            if truncated:break
        self.entry_steps=steps+1
        self.off._native.behavior='turn_off';self.off._native_obs=self.on._native_obs
        self.off._handle_geometry_cache=None
        self.off._phase_id=0;self.off._completed=set();self.off._steps=self.entry_steps
        self.off._episode_success=False;self.off._metrics=self.off._measure()
        self.off.max_episode_steps=1800
        if self.target=='on' and self.entry_success:
            obs=self.off._observation();self.entry_success=False
            for step in range(900):
                action,_=self.off_policy.predict(obs,deterministic=self.deterministic_entry)
                obs,_,_,truncated,info=self.off.step(action)
                self.entry_steps+=1
                if info['is_success']:
                    self.entry_success=True;break
                if truncated:break
            self.on._native.behavior='turn_on';self.on._native_obs=self.off._native_obs
            self.on._phase_id=0;self.on._completed=set();self.on._steps=self.entry_steps
            self.on._episode_success=False;self.on._metrics=self.on._measure()
        self.pending_entry_steps=self.entry_steps;self.total_entry_steps+=self.entry_steps
        self.target_env.max_episode_steps=self.entry_steps+450
        return self.target_env._observation(),dict(entry_steps=self.entry_steps,entry_success=self.entry_success)

    def step(self,action):
        obs,reward,terminated,truncated,info=self.target_env.step(action)
        info.update(entry_steps=self.pending_entry_steps,entry_success=self.entry_success)
        self.pending_entry_steps=0
        if not self.entry_success:
            reward=0.;terminated=False;truncated=True;info['is_success']=False
        return obs,reward,terminated,truncated,info

    def close(self):self.on.close()

class Budget(BaseCallback):
    def __init__(self,budget,output):
        super().__init__();self.budget=budget;self.output=output
        self.total=self.entry=self.policy_steps=self.successes=self.episodes=0
    def _on_step(self):
        self.policy_steps+=len(self.locals['infos'])
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if done:self.episodes+=1;self.successes+=int(info['is_success'])
        return True
    def _on_rollout_end(self):
        self.entry=sum(self.model.get_env().get_attr('total_entry_steps'))
        self.total=self.policy_steps+self.entry
        (self.output/'progress.json').write_text(json.dumps(dict(
            environment_steps=self.total,prerequisite_steps=self.entry,
            learning_steps=self.policy_steps,episodes=self.episodes,successes=self.successes),indent=2))

class AfterOffEnv(ChainEntryEnv):
    def reset(self, seed=None, options=None):
        self.failed_entries = getattr(self, 'failed_entries', 0)
        while True:
            self.on.max_episode_steps = 2700
            obs, info = super().reset(seed=seed, options=options)
            if self.entry_success:
                return obs, info
            self.failed_entries += 1
            seed = None


def main(a):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    models = json.loads(a.models.read_text())[a.method]
    models = {task:{key:str((a.models.parent/Path(path)).resolve()) for key,path in row.items()}
              for task,row in models.items()}
    def make():
        return AfterOffEnv(models, 'on', a.deterministic_entry, a.entry_noise_scale)
    env = SubprocVecEnv([make for _ in range(4)], start_method='spawn')
    try:
        learner = PPO.load(models['TurnOnMicrowave']['checkpoint'], env=env,
                           device='cpu', n_steps=128)
        learner.set_random_seed(0)
        learner.set_logger(configure(str(a.output/'training'), ['csv']))
        callback = Budget(a.budget, a.output)
        while callback.total < a.budget:
            learner.learn(512, reset_num_timesteps=False, callback=callback)
            learner.save(a.output/'adapted.zip')
        selected = deepcopy(models)
        selected['TurnOnMicrowaveAfterOff'] = dict(
            checkpoint=str(a.output/'adapted.zip'),
            settings=models['TurnOnMicrowave']['settings'])
        (a.output/'models.json').write_text(json.dumps({a.method:selected}, indent=2))
        (a.output/'status.json').write_text(json.dumps(dict(
            status='complete', method=a.method, environment_steps=callback.total,
            prerequisite_steps=callback.entry, learning_steps=callback.policy_steps,
            successes=callback.successes, completed_training_episodes=callback.episodes,
            discarded_failed_entries=sum(env.get_attr('failed_entries')),
            preserves_fresh_reset_controller=True, invalid_entry_learning_transitions=0), indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['cogrow','strong_prior'],required=True)
    p.add_argument('--budget',type=int,default=16384)
    p.add_argument('--deterministic-entry',action='store_true')
    p.add_argument('--entry-noise-scale',type=float,default=1.)
    main(p.parse_args())
