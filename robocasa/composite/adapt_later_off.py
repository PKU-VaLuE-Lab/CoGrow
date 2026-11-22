"""Adapt only the downstream OFF skill at physically reached ON→OFF→ON states."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from adapt_chain_entry import ChainEntryEnv, Budget


class LaterOffEnv(ChainEntryEnv):
    def __init__(self, models, deterministic_entry=False, entry_noise_scale=1.):
        super().__init__(models, 'on', deterministic_entry, entry_noise_scale)
        repeat = models.get('TurnOnMicrowaveAfterOff', models['TurnOnMicrowave'])
        self.repeat_on = PPO.load(repeat['checkpoint'], device='cpu')
        self.repeat_deterministic = deterministic_entry and 'TurnOnMicrowaveAfterOff' not in models
        self.failed_entries = 0
        self.on.max_episode_steps = self.off.max_episode_steps = 3600
        self.on._native.horizon = 3600

    def reset(self, seed=None, options=None):
        while True:
            self.target_env = self.on
            self.on.max_episode_steps = 3600
            obs, _ = super().reset(seed=seed, options=options)
            seed = None
            if not self.entry_success:
                self.failed_entries += 1
                continue
            self.on.max_episode_steps = self.entry_steps + 900
            self.entry_success = False
            for index in range(900):
                action, _ = self.repeat_on.predict(obs, deterministic=self.repeat_deterministic)
                obs, _, _, truncated, info = self.on.step(action)
                if info['is_success']:
                    self.entry_success = True
                    break
                if truncated:
                    break
            steps = index + 1
            self.entry_steps += steps
            self.total_entry_steps += steps
            if not self.entry_success:
                self.failed_entries += 1
                continue
            self.off._native.behavior = 'turn_off'
            self.off._native_obs = self.on._native_obs
            self.off._handle_geometry_cache = None
            self.off._phase_id = 0; self.off._completed = set()
            self.off._steps = self.entry_steps; self.off._episode_success = False
            self.off._metrics = self.off._measure()
            self.off.max_episode_steps = self.entry_steps + 450
            self.target_env = self.off
            self.pending_entry_steps = self.entry_steps
            return self.off._observation(), dict(entry_steps=self.entry_steps, entry_success=True)


def main(a):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    models = json.loads(a.models.read_text())[a.method]
    models = {task:{key:str((a.models.parent/Path(path)).resolve()) for key,path in row.items()}
              for task,row in models.items()}
    def make():return LaterOffEnv(models, a.deterministic_entry, a.entry_noise_scale)
    env = SubprocVecEnv([make for _ in range(4)], start_method='spawn')
    try:
        learner = PPO.load(models['TurnOffMicrowave']['checkpoint'], env=env,
                           device='cpu', n_steps=128)
        learner.set_random_seed(0)
        learner.set_logger(configure(str(a.output/'training'), ['csv']))
        callback = Budget(a.budget, a.output)
        while callback.total < a.budget:
            learner.learn(512, reset_num_timesteps=False, callback=callback)
            learner.save(a.output/'adapted.zip')
        selected = deepcopy(models)
        selected['TurnOffMicrowaveAfterOn'] = dict(checkpoint=str(a.output/'adapted.zip'),
            settings=models['TurnOffMicrowave']['settings'])
        (a.output/'models.json').write_text(json.dumps({a.method:selected}, indent=2))
        (a.output/'status.json').write_text(json.dumps(dict(status='complete', method=a.method,
            environment_steps=callback.total, prerequisite_steps=callback.entry,
            learning_steps=callback.policy_steps, successes=callback.successes,
            completed_training_episodes=callback.episodes,
            discarded_failed_entries=sum(env.get_attr('failed_entries')),
            prefix='original ON, original OFF, selected ON-after-OFF',
            preserves_first_two_controllers=True, invalid_entry_learning_transitions=0), indent=2))
    finally:env.close()


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',choices=['cogrow','strong_prior'],required=True)
    p.add_argument('--budget',type=int,default=32768)
    p.add_argument('--deterministic-entry',action='store_true')
    p.add_argument('--entry-noise-scale',type=float,default=1.)
    main(p.parse_args())
