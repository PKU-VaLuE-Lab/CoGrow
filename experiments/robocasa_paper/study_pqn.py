"""CPU/PyTorch adaptation of purejaxql's continuous-action PQN.

Reference: mttga/purejaxql, commit 47af6d7b35c89ddfe633aaf7341bdb8964cb7cce,
purejaxql/pqn_mujoco_playground.py (Apache-2.0). See the project's
craftax/third_party/craftax_baselines/LICENSE-PQN for the license.
There is no replay buffer or target network. Two LayerNorm critics, Q(lambda),
RAdam, noisy deterministic actions and the reference actor trust penalty remain.
"""
from collections import deque
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from stable_baselines3.common.running_mean_std import RunningMeanStd

from cogrow.robocasa.informed_policy import geometric_state


def q_lambda_targets(rewards, dones, next_values, timeout_values, timeouts,
                     gamma=.99, trace_lambda=.70):
    """Cut traces at every reset; bootstrap timeouts from their terminal state."""
    result = torch.empty_like(rewards)
    trace = next_values[-1]
    for step in range(len(rewards) - 1, -1, -1):
        bootstrap = ((1 - trace_lambda) * next_values[step] + trace_lambda * trace)
        bootstrap = torch.where(dones[step], torch.zeros_like(bootstrap), bootstrap)
        bootstrap = torch.where(timeouts[step], timeout_values[step], bootstrap)
        trace = rewards[step] + gamma * bootstrap
        result[step] = trace
    return result


def network(inputs, hidden, outputs):
    layers = []
    for width in hidden:
        linear = nn.Linear(inputs, width)
        nn.init.orthogonal_(linear.weight, gain=1.)
        nn.init.zeros_(linear.bias)
        layers.extend((linear, nn.LayerNorm(width, eps=1e-6), nn.ReLU()))
        inputs = width
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain=1.)
    nn.init.zeros_(linear.bias)
    return nn.Sequential(*layers, linear)


class PQNAC:
    def __init__(self, env=None, seed=0, total_steps=524288, n_steps=256,
                 batch_size=256, epochs=4, actor_hidden=(512, 256, 128),
                 critic_hidden=(1024, 512, 256), gamma=.99, trace_lambda=.70, device='cpu', raw_features=False, state_dim=None):
        self.device = torch.device(device)
        state_dim = state_dim or env.observation_space['state'].shape[0]
        self.raw_features = raw_features
        self.state_dim = state_dim
        self.config = dict(seed=seed, total_steps=total_steps, n_steps=n_steps, raw_features=raw_features, state_dim=state_dim,
                           batch_size=batch_size, epochs=epochs,
                           actor_hidden=actor_hidden, critic_hidden=critic_hidden,
                           gamma=gamma, trace_lambda=trace_lambda, device=str(self.device))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.env = env
        self.actor = nn.Sequential(network(state_dim, actor_hidden, 12), nn.Tanh()).to(self.device)
        self.critics = nn.ModuleList([network(state_dim+12, critic_hidden, 1) for _ in range(2)]).to(self.device)
        self.actor_optimizer = torch.optim.RAdam(self.actor.parameters(), lr=1e-4, eps=1e-8)
        self.critic_optimizer = torch.optim.RAdam(self.critics.parameters(), lr=1e-4, eps=1e-8)
        self.rms = RunningMeanStd(shape=(state_dim,))
        self.num_timesteps = self.updates = 0
        self.ep_success_buffer = deque(maxlen=100)
        self.logger = None

    def features(self, obs, update=False):
        state = np.asarray(obs['state'], dtype=np.float32)
        single = state.ndim == 1
        with torch.no_grad():
            from cogrow.robocasa.optimization import compact_geometry
            flat=state.reshape(-1,self.state_dim)
            transformed = flat if self.raw_features else compact_geometry(torch.as_tensor(flat)).numpy()
        if update:
            self.rms.update(transformed)
        result = np.clip((transformed - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -10, 10)
        return torch.as_tensor(result, dtype=torch.float32, device=self.device), single

    def values(self, obs, action):
        joined = torch.cat((obs, action), dim=-1)
        return torch.stack([critic(joined).squeeze(-1) for critic in self.critics])

    @torch.no_grad()
    def act(self, obs, noise_std):
        original = self.actor(obs)
        action = (original + torch.randn_like(original) * noise_std).clamp(-1, 1)
        return original, action, self.values(obs, action).mean(0)

    @torch.no_grad()
    def predict(self, obs, deterministic=False):
        # The upstream continuous PQN evaluates its deterministic actor, as TD3 does.
        state, single = self.features(obs)
        action = self.actor(state).cpu().numpy()
        return (action[0] if single else action), None

    def save(self, path):
        path = Path(path).with_suffix('.pt')
        torch.save(dict(config=self.config, actor=self.actor.state_dict(),
                        critics=self.critics.state_dict(),
                        actor_optimizer=self.actor_optimizer.state_dict(),
                        critic_optimizer=self.critic_optimizer.state_dict(),
                        rms_mean=self.rms.mean, rms_var=self.rms.var, rms_count=self.rms.count,
                        num_timesteps=self.num_timesteps, updates=self.updates), path)

    @classmethod
    def load(cls, path, **kwargs):
        data = torch.load(Path(path).with_suffix('.pt'), map_location='cpu', weights_only=False)
        model = cls(**{**data['config'], 'device': kwargs.get('device', 'cpu')})
        model.actor.load_state_dict(data['actor'])
        model.critics.load_state_dict(data['critics'])
        model.actor_optimizer.load_state_dict(data['actor_optimizer'])
        model.critic_optimizer.load_state_dict(data['critic_optimizer'])
        model.rms.mean, model.rms.var, model.rms.count = data['rms_mean'], data['rms_var'], data['rms_count']
        model.num_timesteps, model.updates = data['num_timesteps'], data['updates']
        return model

    def update(self, states, originals, actions, targets):
        cfg = self.config
        states, originals, actions = [x.flatten(0, 1) for x in (states, originals, actions)]
        targets = targets.flatten()
        fraction = min(1., self.num_timesteps / cfg['total_steps'])
        lr = 1e-4 + fraction * (5e-7 - 1e-4)
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group['lr'] = lr
        losses = []
        for _ in range(cfg['epochs']):
            permutation = torch.randperm(len(targets), device=self.device)
            for start in range(0, len(targets), cfg['batch_size']):
                ix = permutation[start:start + cfg['batch_size']]
                self.critic_optimizer.zero_grad(set_to_none=True)
                values = self.values(states[ix], actions[ix])
                target = targets[ix].unsqueeze(0).expand_as(values)
                critic_loss = nn.functional.smooth_l1_loss(values, target, reduction='none').mean(1).sum()
                if not torch.isfinite(critic_loss):
                    raise FloatingPointError('Non-finite PQN critic loss')
                critic_loss.backward()
                # Reference actor gradients use the SAME pre-update critics.
                for parameter in self.critics.parameters():
                    parameter.requires_grad_(False)
                self.actor_optimizer.zero_grad(set_to_none=True)
                proposed = self.actor(states[ix])
                drift = (proposed - originals[ix]).abs().mean(-1)
                penalty = nn.functional.smooth_l1_loss(proposed, originals[ix], reduction='none').mean(-1)
                penalty = torch.where(drift < .15, torch.zeros_like(penalty), 10. * penalty)
                actor_loss = (-self.values(states[ix], proposed).mean(0) + penalty).mean()
                if not torch.isfinite(actor_loss):
                    raise FloatingPointError('Non-finite PQN actor loss')
                actor_loss.backward()
                for parameter in self.critics.parameters():
                    parameter.requires_grad_(True)
                nn.utils.clip_grad_norm_(self.critics.parameters(), 1., error_if_nonfinite=True)
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1., error_if_nonfinite=True)
                self.critic_optimizer.step()
                self.actor_optimizer.step()
                self.updates += 1
                losses.append((float(critic_loss.detach()), float(actor_loss.detach())))
        return np.mean(losses, axis=0), lr

    def learn(self, total_timesteps, observer):
        if total_timesteps % (self.config['n_steps'] * self.env.num_envs):
            raise ValueError('Budget must contain whole rollouts')
        self.env.seed(self.config['seed'])
        obs = self.env.reset()
        state, _ = self.features(obs, update=True)
        started = time.monotonic()
        while self.num_timesteps < total_timesteps:
            records = []
            noise = 1. + min(1., self.num_timesteps / total_timesteps) * (.15 - 1.)
            for _ in range(self.config['n_steps']):
                original, action, value = self.act(state, noise)
                obs, rewards, dones, infos = self.env.step(action.cpu().numpy())
                next_state, _ = self.features(obs, update=True)
                self.num_timesteps += self.env.num_envs
                timeouts = np.array([bool(done and info.get('TimeLimit.truncated', False))
                                     for done, info in zip(dones, infos)])
                timeout_values = torch.zeros(self.env.num_envs, device=self.device)
                for index in np.flatnonzero(timeouts):
                    terminal, _ = self.features(infos[index]['terminal_observation'])
                    timeout_values[index] = self.act(terminal, noise)[2][0]
                records.append((state, original, action, value, torch.as_tensor(rewards, device=self.device),
                                torch.as_tensor(dones, device=self.device), timeout_values, torch.as_tensor(timeouts, device=self.device)))
                for done, info in zip(dones, infos):
                    if done:
                        self.ep_success_buffer.append(bool(info['is_success']))
                observer.observe(infos, dones, self)
                state = next_state
            states, originals, actions, values, rewards, dones, timeout_values, timeouts = (
                torch.stack([record[index] for record in records]) for index in range(8))
            last_value = self.act(state, noise)[2]
            next_values = torch.cat((values[1:], last_value.unsqueeze(0)))
            targets = q_lambda_targets(rewards, dones, next_values, timeout_values, timeouts,
                                       self.config['gamma'], self.config['trace_lambda'])
            losses, lr = self.update(states, originals, actions, targets)
            self.logger.record('time/total_timesteps', self.num_timesteps)
            self.logger.record('time/time_elapsed', time.monotonic() - started)
            self.logger.record('train/n_updates', self.updates)
            self.logger.record('train/critic_loss', float(losses[0]))
            self.logger.record('train/actor_loss', float(losses[1]))
            self.logger.record('train/learning_rate', lr)
            self.logger.record('train/exploration_std', noise)
            if self.ep_success_buffer:
                self.logger.record('rollout/success_rate', np.mean(self.ep_success_buffer))
            self.logger.dump(self.num_timesteps)
            observer.maybe_development(self)
        return self
