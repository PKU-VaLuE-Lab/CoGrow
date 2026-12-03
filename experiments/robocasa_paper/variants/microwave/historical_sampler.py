"""Keep one PPO learner while reproducing the historical baseline's single sampler restart."""

import hashlib
import io
import random

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv, VecEnvWrapper

FRAME = 196608
SEED = 43150000


def digest(model):
    stream = io.BytesIO()
    torch.save((model.policy.state_dict(), model.policy.optimizer.state_dict()), stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


class HistoricalSampler(VecEnvWrapper):
    def reset(self):
        obs = self.venv.reset()
        self.reset_infos = self.venv.reset_infos
        return obs

    def step_wait(self):
        result = self.venv.step_wait()
        self.reset_infos = self.venv.reset_infos
        return result

    def historical_restart(self, model, factories, focus):
        assert model.num_timesteps == FRAME and model.get_env() is self
        assert not self.__dict__.get("restart_applied", False)
        assert len(factories) == self.num_envs == 4
        before = digest(model)
        updates = model._n_updates
        discarded = list(self.venv.get_attr("length"))
        replacement = SubprocVecEnv(factories, start_method="fork")
        try:
            assert (
                self.observation_space == replacement.observation_space
                and self.action_space == replacement.action_space
            )
            if focus != "root":
                replacement.env_method("set_focus", focus)
            replacement.seed(SEED)
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            initial = replacement.reset()
        except BaseException:
            replacement.close()
            raise
        old = self.venv
        self.venv = replacement
        self.reset_infos = replacement.reset_infos
        old.close()
        assert getattr(model, "_vec_normalize_env", None) is None
        model._last_obs = initial
        model._last_episode_starts = np.ones(self.num_envs, dtype=bool)
        assert before == digest(model) and model._n_updates == updates
        self.restart_applied = True
        return dict(
            frame=FRAME,
            seed=SEED,
            n_updates=updates,
            focus=focus,
            completed_training_steps=model.num_timesteps,
            discarded_unfinished_lengths=discarded,
            actor_and_adam_sha256=before,
            torch_sampler_sha256=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            reset_state_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in initial["state"]],
        )
