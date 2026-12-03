"""Resume the reported OpenMicrowave suffix from its archived, interrupted PPO rollout."""

import csv
import json
import random
import shutil

import numpy as np
import torch
from stable_baselines3 import PPO

from historical_sampler import digest

FRAME = 631656
ALIGNED_FRAME = 631808
DESCRIPTION = (
    "The simulator sampler failed after an original training worker exited. All prior completed native "
    "episodes, decisions, model, Adam and absolute budgets are retained. Physical resets, RNG and "
    "cumulative context statistics resume in new native worlds. The incomplete rollout was not "
    "optimized; all its native interactions count. Longitudinal episode windows include both sides."
)


class Recovery:
    def __init__(self, archive, history):
        self.checkpoint = archive / "interrupted_model.zip"
        self.settings = json.loads((archive / "interrupted_settings.json").read_text())
        self.manifest = json.loads((archive / "parent_manifest.json").read_text())
        self.history = history
        n = self.manifest["planner_attempts"]
        packet = history / "planner" / f"attempt_{n:02d}" / "evidence" / "current_run.json"
        self.packet = json.loads(packet.read_text())["evidence"]
        if not self.checkpoint.is_file() or self.manifest["frames"] != 630784:
            raise ValueError(
                "Expected the interrupted 631,656-step checkpoint and its 630,784-step manifest"
            )

    def stage_history(self, dest):
        # Gate and hinge summaries use completed episodes across both historical sampler segments.
        for frame in (0, 196608):
            for worker in range(4):
                for prefix in ("episodes", "revisions_episodes"):
                    name = f"{prefix}_{frame}_{worker}.csv"
                    shutil.copyfile(self.history / name, dest / name)

    def load(self, env, policy_class):
        model = PPO.load(
            self.checkpoint,
            env=env,
            device="cpu",
            force_reset=True,
            custom_objects={"policy_class": policy_class},
        )
        if (model.num_timesteps, model._n_updates, model.n_steps) != (FRAME, 3696, 256):
            raise ValueError("Unexpected PPO checkpoint frame, update count, or rollout size")
        if (
            not model.policy.optimizer.state
            or model.learning_rate != self.settings["config"]["learning_rate"]
        ):
            raise ValueError("Inconsistent optimizer or learning rate in recovery checkpoint")
        env.seed(FRAME)
        random.seed(FRAME)
        np.random.seed(FRAME)
        torch.manual_seed(FRAME)
        return model

    def restore_controller(self, cb, protocol):
        saved, packet = self.manifest, self.packet
        latest = saved["decisions"][-1]
        cb.history = saved["development_history"]
        cb.decisions = saved["decisions"]
        cb.best_frame = saved["best_frame"]
        cb.best_success = saved["best_development_success"]
        cb.calls = saved["planner_calls"]
        cb.attempts = saved["planner_attempts"]
        cb.planner_disabled = saved["planner_service_disabled"]
        cb.memory = latest["decision"]["memory"]
        cb.last_valid_review = latest["frames"]
        cb.next_review = latest["next_review"]
        interval = protocol["eval_interval"]
        cb.next_eval = (FRAME // interval + 1) * interval
        cb.focus_queue, cb.focus_index = saved["focus_queue"], saved["focus_index"]
        cb.focus_start = packet["training_focus"]["start_frame"]
        cb.last_progress = saved["frames"]
        cb.learner_only_updates = packet["learner_only_update_history"]
        cb.reward_update_history = packet["reward_updates_at_natural_resets"]
        cb.conversion_first_frame = packet["hinge_conversion_evidence_status"]["first_active_frame"]
        keys = ("approx_kl", "clip_fraction", "explained_variance", "learning_rate", "std")
        with (self.history / "training_0" / "progress.csv").open() as stream:
            for row in csv.DictReader(stream):
                if not row.get("train/n_updates") or not row.get("train/approx_kl"):
                    continue
                n = int(float(row["train/n_updates"]))
                frame = (n // protocol["n_epochs"]) * protocol["workers"] * protocol["n_steps"]
                if FRAME - 2 * interval - 2048 <= frame <= FRAME:
                    cb.ppo_history.append(
                        dict(frame=frame, n_updates=n, **{key: float(row["train/" + key]) for key in keys})
                    )

    def align(self, cb, env):
        # The failed partial rollout consumed 872 interactions. Finish the remaining 152
        # with the restored actor before collecting the first complete PPO rollout.
        model = cb.model
        previous = cb.locals
        before = digest(model)
        cb.locals = dict(previous)
        try:
            model.policy.set_training_mode(False)
            for _ in range((ALIGNED_FRAME - FRAME) // env.num_envs):
                with torch.no_grad():
                    obs, _ = model.policy.obs_to_tensor(model._last_obs)
                    action = model.policy(obs)[0].cpu().numpy()
                obs, _, done, info = env.step(np.clip(action, env.action_space.low, env.action_space.high))
                model.num_timesteps += env.num_envs
                cb.locals.update(infos=info, dones=done)
                if not cb.on_step():
                    raise RuntimeError("Callback stopped during recovery alignment")
                model._update_info_buffer(info, done)
                model._last_obs, model._last_episode_starts = obs, done
        finally:
            cb.locals = previous
        if model.num_timesteps != ALIGNED_FRAME or digest(model) != before or model._n_updates != 3696:
            raise RuntimeError("Alignment changed the restored actor or optimizer")
        cb.emit(
            "sampler_failure_recovery",
            source_frame=FRAME,
            completed_ppo_before_failure=630784,
            discarded_rollout_frames=872,
            alignment_real_native_frames=ALIGNED_FRAME - FRAME,
            fresh_sampler_seed=FRAME,
            next_review=cb.next_review,
            next_eval=cb.next_eval,
        )
