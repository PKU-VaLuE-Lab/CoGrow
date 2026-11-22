"""Privileged-state wrapper for RoboCasa's native drawer tasks.

This adapter keeps RoboCasa's reset, physics, composite PandaOmron controller,
12-D action, and sparse success reward intact. It exposes one fixed-size state
vector (native robot proprioception plus the target drawer and handle state) and
the same three measured progress metrics to every learner. Kitchen forces a
hard model reset in its native constructor, so each episode reset rebuilds the
native scene rather than restoring or injecting a saved state.
"""

from __future__ import annotations

from copy import deepcopy
import inspect
import platform
import re

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import robocasa
from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS
import robosuite
from robosuite.controllers import load_composite_controller_config

from .planner import METRICS, TASKS, validate_curriculum


MODALITIES = ("robot0_proprio-state",)
# One valid, predeclared target scene pair for every method, task, and split.
# This adapter is a lightweight fixed-scene protocol, not full RoboCasa coverage.
LAYOUT_AND_STYLE_IDS = ((1, 1),)
NATIVE_CONTROL_FREQUENCY = 20
OBJECT_REGISTRIES = ("objaverse",)


class RobocasaEnv(gym.Env):
    """RoboCasa CloseDrawer / OpenDrawer using only native fresh resets.

    The extra state fields are privileged simulator state. They are supplied
    identically in sparse, dense-prior, and curriculum runs; no pixels,
    demonstrations, reset-state shortcuts, or action masks are used.
    """

    metadata = {"render_modes": []}
    frontier_replay_supported = False
    supported_tasks = ("CloseDrawer", "OpenDrawer")

    def __init__(self, task, curriculum, config, reward_mode="curriculum",
                 horizon=0, training=True, seed=None):
        super().__init__()
        if task not in self.supported_tasks or reward_mode not in {"curriculum", "dense", "sparse"}:
            raise ValueError(f"Use tasks {self.supported_tasks} and curriculum/dense/sparse rewards")
        validate_curriculum(curriculum)
        if curriculum["task"] != task:
            raise ValueError("The curriculum cannot change the native task")

        self.task = task
        self.curriculum = deepcopy(curriculum)
        self.config = deepcopy(config)
        self.reward_mode = reward_mode
        self.training = bool(training)
        self._registry_horizon = int(ATOMIC_TASK_DATASETS[task]["horizon"])
        self.max_episode_steps = self._registry_horizon if int(horizon) == 0 else int(horizon)
        if self.max_episode_steps <= 0:
            raise ValueError("horizon must be positive or zero to use RoboCasa's native registry horizon")
        self._validate_replay_config(self.config)

        self._pending_curriculum = None
        self._pending_config = None
        self._focus_name = "root"
        self._pending_focus = None
        self._handle_geometry_cache = None

        robots = "PandaOmron"
        controller = load_composite_controller_config(controller=None, robot=robots)
        self._controller_config = deepcopy(controller)
        # Do not override Kitchen's hard_reset=True behavior. The remaining
        # settings disable rendering while preserving the native observation,
        # default controller/action, and environment task implementation.
        self._native = robosuite.make(
            task,
            robots=robots,
            controller_configs=controller,
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            control_freq=NATIVE_CONTROL_FREQUENCY,
            horizon=self.max_episode_steps,
            ignore_done=False,
            seed=seed,
            layout_and_style_ids=list(LAYOUT_AND_STYLE_IDS),
            # Keep only the registry needed by these tasks; lightwheel and
            # generated-asset libraries are unnecessary for this study.
            obj_registries=OBJECT_REGISTRIES,
            generative_textures=None,
        )
        if not bool(self._native.hard_reset):
            self._native.close()
            raise RuntimeError("RoboCasa drawer runs require its native hard_reset=True behavior")

        try:
            # RoboCasa defers model loading at construction, so robot-specific
            # action limits are populated by the first native reset.
            self._native_obs = self._unpack_reset(self._native.reset())
            low, high = self._native.action_spec
            self.action_space = spaces.Box(np.asarray(low, dtype=np.float32),
                                           np.asarray(high, dtype=np.float32), dtype=np.float32)
            if self.action_space.shape != (12,):
                raise ValueError(f"Expected native PandaOmron 12-D action, got {self.action_space.shape}")

            self._phase_id = 0
            self._steps = 0
            self._completed = set()
            self._episode_success = False
            self._metrics = self._measure()
            self.observation_space = spaces.Dict({
                "state": spaces.Box(-np.inf, np.inf,
                                    shape=(self._state_vector().size,), dtype=np.float32),
                "phase_id": spaces.Box(0, 2, shape=(1,), dtype=np.int64),
            })
        except BaseException:
            # Missing optional asset/model errors must not strand a partially
            # initialized MuJoCo instance in long-running training processes.
            self._native.close()
            raise

    @staticmethod
    def _validate_replay_config(config):
        probability = float(config.get("frontier_reset_probability", 0.0))
        if probability != 0.0:
            raise ValueError("RoboCasa does not support frontier entry replay")

    @property
    def horizon(self):
        return self.max_episode_steps

    @staticmethod
    def _unpack_reset(result):
        # Native robosuite/RoboCasa currently returns only observations; retain
        # compatibility if its reset API later adopts Gymnasium's pair.
        return result[0] if isinstance(result, tuple) and len(result) == 2 else result

    def native_reward_source(self):
        return inspect.getsource(type(self._native).reward)

    def get_prior(self):
        """Return native task facts and inspectable reward/success source."""
        drawer = self._native.drawer
        handle_geoms, handle_region, _, handle_body = self._handle_geometry()
        return {
            "environment": "RoboCasa",
            "version": robocasa.__version__,
            "robosuite_version": robosuite.__version__,
            "task": self.task,
            "robot": "PandaOmron",
            "controller": deepcopy(self._controller_config),
            "action_dimension": int(self.action_space.shape[0]),
            "action_space_low": self.action_space.low.tolist(),
            "action_space_high": self.action_space.high.tolist(),
            "control_frequency": NATIVE_CONTROL_FREQUENCY,
            "horizon": self.max_episode_steps,
            "native_registry_horizon": self._registry_horizon,
            "native_hard_reset": bool(self._native.hard_reset),
            "scene_subset": {
                "layout_and_style_ids": [list(pair) for pair in LAYOUT_AND_STYLE_IDS],
                "scope": "one fixed native scene pair, shared across tasks and methods; not full benchmark coverage",
                "object_registries": list(OBJECT_REGISTRIES),
                "generative_textures": None,
                "scope_note": "native task object and distractor sampling is restricted to Objaverse assets for this lightweight run",
            },
            "observation": {
                "modalities": list(MODALITIES),
                "added_for_all_methods": ["drawer fixture pose", "drawer handle pose", "normalized drawer joint state", *METRICS],
                "state_size": int(self.observation_space["state"].shape[0]),
                "native_object_sensors_enabled_but_not_exposed": True,
                "pixels": False,
            },
            "metric_facts": {
                "reach": "1-tanh(10*d), where d is the native gripper grip-site to the native drawer-handle region geom center distance in metres",
                "grasp": "Native _check_grasp: both Panda fingerpad groups contact one or more native handle collision geoms (regions and non-contact visuals excluded)",
                "goal": ("minimum normalized open fraction across native drawer joints" if self.task == "OpenDrawer"
                         else "minimum 1-open-fraction across native drawer joints"),
                "goal_metric_is_not_success": "clipped to [0,1]; native success remains the task's all-joints >=0.95 (open) or <=0.05 (closed) predicate",
                "drawer_fixture_name": drawer.name,
                "drawer_handle_region_geom": handle_region,
                "drawer_handle_body": handle_body[1],
                "drawer_handle_contact_geoms": handle_geoms,
                "drawer_joint_state_keys": sorted(drawer.get_door_state(self._native)),
            },
            "native_success_source": inspect.getsource(type(self._native)._check_success),
            "native_reward_source": self.native_reward_source(),
            "native_source_file": inspect.getsourcefile(type(self._native)),
            "frontier_replay_supported": self.frontier_replay_supported,
            "reset_policy": "fresh native hard reset for every training/development/test episode; no saved-state replay",
            "python_requirements_from_source": {
                "python": ">=3 (RoboCasa v1.0.1 setup.py metadata)",
                "python_runtime": platform.python_version(),
                "mujoco": "3.3.1 (asserted by RoboCasa v1.0.1)",
                "numpy": "2.2.5 (asserted by RoboCasa v1.0.1)",
                "robosuite": ">=1.5.2 (asserted by RoboCasa v1.0.1)",
            },
        }

    def set_curriculum(self, curriculum, config=None):
        """Apply a revised curriculum/config at the next fresh episode reset."""
        validate_curriculum(curriculum)
        if curriculum["task"] != self.task:
            raise ValueError("Cannot change the native task")
        next_config = deepcopy(self.config if config is None else config)
        self._validate_replay_config(next_config)
        self._pending_curriculum = deepcopy(curriculum)
        self._pending_config = next_config

    def set_focus(self, name="root"):
        curriculum = self._pending_curriculum or self.curriculum
        if name != "root" and name not in {leaf["name"] for leaf in curriculum["leaves"]}:
            raise ValueError("Focus must be root or an existing leaf name")
        if not self.training and name != "root":
            raise ValueError("Development and test always execute the complete root task")
        self._pending_focus = name

    def _measure(self):
        env = self._native
        drawer = env.drawer
        door_state = drawer.get_door_state(env)
        open_fractions = np.asarray([door_state[key] for key in sorted(door_state)], dtype=np.float64)
        if open_fractions.size == 0 or not np.all(np.isfinite(open_fractions)):
            raise RuntimeError("Native drawer returned no finite normalized joint state")

        gripper = env.robots[0].gripper["right"]
        handle_geoms, handle_region, _, _ = self._handle_geometry()
        distance = env._gripper_to_target(
            gripper=gripper,
            target=handle_region,
            target_type="geom",
            return_distance=True,
        )
        grasp = env._check_grasp(gripper=gripper, object_geoms=handle_geoms)
        if self.task == "OpenDrawer":
            goal = float(np.min(open_fractions))
        else:
            goal = float(np.min(1.0 - open_fractions))
        return {
            "reach": float(np.clip(1.0 - np.tanh(10.0 * float(distance)), 0.0, 1.0)),
            "grasp": float(bool(grasp)),
            "goal": float(np.clip(goal, 0.0, 1.0)),
        }

    def _handle_geometry(self):
        """Resolve the native handle region and its physical contact geoms.

        Visual-mesh handles do not necessarily retain the semantic geom names
        returned by ``drawer.handle_name`` after their MJCF is merged. Their
        native fixture namespace instead contains numbered component geoms and
        a ``reg_main`` bounding geom. Use that region for a stable handle-frame
        position/orientation and filter the numbered components by MuJoCo's
        collision masks for native grasp checks.
        """
        if self._handle_geometry_cache is not None:
            return self._handle_geometry_cache

        drawer = self._native.drawer
        model = self._native.sim.model
        region_name = f"{drawer.name}_door_handle_reg_main"
        try:
            region_id = int(model.geom_name2id(region_name))
        except (KeyError, ValueError):
            region_id = -1
        if region_id < 0:
            raise RuntimeError(f"Native drawer handle region geom not found: {region_name}")

        prefix = f"{drawer.name}_door_handle_"
        semantic_names = {
            drawer.handle_name,
            f"{drawer.handle_name}_connector_top",
            f"{drawer.handle_name}_connector_bottom",
        }
        names = []
        for name in model.geom_names:
            if not isinstance(name, str):
                continue
            suffix = name[len(prefix):] if name.startswith(prefix) else ""
            numbered_component = re.fullmatch(r"g\d+", suffix) is not None
            if name not in semantic_names and not numbered_component:
                continue
            try:
                geom_id = int(model.geom_name2id(name))
            except (KeyError, ValueError):
                continue
            if geom_id < 0:
                continue
            # Exclude mesh visuals and fixture-region helper geoms even if
            # they share the native handle prefix.
            if model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
                names.append(name)
        if not names:
            raise RuntimeError(f"Native drawer handle contact geoms not found under {prefix}")

        # The handle object's model root is the body shared by its component
        # geoms; report this native object identity with the region-frame fact.
        body_id = int(model.geom_bodyid[model.geom_name2id(names[0])])
        body_name = model.body_id2name(body_id)
        self._handle_geometry_cache = (names, region_name, region_id, (body_id, body_name))
        return self._handle_geometry_cache

    def _state_vector(self):
        env = self._native
        drawer = env.drawer
        proprio = np.asarray(self._native_obs["robot0_proprio-state"], dtype=np.float32).ravel()
        body_pos = np.asarray(env.sim.data.get_body_xpos(drawer.root_body), dtype=np.float32).ravel()
        body_quat = np.asarray(env.sim.data.get_body_xquat(drawer.root_body), dtype=np.float32).ravel()
        _, handle_name, geom_id, _ = self._handle_geometry()
        handle_pos = np.asarray(env.sim.data.get_geom_xpos(handle_name), dtype=np.float32).ravel()
        geom_rot = np.asarray(env.sim.data.geom_xmat[geom_id], dtype=np.float32).reshape(3, 3)
        # The first two rotation-matrix columns provide a continuous 6-D pose
        # encoding without quaternion sign ambiguity.
        handle_rot6 = geom_rot[:, :2].reshape(-1)
        joints = drawer.get_door_state(env)
        joint_state = np.asarray([joints[key] for key in sorted(joints)], dtype=np.float32)
        metrics = np.asarray([self._metrics[key] for key in METRICS], dtype=np.float32)
        return np.concatenate((proprio, body_pos, body_quat, handle_pos, handle_rot6,
                               joint_state, metrics)).astype(np.float32, copy=False)

    def _observation(self):
        return {
            "state": self._state_vector(),
            "phase_id": np.asarray([self._phase_id], dtype=np.int64),
        }

    @staticmethod
    def _satisfied(condition, metrics, native_success):
        if condition["type"] == "native_success":
            return bool(native_success)
        return metrics[condition["metric"]] >= float(condition["threshold"])

    def _advance(self, native_success):
        completed = []
        while self._satisfied(self.curriculum["leaves"][self._phase_id]["success_condition"],
                              self._metrics, native_success):
            if self._phase_id not in self._completed:
                self._completed.add(self._phase_id)
                completed.append(self._phase_id)
            if self._phase_id == len(self.curriculum["leaves"]) - 1:
                break
            self._phase_id += 1
        return completed

    def _info(self, *, phase_id, completed=(), native_reward=0.0,
              shaping_reward=0.0, phase_bonus=0.0, focus_success=False):
        current_success = bool(self._native._check_success())
        return {
            "is_success": current_success,
            "native_success": current_success,
            "episode_success": bool(self._episode_success),
            "focus_success": bool(focus_success),
            "phase_id": int(phase_id),
            "next_phase_id": int(self._phase_id),
            "phase_completed": bool(completed),
            "completed_phase_ids": list(completed),
            "metrics": dict(self._metrics),
            **self._metrics,
            "native_reward": float(native_reward),
            "shaping_reward": float(shaping_reward),
            "phase_bonus": float(phase_bonus),
            "episode_steps": int(self._steps),
            "frontier_replayed": False,
            "frontier_replay_count": 0,
            "frontier_replay_supported": self.frontier_replay_supported,
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Reset options cannot supply synthetic task or phase states")
        if self._pending_curriculum is not None:
            self.curriculum = self._pending_curriculum
            self.config = self._pending_config
            self._pending_curriculum = self._pending_config = None
            if self._focus_name not in {"root", *(leaf["name"] for leaf in self.curriculum["leaves"])}:
                self._focus_name = "root"
        if self._pending_focus is not None:
            self._focus_name, self._pending_focus = self._pending_focus, None

        if seed is not None:
            # Preserve the native RNG object because placement samplers and
            # Kitchen hard-reset constructors share its reference.
            self._native.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
        # Kitchen performs a fresh hard reset and recompiles its fixed native
        # scene. Refresh geom IDs once per episode, not on every policy step.
        self._handle_geometry_cache = None
        self._native_obs = self._unpack_reset(self._native.reset())
        self._steps = 0
        self._phase_id = 0
        self._completed = set()
        self._metrics = self._measure()
        self._episode_success = bool(self._native._check_success())
        # A predicate already true at reset cannot earn a crossing bonus.
        self._advance(self._episode_success)
        if self.training and self._focus_name != "root":
            focus_index = next((i for i, leaf in enumerate(self.curriculum["leaves"])
                                if leaf["name"] == self._focus_name), None)
            if focus_index is not None and focus_index in self._completed:
                # Let the selected head receive one native transition before
                # ending the focus, rather than silently training a later head.
                self._phase_id = focus_index
        return self._observation(), self._info(phase_id=self._phase_id)

    def step(self, action):
        phase_id = self._phase_id
        weights = self.curriculum["leaves"][phase_id]["reward"]
        before = dict(self._metrics)
        action = np.asarray(action, dtype=np.float64)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action shape {self.action_space.shape}, got {action.shape}")
        action = np.clip(action, self.action_space.low, self.action_space.high)
        self._native_obs, native_reward, native_done, _ = self._native.step(action)
        self._steps += 1
        self._metrics = self._measure()
        success = bool(self._native._check_success())
        self._episode_success |= success
        completed = self._advance(success)
        focus_index = next((i for i, leaf in enumerate(self.curriculum["leaves"])
                            if leaf["name"] == self._focus_name), None)
        # A metric predicate can already hold in the fresh native reset (for
        # example, the initial reach score can exceed a later threshold). Such
        # a predicate earns no reset bonus, but focusing that leaf should still
        # finish on its first transition instead of training the next phase.
        focus_success = (self.training and focus_index is not None
                         and focus_index in self._completed)
        terminated = bool(success or focus_success)

        gamma = float(self.config.get("gamma", 0.99))
        shaping = float(self.config.get("dense_reward_scale", 1.0)) * sum(
            float(weights[key]) * (gamma * (0.0 if terminated else self._metrics[key]) - before[key])
            for key in METRICS
        )
        bonus = sum(float(self.curriculum["leaves"][i]["reward"]["phase_bonus"])
                    for i in completed)
        if self.reward_mode == "sparse":
            reward, shaping, bonus = float(success), 0.0, 0.0
        elif self.reward_mode == "dense":
            # RoboCasa's native Kitchen.reward is sparse for these tasks too.
            reward, shaping, bonus = float(native_reward), 0.0, 0.0
        else:
            reward = float(weights["native"]) * float(native_reward) + shaping + bonus

        truncated = bool((native_done or self._steps >= self.max_episode_steps) and not terminated)
        return (self._observation(), float(reward), terminated, truncated,
                self._info(phase_id=phase_id, completed=completed,
                           native_reward=native_reward, shaping_reward=shaping,
                           phase_bonus=bonus, focus_success=focus_success))

    def close(self):
        self._native.close()


# Keep parity with the original robotics adapter name for any generic wrapper.
RoboticsEnv = RobocasaEnv
