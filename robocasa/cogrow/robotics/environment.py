"""Native robosuite Lift/Door with shared state observations and CoGrow phases.

The simulator, reset distribution, Panda/OSC_POSE controller and native success
predicate are unchanged. This is a privileged-state robotics protocol, not an
RGB RoboCasa or BEHAVIOR-1K reproduction. robosuite's default horizon is 1000;
the lightweight caller explicitly uses 300 control steps (15 seconds at 20Hz).

Sources (the installed robosuite 1.5.2 source is also exposed by get_prior):
https://github.com/ARISE-Initiative/robosuite/blob/v1.5.2/robosuite/environments/manipulation/lift.py
https://github.com/ARISE-Initiative/robosuite/blob/v1.5.2/robosuite/environments/manipulation/door.py
"""

from __future__ import annotations

from copy import deepcopy
import inspect

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import robosuite
from robosuite.controllers import load_composite_controller_config

from .planner import METRICS, validate_curriculum


TASKS = ("Lift", "Door")
MODALITIES = ("robot0_proprio-state", "object-state")


def _numeric_attributes(obj):
    """Snapshot controller/sensor numerical state, without simulator references."""
    return {key: deepcopy(value) for key, value in vars(obj).items()
            if value is None or isinstance(value, (np.ndarray, np.generic, float, int, bool, str))}


def _restore_attributes(obj, state):
    for key, value in state.items():
        setattr(obj, key, deepcopy(value))


class RoboticsEnv(gym.Env):
    """Three-head state interface; task success always uses _check_success().

Entry replay stores genuine reached simulator states. It retains the original
episode clock and controller/gripper memory. Only training focused on a leaf
after the first may sample these entries; root/first-leaf focus and evaluation
always start with native reset.
The supported configuration is fixed Panda OSC_POSE without interpolation.
"""

    metadata = {"render_modes": []}
    frontier_replay_supported = True

    def __init__(self, task, curriculum, config, reward_mode="curriculum", horizon=300,
                 training=True):
        super().__init__()
        if task not in TASKS or reward_mode not in {"curriculum", "dense", "sparse"}:
            raise ValueError("Use native Lift/Door and curriculum/dense/sparse rewards")
        validate_curriculum(curriculum)
        if curriculum["task"] != task:
            raise ValueError("The curriculum cannot change the native task")
        self.task = task
        self.curriculum = deepcopy(curriculum)
        self.config = deepcopy(config)
        self.reward_mode = reward_mode
        self.training = bool(training)
        self.max_episode_steps = int(horizon)
        self._pending_curriculum = None
        self._pending_config = None
        self._focus_name = "root"
        self._pending_focus = None
        self._entry_states = {}
        self._replay_count = 0
        controller = load_composite_controller_config(robot="Panda")
        if controller["body_parts"]["right"]["type"] != "OSC_POSE":
            raise ValueError("This protocol requires the native Panda OSC_POSE controller")
        self._native = robosuite.make(
            task, robots="Panda", controller_configs=controller,
            use_camera_obs=False, use_object_obs=True,
            has_renderer=False, has_offscreen_renderer=False, renderer="mujoco",
            control_freq=20, horizon=self.max_episode_steps, reward_scale=1.0,
            reward_shaping=True, hard_reset=False, seed=0,
        )
        low, high = self._native.action_spec
        self.action_space = spaces.Box(np.asarray(low, dtype=np.float32),
                                       np.asarray(high, dtype=np.float32), dtype=np.float32)
        self._phase_id = 0
        self._steps = 0
        self._completed = set()
        self._episode_success = False
        self._native_obs = self._native.reset()
        self._metrics = self._measure()
        self.observation_space = spaces.Dict({
            "state": spaces.Box(-np.inf, np.inf, shape=(self._state_vector().size,), dtype=np.float32),
            "phase_id": spaces.Box(0, 2, shape=(1,), dtype=np.int64),
        })

    @property
    def horizon(self):
        return self.max_episode_steps

    def native_reward_source(self):
        return inspect.getsource(type(self._native).reward)

    def get_prior(self):
        """Task facts and actual installed reward code; no designed phase order."""
        return {
            "environment": "robosuite", "version": robosuite.__version__, "task": self.task,
            "robot": "Panda", "controller": "OSC_POSE", "control_frequency": 20,
            "horizon": self.max_episode_steps, "native_default_horizon": 1000,
            "observation": {"modalities": list(MODALITIES), "added_for_all_methods": list(METRICS),
                            "state_size": self.observation_space["state"].shape[0], "pixels": False},
            "metric_facts": {
                "reach": "1-tanh(10*d), d in metres from native gripper grip site to cube centre (Lift) or handle site (Door)",
                "grasp": "Native _check_grasp: both Panda fingerpad groups contact the cube, or Door handle/handle_base; binary contact evidence, not guaranteed stable grasp",
                "goal": ("clip((cube centre z - table top z)/0.04,0,1); initial cube centre is above the table, so this can start near 0.5"
                         if self.task == "Lift" else "clip(door hinge qpos/0.3,0,1); signed opening angle in radians"),
            },
            "native_success_source": inspect.getsource(type(self._native)._check_success),
            "native_reward_source": self.native_reward_source(),
            "native_source_file": inspect.getsourcefile(type(self._native)),
            "frontier_replay_supported": self.frontier_replay_supported,
            "replay_scope": "Panda OSC_POSE, actual reached non-first-leaf entry states, training only, original elapsed time retained; root and first-leaf focus always use fresh native resets",
        }

    def set_curriculum(self, curriculum, config=None):
        """Apply at the next episode reset; do not teleport during a handoff."""
        validate_curriculum(curriculum)
        if curriculum["task"] != self.task:
            raise ValueError("Cannot change the native task")
        self._pending_curriculum = deepcopy(curriculum)
        self._pending_config = deepcopy(self.config if config is None else config)

    def set_focus(self, name="root"):
        curriculum = self._pending_curriculum or self.curriculum
        if name != "root" and name not in {leaf["name"] for leaf in curriculum["leaves"]}:
            raise ValueError("Focus must be root or an existing leaf name")
        if not self.training and name != "root":
            raise ValueError("Evaluation always executes the complete root task")
        self._pending_focus = name

    def _measure(self):
        env = self._native
        if self.task == "Lift":
            distance = env._gripper_to_target(gripper=env.robots[0].gripper,
                target=env.cube.root_body, target_type="body", return_distance=True)
            grasp = env._check_grasp(gripper=env.robots[0].gripper, object_geoms=env.cube)
            goal = (env.sim.data.body_xpos[env.cube_body_id][2] - env.model.mujoco_arena.table_offset[2]) / 0.04
        else:
            distance = np.linalg.norm(env._gripper_to_handle)
            grasp = env._check_grasp(gripper=env.robots[0].gripper,
                object_geoms=[env.door.naming_prefix + name for name in ("handle", "handle_base")])
            goal = env.sim.data.qpos[env.hinge_qpos_addr] / 0.3
        return {"reach": float(np.clip(1 - np.tanh(10 * distance), 0, 1)),
                "grasp": float(bool(grasp)), "goal": float(np.clip(goal, 0, 1))}

    def _state_vector(self):
        # Native proprioception/object state plus exactly the same measured
        # contact/geometric features for PPO-native, PPO-dense and both CoGrow variants.
        return np.concatenate([*(np.asarray(self._native_obs[k]).ravel() for k in MODALITIES),
                               np.asarray([self._metrics[k] for k in METRICS])]).astype(np.float32)

    def _observation(self):
        return {"state": self._state_vector(), "phase_id": np.asarray([self._phase_id], dtype=np.int64)}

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

    def _info(self, *, phase_id, completed=(), native_reward=0.0, shaping_reward=0.0,
              phase_bonus=0.0, focus_success=False, replayed=False):
        return {"is_success": bool(self._native._check_success()),
                "episode_success": self._episode_success, "focus_success": bool(focus_success),
                "phase_id": phase_id, "next_phase_id": self._phase_id,
                "phase_completed": bool(completed), "completed_phase_ids": list(completed),
                "metrics": dict(self._metrics), **self._metrics,
                "native_reward": float(native_reward), "shaping_reward": float(shaping_reward),
                "phase_bonus": float(phase_bonus), "episode_steps": self._steps,
                "frontier_replayed": bool(replayed), "frontier_replay_count": self._replay_count,
                "frontier_replay_supported": self.frontier_replay_supported}

    def _remember_entry(self):
        if (not self.training or self._episode_success or self._phase_id == 0
                or self._steps >= self.max_episode_steps or self._native.done):
            return
        name = self.curriculum["leaves"][self._phase_id]["name"]
        bank = self._entry_states.setdefault(name, [])
        bank.append(self.get_state())
        del bank[:-32]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options:
            raise ValueError("Reset options cannot supply synthetic task/phase states")
        if self._pending_curriculum is not None:
            if self.curriculum != self._pending_curriculum:
                # An entry reached under old prerequisites is not evidence that
                # a revised curriculum has been completed. Reward-only rewrites
                # also start a fresh bank, matching the revision boundary.
                self._entry_states.clear()
            self.curriculum, self.config = self._pending_curriculum, self._pending_config
            self._pending_curriculum = self._pending_config = None
            if self._focus_name not in {"root", *(leaf["name"] for leaf in self.curriculum["leaves"])}:
                self._focus_name = "root"
        if self._pending_focus is not None:
            self._focus_name, self._pending_focus = self._pending_focus, None
        replayed = False
        bank = [entry for entry in self._entry_states.get(self._focus_name, [])
                if entry["steps"] < self.max_episode_steps and not entry["native_clock"]["done"]]
        focus_index = next((i for i, leaf in enumerate(self.curriculum["leaves"])
                            if leaf["name"] == self._focus_name), -1)
        probability = float(self.config.get("frontier_reset_probability", 0.0))
        if self.training and focus_index > 0 and bank and self.np_random.random() < probability:
            self.set_state(bank[int(self.np_random.integers(len(bank)))])
            self._replay_count += 1
            replayed = True
        else:
            if seed is not None:
                # Mutate in place: placement samplers retain references to this RNG.
                self._native.rng.bit_generator.state = np.random.default_rng(seed).bit_generator.state
            self._native_obs = self._native.reset()
            self._steps, self._phase_id = 0, 0
            self._completed = set()
            self._episode_success = bool(self._native._check_success())
            self._metrics = self._measure()
            # Already-satisfied predicates at reset receive no crossing bonus.
            self._advance(self._episode_success)
            self._remember_entry()
        return self._observation(), self._info(phase_id=self._phase_id, replayed=replayed)

    def step(self, action):
        phase_id = self._phase_id
        weights = self.curriculum["leaves"][phase_id]["reward"]
        before = self._metrics
        self._native_obs, native_dense, native_done, _ = self._native.step(
            np.clip(np.asarray(action, dtype=np.float64), self.action_space.low, self.action_space.high))
        self._steps += 1
        self._metrics = self._measure()
        success = bool(self._native._check_success())
        self._episode_success |= success
        completed = self._advance(success)
        focus_success = (self.training and self._focus_name != "root"
                         and any(self.curriculum["leaves"][i]["name"] == self._focus_name for i in completed))
        terminated = success or focus_success
        gamma = float(self.config.get("gamma", 0.99))
        # True terminal states have zero continuation potential. Time-limit
        # truncations retain the next-state potential for value bootstrapping.
        shaping = float(self.config.get("dense_reward_scale", 0.01)) * sum(
            float(weights[k]) * (gamma * (0.0 if terminated else self._metrics[k]) - before[k])
            for k in METRICS)
        bonus = sum(float(self.curriculum["leaves"][i]["reward"]["phase_bonus"]) for i in completed)
        if self.reward_mode == "sparse":
            reward, shaping, bonus = float(success), 0.0, 0.0
        elif self.reward_mode == "dense":
            reward, shaping, bonus = float(native_dense), 0.0, 0.0
        else:
            reward = float(weights["native"]) * float(native_dense) + shaping + bonus
        if self._phase_id != phase_id and not success:
            self._remember_entry()
        truncated = bool((native_done or self._steps >= self.max_episode_steps) and not terminated)
        return self._observation(), float(reward), bool(terminated), truncated, self._info(
            phase_id=phase_id, completed=completed, native_reward=native_dense,
            shaping_reward=shaping, phase_bonus=bonus, focus_success=focus_success)

    def get_state(self):
        """Capture actual simulator, model placement, controller and sensor state.

        robosuite.sim.get_state alone omits ctrl/warmstart and Door model poses.
        These snapshots are Python/pickle values, not fabricated geometric states.
        """
        env = self._native
        sim = env.sim
        state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(mujoco.mj_stateSize(sim.model._model, state_spec))
        mujoco.mj_getState(sim.model._model, sim.data._data, integration, state_spec)
        robots = []
        for robot in env.robots:
            controllers = {}
            for name, controller in robot.part_controllers.items():
                if (getattr(controller, "interpolator_pos", None) is not None
                        or getattr(controller, "interpolator_ori", None) is not None):
                    raise NotImplementedError("Entry replay supports the native non-interpolated Panda controller")
                controllers[name] = _numeric_attributes(controller)
            robots.append({"controllers": controllers,
                           "grippers": {name: np.copy(gripper.current_action) for name, gripper in robot.gripper.items()},
                           "buffers": {name: deepcopy(value) for name, value in vars(robot).items() if name.startswith("recent_")}})
        return {"task": self.task, "integration": integration,
                "body_pos": np.copy(sim.model.body_pos), "body_quat": np.copy(sim.model.body_quat),
                "robots": robots, "native_rng": deepcopy(env.rng.bit_generator.state),
                "native_clock": {name: getattr(env, name) for name in ("cur_time", "timestep", "done")},
                "observables": {name: _numeric_attributes(sensor) for name, sensor in env._observables.items()},
                "obs_cache": deepcopy(env._obs_cache), "native_obs": deepcopy(self._native_obs),
                "phase_name": self.curriculum["leaves"][self._phase_id]["name"],
                "completed_names": [self.curriculum["leaves"][i]["name"] for i in self._completed],
                "steps": self._steps, "episode_success": self._episode_success,
                "metrics": dict(self._metrics)}

    def set_state(self, state):
        """Restore an actual entry. No controller reset that discards its memory."""
        if state["task"] != self.task:
            raise ValueError("Cannot replay states across native tasks")
        names = [leaf["name"] for leaf in self.curriculum["leaves"]]
        if state["phase_name"] not in names:
            raise ValueError("Entry belongs to a removed phase; collect a real new entry")
        env, sim = self._native, self._native.sim
        sim.model.body_pos[:] = state["body_pos"]
        sim.model.body_quat[:] = state["body_quat"]
        mujoco.mj_setState(sim.model._model, sim.data._data, state["integration"], mujoco.mjtState.mjSTATE_INTEGRATION)
        sim.forward()
        # forward recomputes derived state; restore saved warm-start/integration
        # variables afterwards so it does not silently change the next rollout.
        mujoco.mj_setState(sim.model._model, sim.data._data, state["integration"], mujoco.mjtState.mjSTATE_INTEGRATION)
        for robot, saved in zip(env.robots, state["robots"]):
            for name, controller_state in saved["controllers"].items():
                _restore_attributes(robot.part_controllers[name], controller_state)
            for name, value in saved["grippers"].items():
                robot.gripper[name].current_action = np.copy(value)
            for name, value in saved["buffers"].items():
                setattr(robot, name, deepcopy(value))
        env.rng.bit_generator.state = deepcopy(state["native_rng"])
        for name, value in state["native_clock"].items():
            setattr(env, name, value)
        for name, sensor_state in state["observables"].items():
            _restore_attributes(env._observables[name], sensor_state)
        env._obs_cache = deepcopy(state["obs_cache"])
        self._native_obs = deepcopy(state["native_obs"])
        self._phase_id = names.index(state["phase_name"])
        self._completed = {names.index(name) for name in state["completed_names"] if name in names}
        self._steps, self._episode_success = state["steps"], state["episode_success"]
        self._metrics = dict(state["metrics"])
        return self._observation()

    def close(self):
        self._native.close()
