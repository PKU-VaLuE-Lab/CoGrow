"""Training-only replay of this worker's physically reached phase entries.

This is a separately versioned sampling extension, not the frozen fresh-reset
protocol. No file/state import interface is provided. Native root evaluation,
actions, observations, physics, success and the elapsed episode clock are kept.
"""
from copy import copy, deepcopy
import json

import gymnasium as gym
import mujoco
import numpy as np

from cogrow.robotics.environment import RoboticsEnv as StateHelpers
from .mechanics_environment import MechanicsRobocasaEnv
from .informed_planner import validate_curriculum
from .frontier_planner import CONTROL_KEYS, validate_controls


class FrontierReplayMixin:
    """Replay lifecycle shared by task adapters, with explicit fixture hooks."""
    frontier_replay_supported = True
    # Keep the existing drawer adapter's reset-stream semantics. New adapters
    # can preserve the live fresh stream until an actual replay replaces it.
    PRESERVE_LIVE_FRESH_STREAM = False
    # Full compiled kitchen models are about 0.45 GB each. Bound the TOTAL bank,
    # not each leaf's bank. Each entry owns one exact immutable model snapshot.
    MAX_ENTRIES = 4

    def __init__(self, *args, **kwargs):
        self._entries = []
        self._replay_count = self._entry_count = 0
        self._episode_replayed = False
        self._fresh_rng = self._fresh_numpy = None
        super().__init__(*args, **kwargs)

    def _frontier_fixture(self):
        return self._native.drawer

    def _capture_fixture_runtime(self):
        return {}

    def _restore_fixture_runtime(self, state):
        if state:
            raise RuntimeError('Unexpected fixture runtime fields for this adapter')

    @staticmethod
    def _validate_replay_config(config):
        validate_controls({'frontier_reset_probability':
                           config.get('frontier_reset_probability', 0.)},
                          replay_supported=True)

    def set_curriculum(self, curriculum, config=None):
        validate_curriculum(curriculum)
        if curriculum['task'] != self.task:
            raise ValueError('Cannot change the native task')
        cfg = deepcopy(self.config if config is None else config)
        validate_controls({k:v for k,v in cfg.items() if k in CONTROL_KEYS},
                          replay_supported=True)
        self._pending_curriculum, self._pending_config = deepcopy(curriculum), cfg

    @staticmethod
    def _entry_signature(curriculum, config, name):
        """Reward/focus changes retain entries; changed predicates invalidate."""
        names = [leaf['name'] for leaf in curriculum['leaves']]
        if name not in names or names.index(name) == 0:
            return None
        prefix = [dict(name=leaf['name'], condition=leaf['success_condition'])
                  for leaf in curriculum['leaves'][:names.index(name)+1]]
        metrics = {row['condition'].get('metric') for row in prefix}
        calibration = {}
        if metrics & {'reach_long', 'front'}:
            calibration['distance_scale'] = config.get('distance_scale', .5)
        if 'front' in metrics:
            calibration['front_offset'] = config.get('front_offset', .12)
        return json.dumps(dict(task=curriculum['task'], prefix=prefix,
                               calibration=calibration), sort_keys=True)

    def _remember_entry(self):
        if (not self.training or self._phase_id == 0 or self._episode_success
                or self._steps <= 0 or self._steps >= self.horizon or self._native.done):
            return
        # Only called after a real native step crosses into a later leaf. Never
        # capture fresh resets, restored entries, terminal tasks or synthetic poses.
        if len(self._entries) >= self.MAX_ENTRIES:
            del self._entries[0]
        native = self._native
        state = StateHelpers.get_state(self)
        self._entries.append(dict(
            state=state, model=copy(native.sim.model._model),
            data=copy(native.sim.data._data), xml=native.sim.model.get_xml(),
            meta=deepcopy(native.get_ep_meta()), fixture=self._frontier_fixture().name,
            fixture_runtime=deepcopy(self._capture_fixture_runtime()),
            numpy_rng=deepcopy(np.random.get_state()), action=self._last_action.copy(),
            model_bytes=int(mujoco.mj_sizeModel(native.sim.model._model)),
            signature=self._entry_signature(self.curriculum, self.config, state['phase_name'])))
        self._entry_count += 1

    def _restore_entry(self, entry):
        """Exact native lifecycle checked against contact-to-success continuation."""
        from robosuite.utils.binding_utils import MjSim
        native = self._native
        native.set_ep_meta(deepcopy(entry['meta']))
        original_initialize = native._initialize_sim
        try:
            # Rebuild native Python fixture/controller references for this scene.
            native.reset()
            def initialize_captured_model(xml_string=None):
                native.sim = MjSim(copy(entry['model']))
                native.sim.forward()
                native.initialize_time(native.control_freq)
            native._initialize_sim = initialize_captured_model
            native.reset_from_xml_string(entry['xml'])
            self._handle_geometry_cache = None
            if self._frontier_fixture().name != entry['fixture']:
                raise RuntimeError('Native target changed on entry restoration')
            self._restore_fixture_runtime(deepcopy(entry['fixture_runtime']))
            StateHelpers.set_state(self, entry['state'])
            # Keep solver/contact/derived caches, not only qpos/qvel. Copy after
            # set_state's forward(), which otherwise changes the continuation.
            native.sim.data._data = copy(entry['data'])
            self._last_action = entry['action'].copy()
            np.random.set_state(deepcopy(entry['numpy_rng']))
            # Reward-only metric calibration may have changed since capture.
            self._metrics = self._measure()
        finally:
            native._initialize_sim = original_initialize
            native.unset_ep_meta()

    def frontier_status(self):
        names = [leaf['name'] for leaf in self.curriculum['leaves']]
        return dict(entries_by_phase={name:sum(e['state']['phase_name'] == name
                                               for e in self._entries) for name in names},
                    entries=len(self._entries), capacity=self.MAX_ENTRIES,
                    captured_total=self._entry_count, replayed_total=self._replay_count,
                    compiled_model_bytes=sum(e['model_bytes'] for e in self._entries),
                    source='this worker only; actual native transition phase entries')

    def _frontier_info(self, info):
        info.update(frontier_replayed=self._episode_replayed,
                    frontier_replay_count=self._replay_count,
                    frontier_entries=len(self._entries))
        info['diagnostics']['frontier_episode'] = float(self._episode_replayed)
        return info

    def _info(self, **kwargs):
        return self._frontier_info(super()._info(**kwargs))

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError('Reset options cannot supply states')
        gym.Env.reset(self, seed=seed)
        if self._pending_curriculum is not None:
            self.curriculum, self.config = self._pending_curriculum, self._pending_config
            self._pending_curriculum = self._pending_config = None
            self._entries = [e for e in self._entries if e['signature'] ==
                self._entry_signature(self.curriculum, self.config, e['state']['phase_name'])]
            if self._focus_name not in {'root', *(leaf['name'] for leaf in self.curriculum['leaves'])}:
                self._focus_name = 'root'
        if self._pending_focus is not None:
            self._focus_name, self._pending_focus = self._pending_focus, None
        eligible = [e for e in self._entries if e['state']['phase_name'] == self._focus_name
                    and e['state']['steps'] < self.horizon and not e['state']['native_clock']['done']]
        previous_was_replayed = self._episode_replayed
        self._episode_replayed = False
        if (self.training and self._focus_name != 'root' and eligible
                and self.np_random.random() < self.config.get('frontier_reset_probability', 0.)):
            entry = eligible[int(self.np_random.integers(len(eligible)))]
            if self.PRESERVE_LIVE_FRESH_STREAM and not previous_was_replayed:
                # Preserve all RNG consumption during the actual fresh episode,
                # not just the stream position at that episode's initial reset.
                self._fresh_rng = deepcopy(self._native.rng.bit_generator.state)
                self._fresh_numpy = deepcopy(np.random.get_state())
            self._restore_entry(entry)
            self._episode_replayed = True
            self._replay_count += 1
            return self._observation(), self._info(phase_id=self._phase_id)
        # Replaying a branch rewinds its RNG. Keep a separate fresh-reset stream
        # so repeated branch training does not repeatedly draw the same next world.
        if self._fresh_rng is not None and (
                not self.PRESERVE_LIVE_FRESH_STREAM or previous_was_replayed):
            self._native.rng.bit_generator.state = deepcopy(self._fresh_rng)
            np.random.set_state(deepcopy(self._fresh_numpy))
        self._last_action = np.zeros(12)
        result = super().reset(seed=seed, options=options)
        self._fresh_rng = deepcopy(self._native.rng.bit_generator.state)
        self._fresh_numpy = deepcopy(np.random.get_state())
        return result

    def step(self, action):
        previous = self._phase_id
        obs, reward, terminated, truncated, info = super().step(action)
        if self._phase_id > previous:
            self._remember_entry()
        return obs, reward, terminated, truncated, self._frontier_info(info)

    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'robocasa_frontier_v3'
        prior['frontier_replay_supported'] = True
        prior['reset_policy'] = (
            'All root/first-leaf training and all development/test episodes use fresh native resets. '
            'Optional non-first-leaf training replays only this worker\'s actually reached entries; '
            'original elapsed time retained. Empty banks fall back to fresh reset.')
        prior['frontier_replay'] = dict(capacity_per_worker=self.MAX_ENTRIES,
            initial_probability=0., source='current learner native transitions only',
            invalidation='changed phase names, completion predicates or their metric calibration',
            retained='reward-only edits and focus changes with unchanged predicates',
            snapshot='exact native compiled model, simulator, controller, sensor, RNG and clock',
            budget='every continuation action counts; replay does not renew the horizon',
            scope='training-sampling method extension; not the frozen no-replay protocol')
        return prior

    def close(self):
        self._entries.clear()
        super().close()


class FrontierRobocasaEnv(FrontierReplayMixin, MechanicsRobocasaEnv):
    """Existing drawer interface with the shared replay lifecycle."""
