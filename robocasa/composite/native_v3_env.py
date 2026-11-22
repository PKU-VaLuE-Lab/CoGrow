"""Fix mesh-handle lookup and gate closure shaping on native prerequisites.

Independent of v2 runs. Actions, resets, horizons and native success are inherited.
Both experimental arms must use this same class and metric library.
"""
import inspect
import numpy as np
from native_v2_env import NativeV2Env, TASKS, REWARD_KEYS, HANDOFF_KEYS, root_spec, strong_spec


class NativeV3Env(NativeV2Env):
    def _record_reset_geometry(self):
        super()._record_reset_geometry()
        self._base_start = np.asarray(self.obs['robot0_base_pos']).copy()
        found = {side for side, _ in self._handle_ids}
        # cabinets.py names panels <cab>_<side>_door; CabinetPanel._add_handle
        # names their handle <panel>_handle. Mesh Handle models use reg_main,
        # not the bar/knob model's handle geom (handles.py + model.xml).
        for side, door in (('left', 'left_door'), ('right', 'right_door'), ('door', 'door')):
            if side in found:
                continue
            name = f'{self.native.cab.name}_{door}_handle_reg_main'
            try:
                geom_id = self.native.sim.model.geom_name2id(name)
            except (ValueError, KeyError):
                continue
            if geom_id >= 0:
                self._handle_ids.append((side, geom_id))

    def measure(self):
        metrics = super().measure()
        # Keep ungated geometry visible for diagnosis and policy observations.
        # These raw diagnostic keys are intentionally outside REWARD_KEYS.
        metrics['raw_handle_reach'] = metrics['handle_reach']
        metrics['raw_door_close'] = metrics['door_close']
        metrics['handle_count'] = float(len(self._handle_ids))
        if self.task == 'PrepareCoffee':
            # Closing the cabinet is absent from native PrepareCoffee success.
            metrics['handle_reach'] = metrics['door_close'] = 0.
        else:
            gate = metrics['objects_done']
            for key in ('handle_reach', 'door_close', 'finish'):
                metrics[key] *= gate
        return metrics

    def step(self, action):
        obs,reward,terminated,truncated,info = super().step(action)
        info['diagnostics'] = dict(base_displacement=float(np.linalg.norm(
            np.asarray(self.obs['robot0_base_pos'])-self._base_start)))
        return obs,reward,terminated,truncated,info

    def prior(self):
        prior = super().prior()
        prior.update(feature_version='native_v3',
                     base_feature_source=inspect.getsource(NativeV2Env),
                     closure_shaping='Toast/Tea only after done1 and done2; absent for Coffee',
                     handle_geometry='native handle geom, falling back to mesh handle reg_main',
                     diagnostic_only=['raw_handle_reach', 'raw_door_close', 'handle_count'])
        return prior
