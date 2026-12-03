"""Two additional native appliance tasks; unchanged physics and task predicates.

The state schema and shared initial potential match the retained microwave study.
Coffee uses the first native start-button geometry in sorted order as its geometric
target. Native success and contact still cover every native start button.
"""
from copy import deepcopy
import inspect
import numpy as np
import robocasa
import robosuite

from .environment import MODALITIES, LAYOUT_AND_STYLE_IDS, OBJECT_REGISTRIES, NATIVE_CONTROL_FREQUENCY
from .informed_environment import InformedRobocasaEnv
from .informed_planner import ACTION_GROUPS
from .planner import METRICS as STATE_METRICS
from .frontier_environment import FrontierReplayMixin
from . import button_planner


class ButtonRobocasaEnv(InformedRobocasaEnv):
    supported_tasks = ("TurnOffMicrowave", "StartCoffeeMachine")

    def _fixture(self):
        return (self._native.microwave if self.task == "TurnOffMicrowave"
                else self._native.coffee_machine)

    def _handle_geometry(self):
        if self._handle_geometry_cache is None:
            fixture = self._fixture()
            names = ([fixture.naming_prefix + "stop_button"]
                     if self.task == "TurnOffMicrowave" else
                     sorted(fixture.naming_prefix + n for n in fixture._start_button_names))
            sim = self._native.sim
            ids = [int(sim.model.geom_name2id(n)) for n in names]
            if any(i < 0 or not (sim.model.geom_contype[i] or sim.model.geom_conaffinity[i]) for i in ids):
                raise RuntimeError("Expected native contact-enabled button geometries")
            body = int(sim.model.geom_bodyid[ids[0]])
            self._handle_geometry_cache = (names, names[0], ids[0],
                                          (body, sim.model.body_id2name(body)))
        return self._handle_geometry_cache

    def _geometry(self):
        env, fixture = self._native, self._fixture()
        sim = env.sim
        _, _, gid, _ = self._handle_geometry()
        site = sim.model.site_name2id(env.robots[0].gripper['right'].important_sites['grip_site'])
        grip, button = np.array(sim.data.site_xpos[site]), np.array(sim.data.geom_xpos[gid])
        rotation = np.asarray(sim.data.site_xmat[site]).reshape(3, 3)
        body = sim.model.body_name2id(fixture.root_body)
        # Fixture-forward geometry is auxiliary shaping, not a collision normal.
        outward = -np.asarray(sim.data.body_xmat[body]).reshape(3, 3)[:, 1]
        front = button + float(self.config.get('front_offset', .12)) * outward
        eef = np.asarray(sim.data.site_xpos[env.robots[0].eef_site_id['right']])
        return dict(grip=grip, handle=button, rotation=rotation, outward=outward,
                    front=front, distance=float(np.linalg.norm(grip-button)),
                    front_distance=float(np.linalg.norm(grip-front)),
                    native_eef_distance=float(np.linalg.norm(eef-button)))

    def _measure(self):
        env, fixture = self._native, self._fixture()
        geometry = self._geometry()
        names, _, _, _ = self._handle_geometry()
        gripper = env.robots[0].gripper['right']
        on = bool(fixture.get_state()['turned_on'])
        target = not on if self.task == 'TurnOffMicrowave' else on
        scale = float(self.config.get('distance_scale', .5))
        metrics = dict(reach=float(1-np.tanh(10*geometry['distance'])),
                    grasp=float(bool(env._check_grasp(gripper=gripper, object_geoms=names))),
                    goal=float(target), reach_long=float(np.exp(-geometry['distance']/scale)),
                    front=float(np.exp(-geometry['front_distance']/scale)),
                    align=float(np.clip(.5*(1+np.dot(geometry['rotation'][:, 2], -geometry['outward'])), 0, 1)),
                    contact=float(any(env.check_contact(gripper, n) for n in names)))
        from .optimization import add_task_metrics
        return add_task_metrics(self, metrics, geometry)

    def _state_vector(self):
        env, fixture = self._native, self._fixture()
        _, _, gid, _ = self._handle_geometry()
        rotation = np.asarray(env.sim.data.geom_xmat[gid]).reshape(3, 3)
        return np.concatenate((np.asarray(self._native_obs['robot0_proprio-state']).ravel(),
            np.asarray(env.sim.data.get_body_xpos(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.get_body_xquat(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.geom_xpos[gid]).ravel(), rotation[:, :2].reshape(-1),
            [float(bool(fixture.get_state()['turned_on']))],
            [self._metrics[k] for k in STATE_METRICS])).astype(np.float32)

    def _info(self, **kwargs):
        info = super()._info(**kwargs)
        info['diagnostics'].update(native_eef_button_distance_m=self._geometry()['native_eef_distance'],
                                   appliance_on=float(self._fixture().get_state()['turned_on']))
        return info

    def get_prior(self):
        env, fixture = self._native, self._fixture()
        names, target, _, _ = self._handle_geometry()
        return dict(environment='RoboCasa', version=robocasa.__version__,
            robosuite_version=robosuite.__version__, task=self.task,
            protocol_version='robocasa_buttons_v1_20261109', robot='PandaOmron',
            controller=deepcopy(self._controller_config), action_dimension=12,
            action_space_low=self.action_space.low.tolist(), action_space_high=self.action_space.high.tolist(),
            control_frequency=NATIVE_CONTROL_FREQUENCY, horizon=self.horizon,
            native_registry_horizon=self._registry_horizon, native_hard_reset=bool(env.hard_reset),
            scene_subset=dict(layout_and_style_ids=[list(x) for x in LAYOUT_AND_STYLE_IDS],
                object_registries=list(OBJECT_REGISTRIES), generative_textures=None,
                scope='fixed native scene pair; privileged-state subset'),
            observation=dict(modalities=list(MODALITIES), state_size=88, pixels=False,
                added_for_all_methods=['fixture pose', 'target button pose', 'native on/off', *STATE_METRICS]),
            metric_facts=dict(reach='1-tanh(10*grip-site/target-button distance in metres)',
                grasp='native two-finger grasp check on native button geometries; not required for success',
                goal='native off state' if self.task == 'TurnOffMicrowave' else 'native on state',
                target_button=target, all_native_buttons=names,
                target_rule='first lexicographically sorted native button',
                native_success='Original native predicate, including native gripper retreat. Goal alone is not success.'),
            geometry_library=dict(reach_long='exp(-distance/distance_scale)',
                front='exp(-distance to button + front_offset*fixture_front / distance_scale)',
                align='(1+dot(gripper local +z, -fixture_front))/2',
                contact='any native gripper contact with target button geometries',
                axes='fixture_front is root body local -y; auxiliary direction, not an asserted button-surface normal',
                reward_only='extra four metrics are reward/planner telemetry, not extra actor inputs'),
            action_semantics=dict(slices={k:list(v) for k,v in ACTION_GROUPS.items()},
                translation='base-frame delta position, +/-1 maps to +/-0.05 m',
                rotation='base-frame delta rotation, +/-1 maps to +/-0.5 radians',
                gripper='positive closes, negative opens', base='native planar velocity and yaw',
                torso='native torso delta', mode='desired versus achieved goal updates',
                source=inspect.getsource(type(env.robots[0].composite_controller).set_goal)),
            input_preprocessing='Same informed 88-D unit scaling and relative geometry for all methods',
            native_success_source=inspect.getsource(type(env)._check_success),
            native_reward_source=self.native_reward_source(),
            native_fixture_update_source=inspect.getsource(type(fixture).update_state),
            native_button_distance_source=inspect.getsource(type(fixture).gripper_button_far),
            native_source_file=inspect.getsourcefile(type(env)), frontier_replay_supported=False,
            reset_policy='fresh native hard reset for every episode', native_success_credit=dict(enabled=False))


class ButtonFrontierRobocasaEnv(FrontierReplayMixin, ButtonRobocasaEnv):
    PRESERVE_LIVE_FRESH_STREAM = True

    def _frontier_fixture(self):
        return self._fixture()

    def _capture_fixture_runtime(self):
        return {'turned_on': bool(self._fixture()._turned_on)}

    def _restore_fixture_runtime(self, state):
        if set(state) != {'turned_on'} or type(state['turned_on']) is not bool:
            raise RuntimeError('Captured appliance on/off state required')
        self._fixture()._turned_on = state['turned_on']

    def set_curriculum(self, curriculum, config=None):
        button_planner.validate_curriculum(curriculum)
        if curriculum['task'] != self.task:
            raise ValueError('Cannot change native task')
        cfg = deepcopy(self.config if config is None else config)
        button_planner.validate_controls({k:v for k,v in cfg.items() if k in button_planner.CONTROL_KEYS}, replay_supported=True)
        if set(cfg.get('phase_action_stds', {})) - {leaf['name'] for leaf in curriculum['leaves']}:
            raise ValueError('Phase std overrides must refer to current leaves')
        self._pending_curriculum, self._pending_config = deepcopy(curriculum), cfg

    def get_prior(self):
        prior = super().get_prior()
        prior['protocol_version'] = 'robocasa_buttons_frontier_v1_20261109'
        prior['frontier_replay']['fixture_runtime'] = 'Native appliance on/off state captured and restored with actual entries'
        prior['frontier_replay']['fresh_stream'] = 'Live fresh-reset RNG preserved across replay branches'
        return prior
