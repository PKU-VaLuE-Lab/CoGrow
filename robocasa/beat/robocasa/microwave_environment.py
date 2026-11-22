"""Native TurnOnMicrowave with the same informed learner/reward controls.

The target-specific pose/state fields replace the drawer fields, keeping 88
state values and 12 physical actions. No native task/reset/controller is patched.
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


class MicrowaveRobocasaEnv(InformedRobocasaEnv):
    supported_tasks = ("TurnOnMicrowave",)

    def _handle_geometry(self):
        if self._handle_geometry_cache is None:
            env = self._native
            name = env.microwave.naming_prefix + "start_button"
            gid = int(env.sim.model.geom_name2id(name))
            if gid < 0 or not (env.sim.model.geom_contype[gid] or env.sim.model.geom_conaffinity[gid]):
                raise RuntimeError("Native start button must be a contact geometry")
            body = int(env.sim.model.geom_bodyid[gid])
            self._handle_geometry_cache = ([name], name, gid,
                                            (body, env.sim.model.body_id2name(body)))
        return self._handle_geometry_cache

    def _geometry(self):
        env = self._native
        sim = env.sim
        _, _, gid, _ = self._handle_geometry()
        gripper = env.robots[0].gripper['right']
        site = sim.model.site_name2id(gripper.important_sites['grip_site'])
        grip = np.array(sim.data.site_xpos[site])
        button = np.array(sim.data.geom_xpos[gid])
        rotation = np.asarray(sim.data.site_xmat[site]).reshape(3, 3)
        # Native microwave button boxes have their thin pressing axis along y;
        # their exposed face is local -y (verified by the native smoke check).
        outward = -np.asarray(sim.data.geom_xmat[gid]).reshape(3, 3)[:, 1]
        front = button + float(self.config.get('front_offset', .12)) * outward
        eef = np.asarray(sim.data.site_xpos[env.robots[0].eef_site_id['right']])
        return dict(grip=grip, handle=button, outward=outward, front=front,
                    rotation=rotation, distance=float(np.linalg.norm(grip-button)),
                    front_distance=float(np.linalg.norm(grip-front)),
                    native_eef_distance=float(np.linalg.norm(eef-button)))

    def _measure(self):
        env = self._native
        g = self._geometry()
        scale = float(self.config.get('distance_scale', .5))
        geoms, name, _, _ = self._handle_geometry()
        gripper = env.robots[0].gripper['right']
        metrics = dict(
            reach=float(np.clip(1-np.tanh(10*g['distance']), 0, 1)),
            grasp=float(bool(env._check_grasp(gripper=gripper, object_geoms=geoms))),
            goal=float(bool(env.microwave.get_state()['turned_on'])),
            reach_long=float(np.exp(-g['distance']/scale)),
            front=float(np.exp(-g['front_distance']/scale)),
            align=float(np.clip(.5*(1+np.dot(g['rotation'][:, 2], -g['outward'])), 0, 1)),
            contact=float(bool(env.check_contact(gripper, name))))
        from .optimization import add_task_metrics
        return add_task_metrics(self, metrics, g)

    def _state_vector(self):
        env = self._native
        fixture = env.microwave
        _, name, gid, _ = self._handle_geometry()
        rotation = np.asarray(env.sim.data.geom_xmat[gid]).reshape(3, 3)
        return np.concatenate((
            np.asarray(self._native_obs['robot0_proprio-state']).ravel(),
            np.asarray(env.sim.data.get_body_xpos(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.get_body_xquat(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.get_geom_xpos(name)).ravel(),
            rotation[:, :2].reshape(-1),
            [float(bool(fixture.get_state()['turned_on']))],
            [self._metrics[key] for key in STATE_METRICS],
        )).astype(np.float32)

    def _info(self, **kwargs):
        info = super()._info(**kwargs)
        info['diagnostics'].update(
            native_eef_button_distance_m=self._geometry()['native_eef_distance'],
            microwave_on=self._metrics['goal'])
        return info

    def get_prior(self):
        env = self._native
        fixture = env.microwave
        _, button, _, _ = self._handle_geometry()
        return dict(
            environment='RoboCasa', version=robocasa.__version__,
            robosuite_version=robosuite.__version__, task=self.task,
            protocol_version='robocasa_informed_microwave_v1', robot='PandaOmron',
            controller=deepcopy(self._controller_config), action_dimension=12,
            action_space_low=self.action_space.low.tolist(), action_space_high=self.action_space.high.tolist(),
            control_frequency=NATIVE_CONTROL_FREQUENCY, horizon=self.horizon,
            native_registry_horizon=self._registry_horizon, native_hard_reset=bool(env.hard_reset),
            scene_subset=dict(layout_and_style_ids=[list(x) for x in LAYOUT_AND_STYLE_IDS],
                              object_registries=list(OBJECT_REGISTRIES), generative_textures=None,
                              scope='fixed native scene pair; not the visual or multi-scene benchmark'),
            observation=dict(modalities=list(MODALITIES), state_size=88, pixels=False,
                added_for_all_methods=['microwave fixture pose', 'start-button pose', 'native on/off state', *STATE_METRICS],
                change_from_drawer='Same field positions; microwave/button/on-off replace drawer/handle/open-fraction.'),
            metric_facts=dict(
                reach='1-tanh(10*grip-site/button-centre distance in metres)',
                grasp='native two-finger grasp check on start button; not required for success',
                goal='native microwave turned_on boolean; does not include the required retreat',
                fixture_name=fixture.name, button_geom=button,
                native_success='turned_on AND native eef-site/button distance >0.15 m'),
            geometry_library=dict(
                reach_long='exp(-grip-site/button distance / distance_scale), default scale .5 m',
                front='exp(-distance to button + front_offset*outward / distance_scale); default offset .12 m',
                align='(1+dot(gripper-site local +z, -button outward normal))/2',
                contact='native any-gripper/start-button collision; exactly the fixture press test',
                axes='button outward face is its geom local -y; no drawer slide axis is used',
                reward_only='extra four metrics are reward/planner telemetry, not extra actor inputs'),
            action_semantics=dict(
                slices={k:list(v) for k,v in ACTION_GROUPS.items()},
                translation='base-frame delta position; normalized +/-1 maps to +/-0.05 m',
                rotation='base-frame delta rotation; normalized +/-1 maps to +/-0.5 rad',
                gripper='positive closes and negative opens through native incremental grip control',
                base='native planar base velocity and yaw', torso='native torso position delta',
                mode='positive updates relative to desired goals; nonpositive uses achieved goals, not an enable mask',
                source=inspect.getsource(type(env.robots[0].composite_controller).set_goal)),
            input_preprocessing='Same informed 88-D unit scaling and relative target geometry, shared by every method',
            native_success_source=inspect.getsource(type(env)._check_success),
            native_reward_source=self.native_reward_source(),
            native_fixture_update_source=inspect.getsource(type(fixture).update_state),
            native_button_distance_source=inspect.getsource(type(fixture).gripper_button_far),
            native_source_file=inspect.getsourcefile(type(env)),
            frontier_replay_supported=False,
            reset_policy='fresh native hard reset for every episode; no state injection or replay',
            native_success_credit=dict(enabled=False))
