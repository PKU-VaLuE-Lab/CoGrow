"""Fresh-root native drawer / microwave-door transfer adapters.

All arms share the same observations and native action/physics/success interface.
No replay banks, state import, demonstrations, action masks or scripted means.
"""
from copy import deepcopy
import inspect
import re
import numpy as np
import robocasa
import robosuite

from .informed_environment import InformedRobocasaEnv
from .adaptive_planner import CONTROL_KEYS, validate_controls, validate_curriculum
from .environment import LAYOUT_AND_STYLE_IDS, OBJECT_REGISTRIES, NATIVE_CONTROL_FREQUENCY
from .planner import METRICS as STATE_METRICS


class FreshControlMixin:
    frontier_replay_supported = False

    def set_curriculum(self, curriculum, config=None):
        validate_curriculum(curriculum)
        if curriculum['task'] != self.task:
            raise ValueError('Cannot change the native task')
        cfg = deepcopy(self.config if config is None else config)
        validate_controls({k:v for k,v in cfg.items() if k in CONTROL_KEYS}, replay_supported=False)
        self._validate_replay_config(cfg)
        if set(cfg.get('phase_action_stds', {})) - {leaf['name'] for leaf in curriculum['leaves']}:
            raise ValueError('Phase controls must refer to current leaves')
        self._pending_curriculum, self._pending_config = deepcopy(curriculum), cfg

    def frontier_status(self):
        return dict(supported=False, entries=0, replays=0,
                    reset_policy='Every training and evaluation episode uses a fresh native hard reset')


class FreshDrawerEnv(FreshControlMixin, InformedRobocasaEnv):
    supported_tasks = ('OpenDrawer',)


class MicrowaveDoorEnv(FreshControlMixin, InformedRobocasaEnv):
    supported_tasks = ('OpenMicrowave', 'CloseMicrowave')

    def _fixture(self):
        return self._native.fxtr

    def _joint_state(self):
        fixture = self._fixture()
        values = fixture.get_joint_state(self._native, fixture.door_joint_names)
        if len(values) != 1:
            raise RuntimeError('This 88-D adapter requires the native single microwave hinge')
        return values

    def _handle_geometry(self):
        if self._handle_geometry_cache is not None:
            return self._handle_geometry_cache
        fixture, model = self._fixture(), self._native.sim.model
        prefix = fixture.name + '_door_handle_'
        semantic = {fixture.handle_name, fixture.handle_name+'_connector_top', fixture.handle_name+'_connector_bottom'}
        names = []
        for name in model.geom_names:
            if not isinstance(name, str): continue
            suffix = name[len(prefix):] if name.startswith(prefix) else ''
            if name in semantic or re.fullmatch(r'g\d+', suffix):
                gid = int(model.geom_name2id(name))
                if model.geom_contype[gid] or model.geom_conaffinity[gid]: names.append(name)
        if not names:
            raise RuntimeError('No native microwave handle collision geometry under '+prefix)
        region = prefix+'reg_main'
        if region not in model.geom_names:
            region = fixture.handle_name if fixture.handle_name in model.geom_names else names[0]
        gid = int(model.geom_name2id(region))
        body = int(model.geom_bodyid[model.geom_name2id(names[0])])
        self._handle_geometry_cache = (names, region, gid, (body, model.body_id2name(body)))
        return self._handle_geometry_cache

    def _geometry(self):
        env, fixture = self._native, self._fixture()
        sim = env.sim
        _, _, gid, _ = self._handle_geometry()
        site = sim.model.site_name2id(env.robots[0].gripper['right'].important_sites['grip_site'])
        grip, handle = np.array(sim.data.site_xpos[site]), np.array(sim.data.geom_xpos[gid])
        rotation = np.asarray(sim.data.site_xmat[site]).reshape(3,3)
        body = sim.model.body_name2id(fixture.root_body)
        outward = -np.asarray(sim.data.body_xmat[body]).reshape(3,3)[:,1]
        target_rotation = np.asarray(sim.data.geom_xmat[gid]).reshape(3,3)
        long_axis = target_rotation[:,np.argmax(sim.model.geom_size[gid])]
        front = handle + float(self.config.get('front_offset',.12))*outward
        return dict(grip=grip,handle=handle,rotation=rotation,outward=outward,long_axis=long_axis,
                    front=front,distance=float(np.linalg.norm(grip-handle)),
                    front_distance=float(np.linalg.norm(grip-front)))

    def _measure(self):
        geometry = self._geometry()
        env, gripper = self._native, self._native.robots[0].gripper['right']
        names, _, _, _ = self._handle_geometry()
        values = np.array(list(self._joint_state().values()), dtype=float)
        if not np.all(np.isfinite(values)): raise RuntimeError('Non-finite native hinge state')
        goal = float(np.clip(np.min(values if self.task=='OpenMicrowave' else 1-values),0,1))
        scale = float(self.config.get('distance_scale',.5))
        groups = [gripper.important_geoms['left_fingerpad'],gripper.important_geoms['right_fingerpad']]
        align = .5*(1+np.clip(np.dot(geometry['rotation'][:,2],-geometry['outward']),-1,1))
        align *= 1-abs(float(np.dot(geometry['rotation'][:,0],geometry['long_axis'])))
        reach_long = float(np.exp(-geometry['distance']/scale))
        return dict(reach=float(1-np.tanh(10*geometry['distance'])),
                    grasp=float(bool(env._check_grasp(gripper=gripper,object_geoms=names))), goal=goal,
                    reach_long=reach_long,front=float(np.exp(-geometry['front_distance']/scale)),
                    align=float(np.clip(align,0,1)),
                    contact=sum(bool(env.check_contact(group,names)) for group in groups)/2,
                    retreat=0.,task_progress=.4*reach_long+.6*goal)

    def _state_vector(self):
        env, fixture = self._native, self._fixture()
        _, _, gid, _ = self._handle_geometry()
        rotation = np.asarray(env.sim.data.geom_xmat[gid]).reshape(3,3)
        return np.concatenate((np.asarray(self._native_obs['robot0_proprio-state']).ravel(),
            np.asarray(env.sim.data.get_body_xpos(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.get_body_xquat(fixture.root_body)).ravel(),
            np.asarray(env.sim.data.geom_xpos[gid]).ravel(), rotation[:,:2].reshape(-1),
            list(self._joint_state().values()),[self._metrics[k] for k in STATE_METRICS])).astype(np.float32)

    def get_prior(self):
        env, fixture = self._native, self._fixture()
        names, region, _, _ = self._handle_geometry()
        return dict(environment='RoboCasa',version=robocasa.__version__,robosuite_version=robosuite.__version__,
            protocol_version='native_microwave_door_transfer_20261112',task=self.task,robot='PandaOmron',
            controller=deepcopy(self._controller_config),action_dimension=12,
            action_space_low=self.action_space.low.tolist(),action_space_high=self.action_space.high.tolist(),
            control_frequency=NATIVE_CONTROL_FREQUENCY,horizon=self.horizon,native_registry_horizon=self._registry_horizon,
            native_hard_reset=bool(env.hard_reset),frontier_replay_supported=False,
            reset_policy='Fresh native hard reset for every episode, for every arm; no replay bank',
            scene_subset=dict(layout_and_style_ids=[list(x) for x in LAYOUT_AND_STYLE_IDS],
                              object_registries=list(OBJECT_REGISTRIES),scope='Fixed native scene subset, privileged state'),
            observation=dict(state_size=88,pixels=False,added_for_all_methods=['fixture pose','handle pose','native normalized hinge','reach','grasp','goal']),
            metric_facts=dict(reach='1-tanh(10*grip-site-to-handle distance in metres)',grasp='Native two-finger grasp of native handle collision geoms',
                              goal='Native normalized open fraction' if self.task=='OpenMicrowave' else 'One minus native normalized open fraction',
                              native_success='Original fixture.is_open(th=.90) or is_closed(th=.005), not merely clipped goal',
                              target_region=region,contact_geometries=names,retreat='Not required for door tasks'),
            geometry_library=dict(reach_long='exp(-handle distance/distance_scale)',
                front='exp(-distance to handle plus front_offset*fixture local -y / distance_scale)',
                align='Gripper +z towards fixture local +y and finger axis across handle long axis; auxiliary geometry only',
                contact='Fraction of native fingerpad groups contacting native handle collision geoms',
                task_progress='.4*reach_long+.6*goal',retreat='Zero for door manipulation',
                reward_only='Extra geometry metrics are reward/planner telemetry, not additional actor inputs'),
            action_semantics=dict(translation='Base-frame delta, unit action maps to5cm',rotation='Base-frame delta, unit action maps to.5rad',
                gripper='Positive closes; negative opens',base='Native planar velocity and yaw',torso='Native torso delta',mode='Native desired/achieved goal update sign',
                source=inspect.getsource(type(env.robots[0].composite_controller).set_goal)),
            native_success_source=inspect.getsource(type(env)._check_success),native_reward_source=self.native_reward_source(),
            native_fixture_open_source=inspect.getsource(type(fixture).is_open),native_fixture_close_source=inspect.getsource(type(fixture).is_closed),
            native_joint_normalization_source=inspect.getsource(type(fixture).get_joint_state),native_source_file=inspect.getsourcefile(type(env)))
