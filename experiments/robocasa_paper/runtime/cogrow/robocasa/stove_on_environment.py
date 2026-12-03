"""Native stove-knob transfer, with the same 88-D state shared by all three arms."""
from copy import deepcopy
import inspect
import mujoco
import numpy as np
import robocasa
import robosuite

from .door_environment import MicrowaveDoorEnv
from .environment import LAYOUT_AND_STYLE_IDS, OBJECT_REGISTRIES, NATIVE_CONTROL_FREQUENCY


class StoveKnobEnv(MicrowaveDoorEnv):
    supported_tasks = ('TurnOnStove',)

    def _fixture(self):
        return self._native.stove

    def _joint_state(self):
        fixture, env = self._fixture(), self._native
        name = fixture.naming_prefix + 'knob_' + str(env.knob) + '_joint'
        jid = env.sim.model.joint_name2id(name)
        lo, hi = np.asarray(env.sim.model.jnt_range[jid], dtype=float)
        qpos = float(env.sim.data.get_joint_qpos(name))
        if not np.isfinite(qpos) or not hi > lo:
            raise RuntimeError('Invalid native stove knob joint range/state')
        return {name: float(np.clip((qpos - lo) / (hi - lo), 0., 1.))}

    def _handle_geometry(self):
        if self._handle_geometry_cache is not None:
            return self._handle_geometry_cache
        fixture, model = self._fixture(), self._native.sim.model
        target = fixture.naming_prefix + 'knob_' + str(self._native.knob) + '_main'
        if target not in model.geom_names:
            raise RuntimeError('Native collision target knob_main is missing: ' + target)
        gid = int(model.geom_name2id(target))
        jid = int(model.joint_name2id(fixture.naming_prefix + 'knob_' + str(self._native.knob) + '_joint'))
        body = int(model.jnt_bodyid[jid])
        if int(model.geom_bodyid[gid]) != body:
            raise RuntimeError('Stove knob target is not attached to its native on/off joint')
        names = [name for i, name in enumerate(model.geom_names)
                 if isinstance(name, str) and int(model.geom_bodyid[i]) == body
                 and (model.geom_contype[i] or model.geom_conaffinity[i])]
        if target not in names:
            raise RuntimeError('Native target knob_main is not collision geometry')
        self._handle_geometry_cache = (names, target, gid, (body, model.body_id2name(body)))
        return self._handle_geometry_cache

    def _geometry(self):
        geometry = super()._geometry()
        model, data = self._native.sim.model, self._native.sim.data
        _, _, gid, _ = self._handle_geometry()
        rotation = np.asarray(data.geom_xmat[gid]).reshape(3, 3)
        if model.geom_type[gid] in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            # MuJoCo cylinders/capsules extend along local Z. Their size[1] is
            # half-length, so argmax(size) would incorrectly select local Y.
            geometry['long_axis'] = rotation[:, 2]
        return geometry

    def _measure(self):
        geometry, env = self._geometry(), self._native
        names, _, _, _ = self._handle_geometry()
        gripper = env.robots[0].gripper['right']
        groups = [gripper.important_geoms['left_fingerpad'], gripper.important_geoms['right_fingerpad']]
        goal = next(iter(self._joint_state().values()))
        reach_long = float(np.exp(-geometry['distance'] / float(self.config.get('distance_scale', .5))))
        align = .5 * (1 + np.clip(np.dot(geometry['rotation'][:, 2], -geometry['outward']), -1, 1))
        align *= 1 - abs(float(np.dot(geometry['rotation'][:, 0], geometry['long_axis'])))
        return dict(reach=float(1 - np.tanh(10 * geometry['distance'])),
            grasp=float(bool(env._check_grasp(gripper=gripper, object_geoms=names))), goal=goal,
            reach_long=reach_long,
            front=float(np.exp(-geometry['front_distance'] / float(self.config.get('distance_scale', .5)))),
            align=float(np.clip(align, 0, 1)),
            contact=sum(bool(env.check_contact(group, names)) for group in groups) / 2,
            retreat=0., task_progress=.4 * reach_long + .6 * goal)

    def get_prior(self):
        env, fixture = self._native, self._fixture()
        names, target, _, _ = self._handle_geometry()
        return dict(environment='RoboCasa', version=robocasa.__version__, robosuite_version=robosuite.__version__,
            protocol_version='native_stove_on_transfer_20261112', task=self.task, robot='PandaOmron',
            controller=deepcopy(self._controller_config), action_dimension=12,
            action_space_low=self.action_space.low.tolist(), action_space_high=self.action_space.high.tolist(),
            control_frequency=NATIVE_CONTROL_FREQUENCY, horizon=self.horizon,
            native_registry_horizon=self._registry_horizon, native_hard_reset=bool(env.hard_reset),
            frontier_replay_supported=False,
            reset_policy='Fresh native hard reset every episode; native distractors/robot placement; no replay',
            scene_subset=dict(layout_and_style_ids=[list(x) for x in LAYOUT_AND_STYLE_IDS],
                object_registries=list(OBJECT_REGISTRIES), scope='Fixed native scene subset, privileged state'),
            observation=dict(state_size=88, pixels=False,
                added_for_all_methods=['fixture pose', 'native target knob_main pose', 'normalized on/off joint', 'reach', 'grasp', 'goal']),
            metric_facts=dict(reach='1-tanh(10*grip-site-to-target knob_main distance in metres)',
                grasp='Native two-finger grasp of collision geoms attached to the selected native knob body; not a success requirement',
                goal='Native on/off joint qpos normalized to its actual model joint range, clipped to[0,1]',
                native_success='Original Stove.is_burner_on on the native selected knob: wrapped angle from0.35 to2*pi-0.35 inclusive. The shaping goal is NOT the success predicate.',
                target_geometry=target, contact_geometries=names,
                retreat='Not required: native stove knob success has no hand-distance condition'),
            geometry_library=dict(reach_long='exp(-handle distance/distance_scale)',
                front='exp(-distance to handle plus front_offset*fixture local -y / distance_scale)',
                align='Gripper +z towards fixture local +y, finger axis across the native knob grip long axis; auxiliary only',
                contact='Fraction of native fingerpad groups contacting on/off handle collision geoms',
                task_progress='.4*reach_long+.6*goal', retreat='Zero for stove knob manipulation',
                reward_only='Extra geometry metrics affect reward/planner telemetry, not additional actor inputs'),
            action_semantics=dict(translation='Base-frame delta, unit action maps to5cm',
                rotation='Base-frame delta, unit action maps to.5rad', gripper='Positive closes; negative opens',
                base='Native planar velocity and yaw', torso='Native torso delta',
                mode='Native desired/achieved goal update sign; no action dimension is scripted or masked',
                source=inspect.getsource(type(env.robots[0].composite_controller).set_goal)),
            native_success_source=inspect.getsource(type(env)._check_success),
            native_reward_source=self.native_reward_source(),
            native_knob_state_source=inspect.getsource(type(fixture).get_knobs_state),
            native_burner_predicate_source=inspect.getsource(type(fixture).is_burner_on),
            native_knob_reset_source=inspect.getsource(type(fixture).set_knob_state),
            native_source_file=inspect.getsourcefile(type(env)))
