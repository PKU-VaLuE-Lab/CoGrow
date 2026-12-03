"""Versioned planner-only native mechanics facts and telemetry.

No diagnostic controller, demonstration, extra reward feature, state input or
physical control is introduced. The inherited informed-v1 trajectory is intact.
"""
import inspect

import numpy as np

from .informed_environment import InformedRobocasaEnv


class MechanicsRobocasaEnv(InformedRobocasaEnv):
    def get_prior(self):
        prior = super().get_prior()
        robot = self._native.robots[0]
        sim = self._native.sim
        model = sim.model
        prior['protocol_version'] = 'robocasa_mechanics_v2'
        joints = []
        qpos_indices = set(robot._ref_all_joint_pos_indexes)
        for index in range(model.njnt):
            if int(model.jnt_qposadr[index]) not in qpos_indices:
                continue
            dof = int(model.jnt_dofadr[index])
            joints.append(dict(
                name=model.joint_id2name(index),
                limited=bool(model.jnt_limited[index]),
                range=model.jnt_range[index].tolist(),
                frictionloss=float(model.dof_frictionloss[dof]),
                damping=float(model.dof_damping[dof])))
        actuators = []
        for index in range(model.nu):
            joint = int(model.actuator_trnid[index, 0])
            if joint < 0 or int(model.jnt_qposadr[joint]) not in qpos_indices:
                continue
            actuators.append(dict(
                name=model.actuator_id2name(index),
                joint=model.joint_id2name(joint),
                ctrlrange=model.actuator_ctrlrange[index].tolist(),
                forcelimited=bool(model.actuator_forcelimited[index]),
                forcerange=model.actuator_forcerange[index].tolist(),
                gainprm=model.actuator_gainprm[index].tolist(),
                biasprm=model.actuator_biasprm[index].tolist()))
        prior['native_mechanics'] = dict(
            joints=joints, actuators=actuators,
            gripper_source=inspect.getsource(type(robot.gripper['right']).format_action),
            gripper_increment_speed=float(robot.gripper['right'].speed),
            base_goal_source=inspect.getsource(type(robot.part_controllers['base']).set_goal),
            torso_goal_source=inspect.getsource(type(robot.part_controllers['torso']).set_goal),
            interpretation=(
                'These are literal native model/controller facts, not fitted results. '
                'Joint ranges and self/fixture collisions limit reachable poses. '
                'Friction and force limits make action magnitude different from achieved motion. '
                'Gripper increments depend on sign(action), not its nonzero magnitude. '
                'The final action also selects a mode by sign; a small zero-centred '
                'Gaussian is not a neutral command or an action mask.'))
        prior['mechanics_telemetry'] = {
            'arm_limit_min_fraction': 'minimum over arm joints of min(q-low, high-q)/(high-low); negative means soft-limit penetration',
            'arm_joints_near_limit': 'number of arm joints within 2% of either native limit; its mean is a count, NOT a fraction of transitions',
            'arm_any_joint_near_limit': 'one if any arm joint is within 2% of a native limit, zero otherwise; its mean is the fraction of transitions affected',
            'arm_limit_margin_N': 'same normalized margin for arm joint index N in native arm order',
            'finger_joint_separation_m': 'absolute difference of the two observed finger slide coordinates; not a grasp check',
            'gripper_command_sign': 'sign of the actual clipped current command',
            'desired_goal_mode': 'one when the actual final action is positive, zero otherwise',
        }
        return prior

    def _info(self, **kwargs):
        info = super()._info(**kwargs)
        robot = self._native.robots[0]
        sim = self._native.sim
        ranges = np.asarray(sim.model.jnt_range[robot._ref_arm_joint_indexes])
        qpos = np.asarray(sim.data.qpos[robot._ref_arm_joint_pos_indexes])
        margins = np.minimum(qpos-ranges[:, 0], ranges[:, 1]-qpos) / (ranges[:, 1]-ranges[:, 0])
        fingers = np.asarray(self._native_obs['robot0_gripper_qpos'])
        info['diagnostics'].update(
            arm_limit_min_fraction=float(margins.min()),
            arm_joints_near_limit=float(np.sum(margins < .02)),
            arm_any_joint_near_limit=float(np.any(margins < .02)),
            finger_joint_separation_m=float(abs(fingers[0]-fingers[1])),
            gripper_command_sign=float(np.sign(self._last_action[6])),
            desired_goal_mode=float(self._last_action[11] > 0),
            **{f'arm_limit_margin_{index}': float(value) for index, value in enumerate(margins)})
        return info
