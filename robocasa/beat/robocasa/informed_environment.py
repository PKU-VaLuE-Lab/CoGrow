"""Native RoboCasa with a versioned, planner-selectable geometry reward library.

The original 88-D observation, 12-D action, physics, reset distribution and native
success predicate are preserved. Added measurements are reward/planner telemetry.
"""
from copy import deepcopy
import inspect
import numpy as np

from .environment import RobocasaEnv
from . import planner as legacy
from .informed_planner import METRICS, ACTION_GROUPS, validate_curriculum, validate_controls


class InformedRobocasaEnv(RobocasaEnv):
    def __init__(self, task, curriculum, config, **kwargs):
        validate_curriculum(curriculum)
        self._last_action = np.zeros(12)
        cfg = {"distance_scale":.5, "front_offset":.12, "dense_metric_weight":0., **config}
        # Construction uses the legacy one-leaf schema only until the native
        # scene/observation is initialized. No transition is taken in this phase.
        super().__init__(task, legacy.initial_curriculum(task), cfg, **kwargs)
        self.curriculum = deepcopy(curriculum)
        self._check_state_schema()

    def _check_state_schema(self):
        keys = ("joint_pos", "joint_pos_cos", "joint_pos_sin", "joint_vel", "joint_acc",
                "eef_pos", "eef_quat", "eef_quat_site", "gripper_qpos", "gripper_qvel",
                "base_pos", "base_quat", "base_to_eef_pos", "base_to_eef_quat", "base_to_eef_quat_site")
        joined = np.concatenate([np.asarray(self._native_obs['robot0_'+k]).ravel() for k in keys])
        if joined.size != 68 or not np.allclose(joined, self._native_obs['robot0_proprio-state']):
            raise RuntimeError("Native observation order differs from the audited feature schema")
        if self.observation_space['state'].shape != (88,):
            raise RuntimeError("Expected original 88-D observations")

    def _geometry(self):
        env = self._native; sim = env.sim; robot = env.robots[0]
        _, _, gid, _ = self._handle_geometry()
        site = sim.model.site_name2id(robot.gripper['right'].important_sites['grip_site'])
        grip = np.array(sim.data.site_xpos[site]); handle = np.array(sim.data.geom_xpos[gid])
        rotation = np.asarray(sim.data.site_xmat[site]).reshape(3,3)
        joint = sim.model.joint_name2id(env.drawer.joints[0])
        body = sim.model.jnt_bodyid[joint]
        # Drawer.get_door_state / open_door use sign=-1: opening corresponds
        # to DECREASING slide qpos, not the positive MJCF joint axis.
        outward = -(np.asarray(sim.data.body_xmat[body]).reshape(3,3) @ sim.model.jnt_axis[joint])
        outward /= np.linalg.norm(outward)
        long_axis = np.asarray(sim.data.geom_xmat[gid]).reshape(3,3)[:,np.argmax(sim.model.geom_size[gid])]
        front = handle + float(self.config.get('front_offset',.12))*outward
        return dict(grip=grip,handle=handle,outward=outward,front=front,
                    rotation=rotation,long_axis=long_axis,
                    distance=float(np.linalg.norm(grip-handle)),front_distance=float(np.linalg.norm(grip-front)))

    def _measure(self):
        metrics = super()._measure()
        geometry = self._geometry(); scale = float(self.config.get('distance_scale',.5))
        env=self._native; gripper=env.robots[0].gripper['right']
        handle_geoms,_,_,_=self._handle_geometry()
        groups=[gripper.important_geoms['left_fingerpad'],gripper.important_geoms['right_fingerpad']]
        contact = sum(bool(env.check_contact(group,handle_geoms)) for group in groups)/2
        approach_cos = np.clip(np.dot(geometry['rotation'][:,2],-geometry['outward']),-1,1)
        cross_handle = 1-abs(float(np.dot(geometry['rotation'][:,0],geometry['long_axis'])))
        metrics.update(reach_long=float(np.exp(-geometry['distance']/scale)),
                       front=float(np.exp(-geometry['front_distance']/scale)),
                       align=float(np.clip(.5*(1+approach_cos)*cross_handle,0,1)),contact=contact)
        from .optimization import add_task_metrics
        return add_task_metrics(self, metrics, geometry)

    def get_prior(self):
        prior=super().get_prior()
        prior['protocol_version']='robocasa_informed_v1'
        prior['geometry_library']={
            'reach_long':'exp(-distance_to_handle / distance_scale), using metres; default scale .5 m',
            'front':'exp(-distance_to_front_point / distance_scale); front point = handle center + front_offset * native outward slide axis; default offset .12 m',
            'align':'(1 + dot(gripper-site +z, -outward_axis))/2 * (1 - abs(dot(gripper-site +x, handle longest region axis))); a geometric alignment score, not a contact check',
            'contact':'fraction of native left/right fingerpad groups contacting native handle collision geometry; 0, .5 or 1',
            'axes':'Panda fingers extend toward local +z and close along local x. Native Drawer.get_door_state uses sign=-1: opening decreases joint qpos, so outward is NEGATIVE world joint axis. Native regions derive handle long axis.',
            'reward_only':'New metrics are supplied to the reward/phase/planner interface. The original observed state still contains only the original three metrics.',
            'reset_variation':'A fixed kitchen layout does not fix the target drawer or robot side. These are resampled by native reset; example fixture names/poses in this prior are not constants.',
            'obstacles':'A drawer handle is below a counter. Euclidean distance is not collision-free path length. Native fixture collisions and limits remain enabled.',
        }
        prior['action_semantics']={
            'slices':{k:list(v) for k,v in ACTION_GROUPS.items()},
            'translation':'[0:3] arm delta position, mobile-base frame; normalized +-1 maps to +-0.05 metres per controller goal update',
            'rotation':'[3:6] delta rotation in base frame; normalized +-1 maps to +-0.5 radians',
            'gripper':'[6] positive closes, negative opens; incremental native Panda grip controller',
            'base':'[7:10] planar base velocity and yaw, native controller scaling',
            'torso':'[10] torso position delta; moves arm reference frame',
            'mode':'[11] >0 uses desired-goal updates; <=0 uses achieved-goal updates. It is not a disable/enable mask.',
            'source':inspect.getsource(type(self._native.robots[0].composite_controller).set_goal),
        }
        prior['input_preprocessing']='Same 88 values: deterministic unit scaling for joint position/velocity/acceleration and finger travel; redundant world EEF/handle/fixture positions expressed relative to base/handle; fixed clipping at +-10. Shared by all informed controls.'
        if self.config.get('native_success_credit', False):
            prior['native_success_credit'] = {
                'version': 'native_success_credit_v1', 'enabled': True,
                'reward': 'On a true native task success, the curriculum reward includes the full native reward regardless of the active leaf native weight. Add (1-native_weight)*native_reward only on that transition; do not double count a weight of one.',
                'semantics': 'Auxiliary phases are learning choices, not requirements of the native task. A native success can terminate before all selected phases complete. No success predicate, reset, observation, action, phase predicate or horizon is changed.',
                'scope': 'Only curriculum reward is affected. The original fixed one-leaf native weight is already one, so its reward is unchanged.'}
        prior['native_reset_source']=inspect.getsource(type(self._native)._place_robot)
        prior['native_joint_normalization_source']=inspect.getsource(type(self._native.drawer).get_door_state)
        if self.config.get('native_action_likelihood', False):
            prior['learner_action_likelihood'] = {
                'version':'native_sign_v1',
                'distribution':'The same learned Gaussian parameters determine all 12 actions. Gripper index 6 and mode index 11 are represented by their sampled signs, with exact sign mass Phi(sign*mean/std); the other ten dimensions keep Gaussian density.',
                'native_equivalence':'The native controller already collapses these two dimensions to their sign. No action mean is scripted, no dimension is disabled, and initial native-effect distributions and network parameters are unchanged.',
                'entropy':'Entropy uses ten continuous Gaussian dimensions plus two binary sign effects. It does not reward irrelevant gripper/mode magnitudes.',
                'telemetry':'Gripper/mode representatives are always +/-1. Their magnitude and inclusion in action_clip_fraction are not evidence of excessive physical exploration. action_clip_fraction_continuous excludes these two sign-only dimensions.',
                'exploration':'std controls still reset the underlying Gaussian scales; sign probabilities depend on mean/std. Reducing std around exactly zero mean still does not choose a hold command.'}
            if self.config.get('native_clipped_action_likelihood', False):
                prior['learner_action_likelihood'].update(
                    version='native_clipped_v2',
                    distribution='The same Gaussian draws determine all actions. Gripper 6 and mode 11 keep exact sign mass. Each of the other ten coordinates uses Gaussian density inside (-1,1), lower-tail mass at -1 and upper-tail mass at +1. Overshoot magnitudes beyond the executed action bounds are marginalized.',
                    entropy='Entropy uses ten censored Gaussian coordinates (Lebesgue interior measure plus unit atoms at the two boundaries) and two binary sign coordinates. It does not reward unexecuted overshoot magnitudes.',
                    provenance='Continuous clipping construction: Fujita and Maeda, Clipped Action Policy Gradient, ICML 2018. This changes PPO likelihood/entropy, not the initial executed-action distribution, and has no established RoboCasa benefit yet.')
        return prior

    def set_curriculum(self, curriculum, config=None):
        validate_curriculum(curriculum)
        if curriculum['task']!=self.task: raise ValueError('Cannot change task')
        cfg=deepcopy(self.config if config is None else config)
        from .informed_planner import CONTROL_KEYS
        validate_controls({k:v for k,v in cfg.items() if k in CONTROL_KEYS})
        self._validate_replay_config(cfg)
        self._pending_curriculum=deepcopy(curriculum);self._pending_config=cfg

    def _info(self, **kwargs):
        info=super()._info(**kwargs)
        g=self._geometry()
        info['diagnostics']={'distance_m':g['distance'],'front_distance_m':g['front_distance'],
            'state_abs_max':float(np.max(np.abs(self._state_vector()))),
            'action_clip_fraction':float(np.mean(np.abs(self._last_action)>=.999)),
            **{'action_'+str(i):float(v) for i,v in enumerate(self._last_action)}}
        if self.config.get('native_action_likelihood', False):
            continuous = [i for i in range(12) if i not in (6, 11)]
            info['diagnostics']['action_clip_fraction_continuous'] = float(
                np.mean(np.abs(self._last_action[continuous]) >= .999))
        return info

    def step(self,action):
        phase=self._phase_id;weights=self.curriculum['leaves'][phase]['reward']
        before=dict(self._metrics)
        action=np.asarray(action,dtype=np.float64)
        if action.shape!=(12,):raise ValueError('Native action must have 12 dimensions')
        action=np.clip(action,self.action_space.low,self.action_space.high);self._last_action=action.copy()
        self._native_obs,native_reward,native_done,_=self._native.step(action)
        self._steps+=1;self._metrics=self._measure()
        success=bool(self._native._check_success());self._episode_success|=success
        completed=self._advance(success)
        focus=next((i for i,x in enumerate(self.curriculum['leaves']) if x['name']==self._focus_name),None)
        focus_success=bool(self.training and focus is not None and focus in self._completed)
        terminated=bool(success or focus_success)
        phi_before=sum(weights[k]*before[k] for k in METRICS)
        phi_after=sum(weights[k]*self._metrics[k] for k in METRICS)
        if self.config.get('shaping_rule', 'potential') == 'progress':
            shaping=self.config.get('dense_reward_scale',1.)*(phi_after-phi_before)
        else:
            shaping=self.config.get('dense_reward_scale',1.)*(self.config.get('gamma',.99)*(0. if terminated else phi_after)-phi_before)
        dense=self.config.get('dense_metric_weight',0.)*phi_after
        bonus=sum(self.curriculum['leaves'][i]['reward']['phase_bonus'] for i in completed)
        if self.reward_mode=='sparse':reward=float(success);shaping=dense=bonus=0.
        elif self.reward_mode=='dense':reward=float(native_reward);shaping=dense=bonus=0.
        else:reward=weights['native']*native_reward+shaping+dense+bonus
        native_credit = 0.0
        if (self.reward_mode == 'curriculum' and success
                and self.config.get('native_success_credit', False)):
            native_credit = (1.0-weights['native'])*float(native_reward)
            reward += native_credit
        truncated=bool((native_done or self._steps>=self.max_episode_steps) and not terminated)
        info=self._info(phase_id=phase,completed=completed,native_reward=native_reward,
                        shaping_reward=shaping,phase_bonus=bonus,focus_success=focus_success)
        info['dense_metric_reward']=float(dense)
        info['native_success_credit']=float(native_credit)
        return self._observation(),float(reward),terminated,truncated,info
