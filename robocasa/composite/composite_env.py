"""Three native RoboCasa composite tasks, with shared privileged-state features."""
from copy import deepcopy
import inspect
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import robocasa
import robosuite
from robosuite.controllers import load_composite_controller_config
from robocasa.utils import object_utils as OU
from robocasa.utils.dataset_registry import COMPOSITE_TASK_DATASETS

TASKS = ('PrepareCoffee', 'PrepareToast', 'ArrangeTea')

def root_spec():
    return [dict(until='success', weights=dict(reach1=.2, place1=.2,
                  reach2=.2, place2=.2, finish=.2))]

def strong_spec(task):
    leaves = [dict(until='done1', weights=dict(reach1=.4, place1=.6)),
            dict(until='done2', weights=dict(reach2=.4, place2=.6)),
            dict(until='success', weights=dict(finish=1.))]
    if task=='ArrangeTea': leaves[:2]=leaves[1::-1]  # Native instruction: kettle, mug, closure.
    return leaves

class CompositeEnv(gym.Env):
    def __init__(self, task, spec=None, seed=0):
        self.task, self.spec = task, deepcopy(spec or root_spec())
        self.horizon = int(COMPOSITE_TASK_DATASETS[task]['horizon'])
        self.native = robosuite.make(task, robots='PandaOmron',
            controller_configs=load_composite_controller_config(controller=None, robot='PandaOmron'),
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            use_object_obs=True, control_freq=20, horizon=self.horizon,
            ignore_done=False, seed=seed, layout_and_style_ids=[(1, 1)],
            obj_registries=('objaverse',), generative_textures=None)
        self.phase = self.steps = 0
        self.obs = self.native.reset()
        self.metrics = self.measure()
        self.action_space = spaces.Box(*[np.asarray(x, dtype=np.float32) for x in self.native.action_spec])
        self.observation_space = spaces.Dict(state=spaces.Box(-np.inf,np.inf,
            shape=self.state().shape,dtype=np.float32), phase_id=spaces.Box(0,2,(1,),dtype=np.int64))

    def set_spec(self, spec):
        self.spec = deepcopy(spec)

    def position(self, name):
        return np.array(self.native.sim.data.body_xpos[self.native.obj_body_id[name]])

    def geometry(self):
        n=self.native
        eef=np.array(n.sim.data.site_xpos[n.robots[0].eef_site_id['right']])
        obj=self.position('obj')
        if self.task=='PrepareCoffee':
            machine=n.coffee_machine
            target=np.array(n.sim.data.site_xpos[n.sim.model.site_name2id(machine.naming_prefix+'receptacle_place_site')])
            buttons=[n.sim.data.geom_xpos[n.sim.model.geom_name2id(machine.naming_prefix+x)]
                     for x in machine._start_button_names]
            second=np.array(min(buttons,key=lambda p:np.linalg.norm(p-eef)))
            destination=second
        else:
            target=self.position('container')
            second=self.position('obj2')
            destination=(np.array(n.counter.pos) if self.task=='PrepareToast' else target)
        return eef,obj,target,second,destination

    def measure(self):
        n=self.native
        eef,obj,target,second,destination=self.geometry()
        near=lambda a,b:float(np.exp(-np.linalg.norm(a-b)/.3))
        if self.task=='PrepareCoffee':
            done1=bool(n.coffee_machine.check_receptacle_placement_for_pouring(n,'obj'))
            done2=bool(n.coffee_machine._turned_on)
            finish=float(done1 and done2)*float(n.coffee_machine.gripper_button_far(n) and OU.gripper_obj_far(n))
            place2=float(done2)
        else:
            done1=bool(OU.check_obj_in_receptacle(n,'obj','container'))
            done2=bool(OU.check_obj_fixture_contact(n,'obj2',n.counter) if self.task=='PrepareToast'
                       else OU.check_obj_in_receptacle(n,'obj2','container'))
            door=n.cab.get_door_state(n) if hasattr(n.cab,'get_door_state') else {}
            finish=(float(np.mean([1-np.clip(v,0,1) for v in door.values()]))
                    if door else float(n.cab.is_closed(env=n)))
            place2=1. if done2 else near(second,destination)
        return dict(reach1=near(eef,obj),place1=1. if done1 else near(obj,target),
                    reach2=near(eef,second),place2=place2,finish=finish,
                    done1=float(done1),done2=float(done2),success=float(n._check_success()))

    def state(self):
        n=self.native
        eef,obj,target,second,destination=self.geometry()
        robot=np.asarray(self.obs['robot0_proprio-state'],dtype=np.float32)
        # Relative target geometry and all progress metrics are identical across arms.
        cabinet=np.asarray(n.cab.pos)
        values=np.concatenate([robot,obj-eef,target-eef,second-eef,destination-eef,
                               cabinet-eef,list(self.metrics.values())])
        return np.clip(values,-10,10).astype(np.float32)

    def observation(self):
        return dict(state=self.state(),phase_id=np.array([self.phase],dtype=np.int64))

    def reset(self,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.native.seed=seed
            self.native.rng=np.random.default_rng(seed)
        self.obs=self.native.reset()
        self.phase=self.steps=0
        self.metrics=self.measure()
        return self.observation(),{}

    def step(self,action):
        before=self.metrics
        leaf=self.spec[self.phase]
        self.obs,native_reward,done,info=self.native.step(action)
        self.steps+=1
        self.metrics=self.measure()
        success=bool(self.metrics['success'])
        potential=lambda m:sum(w*m[key] for key,w in leaf['weights'].items())
        # Declared progress shaping, shared initially; native success is untouched.
        reward=float(native_reward)+2*(potential(self.metrics)-potential(before))
        old_phase=self.phase
        self.phase=0
        while self.phase<len(self.spec)-1 and self.metrics[self.spec[self.phase]['until']]>=1:
            self.phase+=1
        return self.observation(),reward,success, bool(done or self.steps>=self.horizon) and not success,dict(
            is_success=success,phase_id=old_phase,metrics=self.metrics)

    def prior(self):
        return dict(task=self.task,horizon=self.horizon,robocasa_version=robocasa.__version__,
                    instruction=self.native.get_ep_meta()['lang'],
                    native_success_source=inspect.getsource(type(self.native)._check_success),
                    metric_source=inspect.getsource(type(self).measure),
                    metric_geometry_source=inspect.getsource(type(self).geometry))

    def close(self):
        self.native.close()
