"""Trace physical stage-entry failures in an unchanged continuous microwave chain."""
import argparse,json
from pathlib import Path
import numpy as np
import microwave_chain as chain

EVENTS=[]
CONTEXT={'seed':None,'stage':-1,'behavior':None,'stage_steps':0}

def snapshot(env,event,action=None):
    native=env._native;fixture=native.microwave;sim=native.sim
    eef=np.asarray(sim.data.site_xpos[native.robots[0].eef_site_id['right']])
    buttons={name:np.asarray(sim.data.geom_xpos[sim.model.geom_name2id(fixture.naming_prefix+name)])
             for name in ['start_button','stop_button']}
    row=dict(event=event,seed=CONTEXT['seed'],stage=CONTEXT['stage'],stage_steps=CONTEXT['stage_steps'],
             elapsed=env._steps,wrapper_task=env.task,native_behavior=native.behavior,
             turned_on=bool(fixture.get_state()['turned_on']),native_success=bool(native._check_success()),
             door_open=bool(fixture.is_open(native)),door_closed=bool(fixture.is_closed(native)),
             door_joints={name:float(sim.data.get_joint_qpos(name)) for name in fixture.door_joint_names},
             eef=eef.tolist(),button_distances={name:float(np.linalg.norm(eef-pos)) for name,pos in buttons.items()},
             phase_id=env._phase_id,metrics=dict(env._metrics))
    robot=native.robots[0]
    row['base_pos']=np.asarray(env._native_obs['robot0_base_pos']).tolist()
    button_name=fixture.naming_prefix+('start_button' if native.behavior=='turn_on' else 'stop_button')
    gid=sim.model.geom_name2id(button_name)
    rotation=np.asarray(sim.data.geom_xmat[gid]).reshape(3,3)
    normal=-rotation[:,1]
    surface=np.asarray(sim.data.geom_xpos[gid])+sim.model.geom_size[gid,1]*normal
    gripper=robot.gripper['right']
    points={'eef':eef}
    for side in ('left_fingerpad','right_fingerpad'):
        for index,name in enumerate(gripper.important_geoms[side]):
            points[f'{side}_{index}']=np.asarray(sim.data.geom_xpos[sim.model.geom_name2id(name)])
    row['button_surface']=dict(outward=normal.tolist(),point=surface.tolist(),
        geom_half_sizes=sim.model.geom_size[gid].tolist())
    row['point_surface_distances']={name:dict(normal=float(np.dot(point-surface,normal)),
        tangential=float(np.linalg.norm(point-surface-np.dot(point-surface,normal)*normal)))
        for name,point in points.items()}
    row['native_button_contact']=bool(native.check_contact(gripper,button_name))
    row['eef_rotation']=np.asarray(sim.data.site_xmat[robot.eef_site_id['right']]).reshape(3,3).tolist()
    controller=getattr(robot.composite_controller,'part_controllers',{}).get('right')
    if controller is not None:
        row['controller_goals']={key:np.asarray(getattr(controller,key)).tolist() for key in ['goal_pos','goal_ori'] if hasattr(controller,key)}
    if action is not None:row['action']=np.asarray(action).tolist()
    EVENTS.append(row)

class Diagnostics:
    def step(self,action):
        if CONTEXT['behavior']!=self._native.behavior:
            CONTEXT.update(behavior=self._native.behavior,stage=CONTEXT['stage']+1,stage_steps=0)
            snapshot(self,'stage_begin')
        CONTEXT['stage_steps']+=1
        result=super().step(action)
        if CONTEXT['stage']==2 or CONTEXT['stage_steps']<=5 or CONTEXT['stage_steps']%100==0:snapshot(self,'step',action)
        if result[2] or result[3]:snapshot(self,'stage_end',action)
        return result

class On(Diagnostics,chain.MicrowaveRobocasaEnv):
    def reset(self,*,seed=None,options=None):
        result=super().reset(seed=seed,options=options)
        CONTEXT.update(seed=seed,stage=-1,behavior=None,stage_steps=0)
        snapshot(self,'reset')
        return result
class Off(Diagnostics,chain.ButtonRobocasaEnv):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True)
    p.add_argument('--method',choices=['cogrow','strong_prior'],required=True)
    p.add_argument('--seed',type=int,default=83000000);p.add_argument('--episodes',type=int,default=2)
    p.add_argument('--afteroff-training-noise',action='store_true')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.stages=4;a.deterministic=a.method=='strong_prior';a.off_deterministic=False
    a.noise_scale=.5 if a.method=='cogrow' else 1.
    chain.MicrowaveRobocasaEnv=On;chain.ButtonRobocasaEnv=Off
    try:chain.main(a)
    finally:
        a.output.parent.mkdir(parents=True,exist_ok=True)
        a.output.with_name(a.output.stem+'_physical_trace.json').write_text(json.dumps(EVENTS,indent=2)+'\n')
