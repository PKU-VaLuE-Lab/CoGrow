"""Custom continuous-scene ON/OFF chains using frozen native atomic policies.

This is a skill-transfer experiment, not an official RoboCasa composite task.
The simulator is reset only once per episode. Every switch retains physics,
robot pose, object pose, contacts, controller state and elapsed task horizon.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from cogrow.robocasa.microwave_environment import MicrowaveRobocasaEnv
from cogrow.robocasa.button_environment import ButtonRobocasaEnv
from cogrow.robocasa.informed_planner import METRICS

def main(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    afteroff_training_noise=getattr(a,'afteroff_training_noise',False)
    models=json.loads(a.models.read_text())[a.method]
    models={task:{key:str((a.models.parent/Path(path)).resolve()) for key,path in row.items()}
            for task,row in models.items()}
    loaded={task:PPO.load(row['checkpoint'],device='cpu') for task,row in models.items()}
    with torch.no_grad():
        for name,model in loaded.items():
            adapted=name in ('TurnOnMicrowaveAfterOff','TurnOffMicrowaveAfterOn')
            scale=1. if adapted and afteroff_training_noise else a.noise_scale
            model.policy.log_std.add_(np.log(scale))
    settings={task:json.loads(Path(row['settings']).read_text()) for task,row in models.items()}
    for item in settings.values():
        for leaf in item['curriculum']['leaves']:
            for metric in METRICS:leaf['reward'].setdefault(metric,0.)
    first=settings['TurnOnMicrowave']; horizon=450*a.stages
    on=MicrowaveRobocasaEnv('TurnOnMicrowave',first['curriculum'],first['config'],horizon=horizon,training=False)
    off=object.__new__(ButtonRobocasaEnv)
    off.__dict__=on.__dict__.copy()
    off.task='TurnOffMicrowave'
    off.curriculum=deepcopy(settings['TurnOffMicrowave']['curriculum'])
    off.config=deepcopy(settings['TurnOffMicrowave']['config'])
    views={'TurnOnMicrowave':on,'TurnOffMicrowave':off}
    rows=[];start=time.monotonic()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        for index in range(a.episodes):
            seed=a.seed+index
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            on._native.behavior='turn_on'
            obs,_=on.reset(seed=seed)
            native_obs=on._native_obs
            stage_records=[];elapsed=0
            for stage in range(a.stages):
                task='TurnOnMicrowave' if stage%2==0 else 'TurnOffMicrowave'
                view=views[task]
                view._native.behavior='turn_on' if stage%2==0 else 'turn_off'
                view._native_obs=native_obs
                view._handle_geometry_cache=None
                view._phase_id=0;view._completed=set();view._steps=elapsed
                view._episode_success=False;view._metrics=view._measure()
                obs=view._observation()
                success=False;begin=elapsed
                while elapsed<horizon:
                    deterministic=a.deterministic or (a.off_deterministic and stage%2==1)
                    skill='TurnOnMicrowaveAfterOff' if stage>=2 and stage%2==0 and 'TurnOnMicrowaveAfterOff' in loaded else task
                    if stage>=3 and stage%2==1 and 'TurnOffMicrowaveAfterOn' in loaded:skill='TurnOffMicrowaveAfterOn'
                    if skill in ('TurnOnMicrowaveAfterOff','TurnOffMicrowaveAfterOn') and afteroff_training_noise:deterministic=False
                    action,_=loaded[skill].predict(obs,deterministic=deterministic)
                    obs,_,terminated,truncated,info=view.step(action)
                    elapsed+=1
                    success=bool(view._native._check_success())
                    if success or truncated:break
                native_obs=view._native_obs
                stage_records.append(dict(stage=stage,task=task,success=success,steps=elapsed-begin))
                if not success:break
            rows.append(dict(seed=seed,completed=sum(r['success'] for r in stage_records),
                             success=len(stage_records)==a.stages and success,
                             steps=elapsed,stages=stage_records))
            result=dict(kind='custom_continuous_scene_skill_transfer',method=a.method,
                deterministic=a.deterministic,off_deterministic=a.off_deterministic,
                noise_scale=a.noise_scale,required_stages=a.stages,horizon=horizon,
                afteroff_training_noise=afteroff_training_noise,
                episodes_completed=len(rows),successes=sum(r['success'] for r in rows),
                mean_completed_stages=float(np.mean([r['completed'] for r in rows])),
                elapsed_seconds=time.monotonic()-start,episodes=rows)
            a.output.write_text(json.dumps(result,indent=2)+'\n')
            print(a.method,a.stages,index+1,result['successes'],result['mean_completed_stages'],flush=True)
    finally:on.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',type=Path,required=True)
    p.add_argument('--method',choices=['cogrow','strong_prior'],required=True)
    p.add_argument('--stages',type=int,default=4);p.add_argument('--episodes',type=int,default=16)
    p.add_argument('--seed',type=int,default=83000000);p.add_argument('--deterministic',action='store_true')
    p.add_argument('--noise-scale',type=float,default=1.)
    p.add_argument('--off-deterministic',action='store_true')
    p.add_argument('--afteroff-training-noise',action='store_true')
    p.add_argument('--output',type=Path,required=True);main(p.parse_args())
