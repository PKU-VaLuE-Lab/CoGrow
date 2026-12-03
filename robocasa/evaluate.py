"""Evaluate one selected policy on the archived fresh-root test protocol."""
from pathlib import Path
from copy import deepcopy
import argparse, json, random
ROOT=Path(__file__).resolve().parent
def environment_class(task,adaptive):
    if task=='CloseDrawer':
        if adaptive:
            from cogrow.robocasa.adaptive_environment import AdaptiveRobocasaEnv as E
        else:
            from cogrow.robocasa.informed_environment import InformedRobocasaEnv as E
    elif task=='TurnOnMicrowave':
        if adaptive:
            from cogrow.robocasa.microwave_frontier_environment import MicrowaveFrontierRobocasaEnv as E
        else:
            from cogrow.robocasa.microwave_environment import MicrowaveRobocasaEnv as E
    else:
        if adaptive:
            from cogrow.robocasa.button_environment import ButtonFrontierRobocasaEnv as E
        else:
            from cogrow.robocasa.button_environment import ButtonRobocasaEnv as E
    return E

def compatible_settings(settings):
    # New telemetry dimensions have exactly zero reward weight for old models.
    from cogrow.robocasa.informed_planner import METRICS
    settings=deepcopy(settings)
    for leaf in settings['curriculum']['leaves']:
        for key in METRICS:leaf['reward'].setdefault(key,0.0)
    return settings

def main():
    import numpy as np
    import torch
    from stable_baselines3 import PPO, SAC
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--episodes',type=int,default=1024)
    a=p.parse_args()
    records=json.loads((ROOT/'weights/index.json').read_text())
    record=next(r for r in records if r['run_id']==a.run)
    settings=compatible_settings(json.loads((ROOT/record['settings']).read_text()))
    if record['method_code']=='pqn':
        from cogrow.robotics.pqn_ac import PQNAC
        model=PQNAC.load(str(ROOT/record['checkpoint']),device='cpu')
    else:
        model=(SAC if record['method_code']=='sac' else PPO).load(str(ROOT/record['checkpoint']),device='cpu')
    torch.set_num_threads(1)
    E=environment_class(record['task'],record['method_code']=='cogrow')
    mode='sparse' if record['method_code']=='ppo' else 'curriculum'
    env=E(record['task'],settings['curriculum'],settings['config'],reward_mode=mode,horizon=450,training=False)
    protocol=json.loads((ROOT/'results/protocol.json').read_text())
    seed_base=protocol['test_seed_base']+protocol['task_order'].index(record['task'])*protocol['task_seed_stride']
    rows=[]
    try:
        for i in range(a.episodes):
            seed=seed_base+i
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
            obs,_=env.reset(seed=seed);success=False
            for step in range(1,451):
                action,_=model.predict(obs,deterministic=False)
                obs,_,terminated,truncated,info=env.step(action)
                success |= bool(env._native._check_success())
                if success or terminated or truncated:break
            rows.append(dict(seed=seed,success=success,length=step))
    finally:env.close()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(dict(run_id=a.run,episodes=len(rows),successes=sum(r['success'] for r in rows),episode_records=rows),indent=2)+'\n')
if __name__=='__main__':main()
