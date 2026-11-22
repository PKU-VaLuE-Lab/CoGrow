"""Paired control-interface diagnostic; these episodes are not benchmark scores."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from stable_baselines3 import PPO
from native_v2_env import NativeV2Env


def main(a):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = PPO.load(a.checkpoint, device='cpu')
    spec = json.loads(a.spec.read_text())
    env = NativeV2Env('ArrangeTea', spec, a.seed)
    a.output.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    obs, _ = env.reset(seed=a.seed)
    n = env.native
    cab = n.cab
    action_splits = n.robots[0].composite_controller._action_split_indexes
    metadata = dict(seed=a.seed, control=a.control, diagnostic_only=True,
        cabinet_class=type(cab).__name__, handle_ids=env._handle_ids,
        action_split_indexes={k:list(v) for k,v in action_splits.items()},
        handle_names={k:getattr(cab,k,None) for k in ('left_handle_name','right_handle_name','handle_name')},
        actual_handle_geoms=[x for x in n.sim.model.geom_names if x.startswith(cab.naming_prefix) and 'handle' in x],
        proprio_shapes={k:list(np.asarray(v).shape) for k,v in env.obs.items() if k.startswith('robot0_')})
    renderer = None
    if a.render:
        from robosuite.utils.binding_utils import MjRenderContextOffscreen
        from PIL import Image
        renderer = MjRenderContextOffscreen(n.sim, device_id=0)
        n.sim.add_render_context(renderer)
    rows=[]
    try:
        for step in range(env.horizon):
            tensor, _ = model.policy.obs_to_tensor(obs)
            with torch.no_grad():
                dist = model.policy.get_distribution(tensor).distribution
                mean = dist.mean.cpu().numpy()[0]
                std = dist.stddev.cpu().numpy()[0]
                raw = dist.sample().cpu().numpy()[0]
            action = np.clip(raw, env.action_space.low, env.action_space.high)
            if a.control == 'achieved': action[-1] = -1.
            if a.control == 'fixed_base':
                start,end=action_splits['base']; action[start:end]=0.
            eef,obj,target,second,destination = env.geometry()
            rows.append(dict(step=step, action=action.tolist(), raw_action=raw.tolist(),
                mean=mean.tolist(), std=std.tolist(),
                eef=eef.tolist(), obj=obj.tolist(), second=second.tolist(), target=target.tolist(),
                base=np.asarray(env.obs['robot0_base_pos']).tolist(),
                base_quat=np.asarray(env.obs['robot0_base_quat']).tolist(),
                metrics=env.metrics.copy(), phase=env.phase,
                clipped_observation_fraction=float(np.mean(np.abs(obs['state'])>=10))))
            if renderer and step in (0,100,500,1000,2000):
                camera=next(x for x in n.sim.model.camera_names if 'agentview' in x)
                frame=n.sim.render(640,480,camera_name=camera)
                Image.fromarray(frame[::-1]).save(a.output/f'frame_{step:04d}.png')
            obs,reward,terminated,truncated,info=env.step(action)
            if terminated or truncated: break
        actions=np.asarray([x['action'] for x in rows]); raw=np.asarray([x['raw_action'] for x in rows])
        xyz=np.asarray([x['eef'] for x in rows]); obj=np.asarray([x['obj'] for x in rows])
        bases=np.asarray([x['base'] for x in rows]); signs=actions[:,-1]>0
        summary=dict(**metadata, length=len(rows), native_success=bool(env.metrics['success']),
            action_mean=actions.mean(0).tolist(),action_std=actions.std(0).tolist(),
            clipping_fraction=(np.abs(raw)>1).mean(0).tolist(),
            positive_mode_fraction=float(signs.mean()), mode_flip_fraction=float(np.mean(signs[1:]!=signs[:-1])),
            base_displacement=float(np.linalg.norm(bases[-1]-bases[0])),
            base_path_length=float(np.linalg.norm(np.diff(bases,axis=0),axis=1).sum()),
            eef_distance_initial=float(np.linalg.norm(xyz[0]-obj[0])),
            eef_distance_min=float(np.linalg.norm(xyz-obj,axis=1).min()),
            eef_distance_final=float(np.linalg.norm(xyz[-1]-obj[-1])),
            max_metrics={k:max(x['metrics'][k] for x in rows) for k in env.metrics})
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2))
        (a.output/'trajectory.json').write_text(json.dumps(rows,separators=(',',':')))
        print(json.dumps(summary),flush=True)
    finally: env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--spec',type=Path,required=True)
    p.add_argument('--seed',type=int,default=80000000)
    p.add_argument('--control',choices=['original','achieved','fixed_base'],default='original')
    p.add_argument('--render',action='store_true');p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
