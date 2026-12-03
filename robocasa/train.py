"""Fresh 196,608-step baseline training with the archived task configuration."""
from pathlib import Path
from copy import deepcopy
import argparse,json
from evaluate import environment_class,compatible_settings
ROOT=Path(__file__).resolve().parent

def main():
    import torch
    from stable_baselines3 import PPO,SAC
    from stable_baselines3.common.vec_env import SubprocVecEnv
    from stable_baselines3.common.callbacks import BaseCallback
    from cogrow.robocasa.informed_policy import InformedHeadPolicy,InformedExtractor
    p=argparse.ArgumentParser()
    p.add_argument('--run',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    settings=json.loads((ROOT/'results/original_settings'/f'{a.run}.json').read_text())
    if settings['method']=='cogrow':
        p.error('Use cogrow/robotics/train.py for online CoGrow, which includes planner-driven revisions.')
    pair=compatible_settings(dict(curriculum=settings['initial_curriculum'],config=settings['initial_config']))
    curriculum,config=pair['curriculum'],pair['config']
    record=next(r for r in json.loads((ROOT/'weights/index.json').read_text()) if r['run_id']==a.run)
    E=environment_class(record['task'],False)
    mode='sparse' if settings['method']=='ppo' else 'curriculum'
    def make():return E(record['task'],curriculum,config,reward_mode=mode,horizon=450,training=True)
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    env=SubprocVecEnv([make for _ in range(settings['num_envs'])],start_method='spawn')
    def save(model):
        if model.num_timesteps and model.num_timesteps%32768==0:
            dest=a.output/f'{model.num_timesteps:06d}'
            model.save(dest)
            dest.with_name(dest.name+'_settings.json').write_text(json.dumps(pair,indent=2))
    class Callback(BaseCallback):
        def _on_rollout_start(self):save(self.model)
        def _on_step(self):return True
    class Observer:
        def observe(self,infos,dones,learner):pass
        def maybe_development(self,learner):save(learner)
    try:
        if settings['method']=='pqn':
            from cogrow.robotics.pqn_ac import PQNAC
            from stable_baselines3.common.logger import configure
            model=PQNAC(env,seed=0,total_steps=settings['total_steps'],device=a.device)
            model.logger=configure(str(a.output),['csv'])
            model.learn(196608,Observer())
        else:
            if settings['method']=='sac':
                model=SAC('MultiInputPolicy',env,learning_rate=3e-4,gamma=.99,buffer_size=100000,
                    learning_starts=10000,batch_size=256,train_freq=1,gradient_steps=-1,seed=0,device=a.device,
                    policy_kwargs=dict(net_arch=[128,128],features_extractor_class=InformedExtractor))
            else:
                experiment=settings.get('experiment') or {};learner=experiment.get('learner',{})
                policy=InformedHeadPolicy
                if experiment.get('observation')=='compact_geometry':
                    from cogrow.robocasa.optimization import CompactGeometryHeadPolicy
                    policy=CompactGeometryHeadPolicy
                model=PPO(policy,env,learning_rate=config['learning_rate'],n_steps=learner.get('n_steps',256),
                    batch_size=learner.get('batch_size',256),n_epochs=learner.get('n_epochs',4),gamma=config['gamma'],
                    gae_lambda=config['gae_lambda'],clip_range=.2,ent_coef=config['entropy_coef'],vf_coef=.5,max_grad_norm=1.,
                    seed=0,device=a.device,policy_kwargs=dict(log_std_init=-.5))
                if experiment:
                    from cogrow.robocasa.informed_policy import apply_exploration_controls
                    apply_exploration_controls(model.policy,curriculum,experiment.get('initial_exploration',{}))
            model.learn(total_timesteps=196608,callback=Callback())
        save(model)
    finally:env.close()
if __name__=='__main__':main()
