"""Small, budget-matched CoGrow / fixed strong-prior native composite pilot."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from types import SimpleNamespace

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.logger import configure
from cogrow_core.algorithms.ppo.sb3_policy import HeadActorCriticPolicy
from composite_env import CompositeEnv, TASKS, root_spec, strong_spec

def interface(variant):
    if variant=='v3':
        from native_v3_env import NativeV3Env,root_spec,strong_spec
        return NativeV3Env,root_spec,strong_spec
    if variant=='v2':
        from native_v2_env import NativeV2Env,root_spec,strong_spec
        return NativeV2Env,root_spec,strong_spec
    from composite_env import CompositeEnv,root_spec,strong_spec
    return CompositeEnv,root_spec,strong_spec

def write(path, data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n')

class Census(BaseCallback):
    def __init__(self):
        super().__init__(); self.episodes=[]; self.active={}
    def _on_step(self):
        for i,info in enumerate(self.locals['infos']):
            row=self.active.setdefault(i,dict(length=0,max_metrics={},training_return=0.))
            row['training_return']+=float(self.locals['rewards'][i])
            row['length']+=1
            row['last_metrics']=dict(info['metrics'])
            if 'diagnostics' in info:
                row['last_diagnostics']=dict(info['diagnostics'])
                row['max_diagnostics']={k:max(row.get('max_diagnostics',{}).get(k,0),v)
                                        for k,v in info['diagnostics'].items()}
            for k,v in info['metrics'].items(): row['max_metrics'][k]=max(row['max_metrics'].get(k,0),v)
            if self.locals['dones'][i]:
                self.episodes.append(dict(**row,success=info['is_success'],terminal_metrics=info['metrics']))
                self.active.pop(i)
        return True

def evaluate_serial(model, env, spec, episodes, seed):
    env.set_spec(spec)
    records=[]
    for i in range(episodes):
        random.seed(seed+i);np.random.seed(seed+i);torch.manual_seed(seed+i)
        obs,_=env.reset(seed=seed+i)
        maxima={k:0. for k in env.metrics}
        for step in range(env.horizon):
            action,_=model.predict(obs,deterministic=False)
            obs,_,terminated,truncated,info=env.step(action)
            maxima={k:max(maxima[k],v) for k,v in info['metrics'].items()}
            if terminated or truncated:break
        records.append(dict(seed=seed+i,success=info['is_success'],length=step+1,
                            max_metrics=maxima,terminal_metrics=info['metrics']))
    return dict(episodes=episodes,successes=sum(r['success'] for r in records),
                environment_steps=sum(r['length'] for r in records),records=records)

def evaluate_part(job):
    checkpoint,task,spec,episodes,seed,path=job[:6]
    variant=job[6] if len(job)>6 else 'v1'
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    learner=PPO.load(checkpoint,device='cpu')
    env=interface(variant)[0](task,spec,seed)
    try:
        result=evaluate_serial(learner,env,spec,episodes,seed)
        write(path,result)
        return result
    finally:env.close()

def evaluate(model,env,spec,episodes,seed,output,workers):
    output.mkdir(parents=True,exist_ok=True)
    checkpoint=output/'policy.zip';model.save(checkpoint)
    jobs=[];offset=0
    for i in range(min(workers,episodes)):
        count=episodes//min(workers,episodes)+(i<episodes%min(workers,episodes))
        variant={'NativeV2Env':'v2','NativeV3Env':'v3'}.get(type(env).__name__,'v1')
        jobs.append((str(checkpoint),env.task,spec,count,seed+offset,output/f'shard_{i}.json',variant))
        offset+=count
    with ProcessPoolExecutor(max_workers=len(jobs),mp_context=multiprocessing.get_context('spawn')) as pool:
        parts=list(pool.map(evaluate_part,jobs))
    rows=[r for part in parts for r in part['records']]
    return dict(episodes=episodes,successes=sum(r['success'] for r in rows),
                environment_steps=sum(r['length'] for r in rows),records=rows)

def summary(result):
    rows=result['records']; keys=rows[0]['max_metrics']
    return dict(episodes=len(rows),successes=result['successes'],
        mean_episode_max={k:float(np.mean([r['max_metrics'][k] for r in rows])) for k in keys},
        mean_terminal={k:float(np.mean([r['terminal_metrics'][k] for r in rows])) for k in keys})

def make_env(task,spec,seed,variant):
    def create(): return interface(variant)[0](task,spec,seed)
    return create

def learn(model, spec, count, output, label):
    model.get_env().env_method('set_spec',spec)
    model._last_obs=None  # Begin each declared block at fresh native states.
    census=Census()
    model.learn(count,reset_num_timesteps=False,callback=census)
    census.partial_episodes=[dict(**row,env_index=i,complete=False,success=None)
                            for i,row in census.active.items()]
    model.save(output/(label+'.zip'))
    write(output/(label+'_spec.json'),spec)
    write(output/(label+'_training.json'),dict(steps=count,episodes=census.episodes,
          partial_episodes=census.partial_episodes))
    return census

def ask(prior, spec, history, census, output, model, proxy):
    from cogrow.planner import run_codex_json
    from cogrow_core.planning.prompts import read_prompt
    folder=output/'planner'; folder.mkdir()
    evidence=folder/'evidence'; evidence.mkdir()
    payload=dict(prior=prior,spec=spec,development=history,
                 completed_training_episodes=census.episodes[-128:],
                 partial_training_fragments=getattr(census,'partial_episodes',[]))
    write(evidence/'current_run.json',payload)
    prompt_file = ("robocasa/composite_native.txt" if prior.get("feature_version") in ("native_v2", "native_v3")
                   else "robocasa/composite.txt")
    contract = read_prompt(prompt_file)
    prompt=contract+'\nCURRENT RUN\n'+json.dumps(payload)
    (folder/'prompt.txt').write_text(prompt)
    proposal=run_codex_json(prompt,repo_root=Path(__file__).parent,output_dir=folder,
        model=model,reasoning_effort='max',proxy=proxy,timeout_seconds=240,
        isolated_evidence_only=True)
    write(folder/'decision.json',proposal)
    if proposal['action']=='keep': return None
    leaves=proposal['leaves']; sources=proposal['head_sources']
    if not 1<=len(leaves)<=3 or len(sources)!=len(leaves):raise ValueError('Expected 1..3 leaves')
    for leaf,source in zip(leaves,sources):
        if leaf['until'] not in prior.get('handoff_keys',('done1','done2','success')) or source not in range(len(spec)):raise ValueError('Invalid handoff/source')
        w=leaf['weights']
        if not w or set(w)-set(prior.get('reward_keys',('reach1','place1','reach2','place2','finish'))):raise ValueError('Invalid reward metric')
        if any(not np.isfinite(v) or v<0 for v in w.values()) or sum(w.values())>1.000001:raise ValueError('Invalid reward weights')
    if leaves[-1]['until']!='success':raise ValueError('Last leaf must retain native success')
    return leaves,sources

def main(a):
    a.output.mkdir(parents=True,exist_ok=a.resume or a.evaluate_only)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    start=time.monotonic()
    if a.evaluate_only:
        config=json.loads((a.output/'config.json').read_text())
        env=interface(config.get('variant','v1'))[0](a.task,seed=a.seed+1000)
        try:
            learner=PPO.load(a.output/'selected.zip',device='cpu')
            spec=json.loads((a.output/'selected_spec.json').read_text())
            final=evaluate(learner,env,spec,a.test_episodes,92000000+a.seed*10000,a.output/'test_parts',a.eval_workers)
            write(a.output/'test.json',final)
            write(a.output/'status.json',dict(status='complete',training_steps_spent=config['steps']+config.get('previous_steps',0),
                pilot=True,successes=final['successes'],test_episodes=final['episodes'],
                planner_revision=(a.output/'paired_comparison.json').exists()))
        finally:env.close()
        return
    env_class,root,prior_spec=interface(a.variant)
    spec=prior_spec(a.task) if a.method=='strong_prior' else root()
    if a.initial_spec_path is not None:spec=json.loads(a.initial_spec_path.read_text())
    env=None
    evaluation=env_class(a.task,spec,a.seed+1000)
    try:
        prior=evaluation.prior();write(a.output/'native_task.json',prior)
        if a.method=='ai_prior' or a.initial_ai_reward or a.write_prior_only:
            from cogrow.robocasa.initial_reward import initial_weights
            if a.method not in ('ai_prior','cogrow') or a.initial_spec_path:
                raise ValueError('Choose one reward source for ai_prior or cogrow')
            saved=a.output/'initial_ai_reward.json'
            source=saved if a.resume and saved.exists() else a.initial_ai_reward
            keys=prior.get('reward_keys',root()[0]['weights'].keys())
            weights=initial_weights(a.task,prior,keys,'native + 2*(Phi_next-Phi)',a.output,
                                    a.model,a.proxy,source,a.prior_scene)
            spec=[dict(until='success',weights=weights)]
            evaluation.set_spec(spec)
        if a.write_prior_only:return
        env=SubprocVecEnv([make_env(a.task,spec,a.seed+i,a.variant) for i in range(a.num_envs)],start_method='spawn')
        write(a.output/('resume_config.json' if a.resume else 'config.json'),dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
              initial_spec=spec,phase_capacity=3,width=128,
              training_budget_includes_both_candidate_branches=True,evaluation_budget_separate=True))
        if a.initial_checkpoint is not None:
            learner=PPO.load(a.initial_checkpoint,env=env,device='cpu')
            learner.seed=a.seed;learner.set_random_seed(a.seed)
        else:
            learner=PPO(HeadActorCriticPolicy,env,n_steps=128,batch_size=256,n_epochs=6,
                learning_rate=3e-4,gamma=.99,gae_lambda=.95,ent_coef=.001,vf_coef=.5,
                clip_range=.2,max_grad_norm=1.,seed=a.seed,device='cpu',
                policy_kwargs=dict(log_std_init=-1.5))
            if a.base_std is not None:
                start_index,end_index=evaluation.native.robots[0].composite_controller._action_split_indexes['base']
                with torch.no_grad():learner.policy.log_std[:,start_index:end_index].fill_(np.log(a.base_std))
        learner.set_logger(configure(str(a.output/'training'),['csv']))
        write(a.output/'initialization.json',dict(
            restored_checkpoint=a.initial_checkpoint is not None,
            policy_timesteps=int(learner.num_timesteps),ppo_updates=int(learner._n_updates),
            optimizer_state_entries=len(learner.policy.optimizer.state),
            prior_algorithm_training_cost=a.previous_steps))
        history=[]; spent=0
        block=a.steps//4
        for stage in range(2):
            saved=a.output/f'warm_{stage+1}.zip'
            if a.resume and saved.exists():
                learner=PPO.load(saved,env=env,device='cpu')
                learner.set_logger(configure(str(a.output/'resumed_training'),['csv']))
                saved_training=json.loads((a.output/f'warm_{stage+1}_training.json').read_text())
                census=SimpleNamespace(episodes=saved_training['episodes'],
                    partial_episodes=saved_training.get('partial_episodes',[]))
            else:census=learn(learner,spec,block,a.output,f'warm_{stage+1}')
            spent+=block
            result_path=a.output/f'development_{stage+1}.json'
            result=(json.loads(result_path.read_text()) if a.resume and result_path.exists() else
                evaluate(learner,evaluation,spec,a.dev_episodes,80000000+a.seed*10000,
                         a.output/f'dev_{stage+1}_parts',a.eval_workers))
            write(a.output/f'development_{stage+1}.json',result)
            history.append(dict(training_steps=spent+a.previous_steps,**summary(result)))
            write(a.output/'status.json',dict(status='training',training_steps_spent=spent+a.previous_steps,development=history))
            print(a.task,a.method,spent,history[-1],flush=True)
        proposal=None
        if a.method=='cogrow' and history[-1]['successes']<=history[-2]['successes']:
            try:proposal=ask(prior,spec,history,census,a.output,a.model,a.proxy)
            except Exception as error:
                write(a.output/'planner_error.json',dict(error=repr(error)))
        if proposal:
            candidate_spec,sources=proposal
            candidate=PPO.load(a.output/'warm_2.zip',env=env,device='cpu')
            candidate.policy.remap_heads(sources)
            candidate.set_logger(configure(str(a.output/'candidate_training'),['csv']))
            learn(candidate,candidate_spec,block,a.output,'candidate')
            candidate_result=evaluate(candidate,evaluation,candidate_spec,a.dev_episodes,81000000+a.seed*10000,a.output/'candidate_dev_parts',a.eval_workers)
            learn(learner,spec,block,a.output,'incumbent')
            incumbent_result=evaluate(learner,evaluation,spec,a.dev_episodes,81000000+a.seed*10000,a.output/'incumbent_dev_parts',a.eval_workers)
            spent+=2*block
            accepted=candidate_result['successes']>=incumbent_result['successes']
            write(a.output/'paired_comparison.json',dict(candidate=candidate_result,
                  incumbent=incumbent_result,accepted=accepted))
            if accepted:learner,spec=candidate,candidate_spec
        else:
            learn(learner,spec,a.steps-spent,a.output,'continued')
            spent=a.steps
        learner.save(a.output/'selected.zip');write(a.output/'selected_spec.json',spec)
        final=evaluate(learner,evaluation,spec,a.test_episodes,92000000+a.seed*10000,a.output/'test_parts',a.eval_workers)
        write(a.output/'test.json',final)
        write(a.output/'status.json',dict(status='complete',training_steps_spent=spent+a.previous_steps,
            additional_training_steps=spent,optimizer_and_counters_restored=a.initial_checkpoint is not None,
            selected_policy_timesteps=int(learner.num_timesteps),ppo_updates=int(learner._n_updates),
            pilot=True,successes=final['successes'],test_episodes=final['episodes'],
            seconds=time.monotonic()-start,planner_revision=proposal is not None))
        print(a.task,a.method,'complete',summary(final),flush=True)
    finally:
        if env is not None:env.close()
        evaluation.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=TASKS,required=True)
    p.add_argument('--method',choices=['cogrow','ai_prior','strong_prior','weak_prior'],required=True)
    p.add_argument('--write-prior-only',action='store_true',help='Save a shared reward before starting either learner')
    p.add_argument('--prior-scene',type=Path,help='Native reset image for VLM reward generation')
    p.add_argument('--initial-ai-reward',type=Path,help='Reuse initial_ai_reward.json for a matched start')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=0)
    p.add_argument('--steps',type=int,default=65536);p.add_argument('--num-envs',type=int,default=4)
    p.add_argument('--dev-episodes',type=int,default=8);p.add_argument('--test-episodes',type=int,default=32)
    p.add_argument('--model',default='gpt-6-luna');p.add_argument('--proxy',default='')
    p.add_argument('--eval-workers',type=int,default=4);p.add_argument('--resume',action='store_true')
    p.add_argument('--variant',choices=['v1','v2','v3'],default='v1')
    p.add_argument('--base-std',type=float,default=None)
    p.add_argument('--initial-checkpoint',type=Path);p.add_argument('--initial-spec',dest='initial_spec_path',type=Path)
    p.add_argument('--previous-steps',type=int,default=0)
    p.add_argument('--evaluate-only',action='store_true')
    main(p.parse_args())
