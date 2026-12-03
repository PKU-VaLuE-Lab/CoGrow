"""Launch six independent native composite pilots without replacing prior runs."""
import argparse
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--python',required=True)
p.add_argument('--source',required=True,help='Directory containing the original cogrow package')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--proxy',default='')
p.add_argument('--baseline',choices=['ai_prior','strong_prior'],default='ai_prior')
p.add_argument('--scenes',type=Path,help='Directory of task-named initial-scene PNGs for the one-shot VLM prior')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
env={**os.environ,'PYTHONPATH':a.source,'OMP_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MUJOCO_GL':'egl'}
trainer=str(Path(__file__).with_name('train_composite.py'))
for task in ['PrepareCoffee','PrepareToast','ArrangeTea']:
    shared=[]
    if a.baseline=='ai_prior':
        prior_dir=a.output/(task+'_initial')
        spec=prior_dir/'initial_ai_reward.json'
        if not spec.is_file():
            if a.scenes is None:p.error('--scenes is required to generate the initial VLM rewards')
            subprocess.run([a.python,trainer,'--task',task,'--method','ai_prior','--output',str(prior_dir),
                            '--write-prior-only','--prior-scene',str(a.scenes/(task+'.png')),'--proxy',a.proxy],env=env,check=True)
        shared=['--initial-ai-reward',str(spec)]
    for method in ['cogrow',a.baseline]:
        target=a.output/(f'{task}_cogrow_ai' if method=='cogrow' and shared else f'{task}_{method}')
        if target.exists():
            print('Existing run retained:',target);continue
        command=[a.python,trainer,
                 '--task',task,'--method',method,'--output',str(target),'--proxy',a.proxy,*shared]
        with target.with_suffix('.log').open('w') as log:
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(task,method,child.pid,flush=True)
