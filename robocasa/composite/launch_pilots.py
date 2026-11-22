"""Launch six independent native composite pilots without replacing prior runs."""
import argparse
import os
from pathlib import Path
import subprocess

p=argparse.ArgumentParser()
p.add_argument('--python',required=True)
p.add_argument('--source',required=True,help='Directory containing the original beat package')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--proxy',default='')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
env={**os.environ,'PYTHONPATH':a.source,'OMP_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','MUJOCO_GL':'egl'}
for task in ['PrepareCoffee','PrepareToast','ArrangeTea']:
    for method in ['cogrow','strong_prior']:
        target=a.output/f'{task}_{method}'
        if target.exists():
            print('Existing run retained:',target);continue
        command=[a.python,str(Path(__file__).with_name('train_composite.py')),
                 '--task',task,'--method',method,'--output',str(target),'--proxy',a.proxy]
        with (a.output/f'{task}_{method}.log').open('w') as log:
            child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(task,method,child.pid,flush=True)
