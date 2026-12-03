"""Launch the original training entrypoint using a retained run configuration."""
from pathlib import Path
import argparse,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--run',required=True)
p.add_argument('--ai-prior',action='store_true',help='Use one AI-designed fixed reward with a fixed PPO run config')
p.add_argument('--prior-scene',help='Native reset image for one-shot VLM reward generation')
p.add_argument('--initial-ai-reward',help='Reuse the same saved AI reward in a fixed AI or CoGrow run')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--proxy',default=os.environ.get('HTTPS_PROXY',''))
p.add_argument('--device',default='cpu')
a=p.parse_args()
s=json.loads((ROOT/'results/original_settings'/f'{a.run}.json').read_text())
if a.ai_prior:
    if s['method']!='fixed':p.error('--ai-prior takes a fixed PPO run configuration')
    s['method']='ai_prior'
out=a.output.resolve()
command=[sys.executable,'-m','cogrow.robotics.train','--output',str(out),'--device',a.device,'--proxy',a.proxy]
if a.prior_scene:command.extend(['--prior-scene',str(Path(a.prior_scene).resolve())])
if a.initial_ai_reward:command.extend(['--initial-ai-reward',str(Path(a.initial_ai_reward).resolve())])
for key in ['benchmark','task','method','cogrow_learner','seed','total_steps','num_envs','horizon','eval_interval','dev_episodes','final_episodes','dev_seed_base','final_seed_base','model','robocasa_interface','planner_review_trigger','planner_focus_handoff','planner_max_calls','eval_workers']:
    if key in s:command.extend(['--'+key.replace('_','-'),str(s[key])])
for key in ['sac_value_feedback','native_action_likelihood','native_clipped_action_likelihood','native_success_credit','skip_final_test']:
    if s.get(key):command.append('--'+key.replace('_','-'))
if s.get('experiment'):
    config=out.parent/(out.name+'_experiment.json')
    config.parent.mkdir(parents=True,exist_ok=True)
    config.write_text(json.dumps(s['experiment'],indent=2))
    command.extend(['--experiment-config',str(config)])
subprocess.run(command,cwd=ROOT,check=True)
