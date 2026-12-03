"""Parallel, per-episode-seeded native evaluation; zero training interactions."""
from copy import deepcopy
import importlib
import multiprocessing as mp
from pathlib import Path
import traceback
import numpy as np


def _worker(pipe, env_module, env_name, task, curriculum, config, reward_mode, horizon):
    import torch
    from stable_baselines3 import PPO
    from cogrow.robotics.train import evaluate
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    env=None
    try:
        cls=getattr(importlib.import_module(env_module),env_name)
        env=cls(task,curriculum,config,reward_mode=reward_mode,horizon=horizon,training=False)
        pipe.send(('ready',None))
        while True:
            request=pipe.recv()
            if request is None:break
            path,curriculum,config,episodes,seed=request
            model=PPO.load(path,device='cpu')
            result=evaluate(model,env,curriculum,config,episodes,seed)
            pipe.send(('result',result))
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        if env is not None:env.close()
        pipe.close()


class ParallelNativeEvaluation:
    def __init__(self, reference_env, env_class, task, curriculum, config, reward_mode, horizon, workers, output):
        self._prior=reference_env.get_prior()
        self._reward_source=reference_env.native_reward_source()
        self._metrics=deepcopy(reference_env._metrics)
        self.horizon=horizon;self.output=Path(output);self.workers=workers
        reference_env.close()
        context=mp.get_context('spawn');self.connections=[];self.processes=[]
        try:
            for _ in range(workers):
                parent,child=context.Pipe()
                process=context.Process(target=_worker,args=(child,env_class.__module__,env_class.__name__,
                    task,curriculum,config,reward_mode,horizon))
                process.start();child.close();self.connections.append(parent);self.processes.append(process)
            for connection in self.connections:
                tag,value=connection.recv()
                if tag!='ready':raise RuntimeError(value)
        except BaseException:
            self.close();raise

    def get_prior(self):
        prior=deepcopy(self._prior)
        prior['evaluation_sampling']='Each episode seeds Python/NumPy/Torch with its explicit cohort seed; parallel scheduling cannot change action samples. Fresh native root resets only.'
        return prior

    def native_reward_source(self):return self._reward_source

    def evaluate_parallel(self,model,curriculum,config,episodes,seed):
        path=self.output/'evaluation_model.zip';model.save(path)
        batches=np.array_split(np.arange(episodes),min(episodes,self.workers))
        for connection,batch in zip(self.connections,batches):
            connection.send((str(path),curriculum,config,len(batch),seed+int(batch[0])))
        parts=[]
        for connection in self.connections[:len(batches)]:
            tag,value=connection.recv()
            if tag!='result':raise RuntimeError(value)
            parts.append(value)
        steps=sum(p['environment_steps'] for p in parts)
        successes=sum(p['successes'] for p in parts)
        return dict(episodes=episodes,successes=successes,success_rate=successes/episodes,
            mean_episode_length=sum(p['mean_episode_length']*p['episodes'] for p in parts)/episodes,
            phase_frames=np.array([p['phase_frames'] for p in parts]).sum(0).tolist(),
            mean_metrics={k:sum(p['mean_metrics'][k]*p['environment_steps'] for p in parts)/max(1,steps) for k in self._metrics},
            environment_steps=steps,seed_start=seed,evaluation_workers=len(parts),
            sampling='independent per-episode action RNG; invariant to worker count')

    def close(self):
        for connection in self.connections:
            try:connection.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
        for process in self.processes:
            process.join(20)
            if process.is_alive():process.terminate();process.join(10)
        for connection in self.connections:connection.close()
        self.connections=[];self.processes=[]
