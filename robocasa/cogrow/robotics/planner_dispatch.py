"""Dispatch only explicit run-local planner requests to the authenticated host.

No authentication material is copied. The existing evidence-only sandbox is
preserved. Each request causes at most one original planner invocation.
"""
import argparse,json,os,time,uuid,fcntl
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def atomic(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)


def submit(queue,prompt,**kwargs):
    queue.mkdir(parents=True,exist_ok=True)
    key=uuid.uuid4().hex;request=queue/(key+'.request.json');response=queue/(key+'.response.json')
    atomic(request,dict(prompt=prompt,kwargs=kwargs,submitted_at=time.time(),request_id=key))
    deadline=time.monotonic()+kwargs['timeout_seconds']+90
    while time.monotonic()<deadline:
        if response.exists():
            result=json.loads(response.read_text())
            if result['status']!='ok':raise RuntimeError('Planner dispatcher: '+result['error'])
            return result['decision']
        time.sleep(1)
    raise TimeoutError('Authenticated planner dispatcher did not return within its deadline')


def serve(study):
    from cogrow.planner import run_codex_json
    os.environ.pop('COGROW_PLANNER_DISPATCH_DIR',None)
    queue=study/'planner_dispatch';queue.mkdir(exist_ok=True)
    lock=(queue/'server.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def execute(path):
        request=json.loads(path.read_text());kwargs=request['kwargs'];key=request['request_id']
        output=Path(kwargs['output_dir']).resolve()
        try:
            output.relative_to(study.resolve())
            if kwargs['model']!='gpt-6-luna' or kwargs['reasoning_effort']!='max':raise ValueError('Unexpected planner model')
            if not kwargs.get('isolated_evidence_only') or kwargs.get('session_dir'):raise ValueError('Evidence-only fresh sessions required')
            if not 1<=kwargs['timeout_seconds']<=900:raise ValueError('Invalid timeout')
            # Only the authenticated host may select a proxy via COGROW_PROXY.
            kwargs['proxy'] = ''
            decision=run_codex_json(request['prompt'],**kwargs)
            value=dict(status='ok',decision=decision,completed_at=time.time(),execution_host='compute-node')
        except Exception as error:
            value=dict(status='error',error=str(error),completed_at=time.time(),execution_host='compute-node')
        atomic(queue/(key+'.response.json'),value)
        path.rename(queue/(key+'.processed.json'))
        return value['status']
    futures={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            for future,path in list(futures.items()):
                if future.done():
                    print(json.dumps(dict(request=path.name,status=future.result())),flush=True);del futures[future]
            for path in sorted(queue.glob('*.request.json')):
                if len(futures)>=4:break
                claimed=path.with_name(path.name.replace('.request.json','.working.json'))
                path.rename(claimed);futures[pool.submit(execute,claimed)]=claimed
            atomic(queue/'status.json',dict(active=len(futures),pending=len(list(queue.glob('*.request.json'))),
                observed_at=time.time(),pid=os.getpid(),host='compute-node',sandbox='original evidence-only bwrap'))
            time.sleep(2)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,type=Path);a=p.parse_args();serve(a.study.resolve())
