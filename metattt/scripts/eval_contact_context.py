"""One fixed-checkpoint shard of the full LIBERO/Plus Object+Spatial matrix.

No online model updates, automatic restarts, or cloud-instance operations occur.
Use separate processes/import roots for the two benchmark implementations.
"""
from __future__ import annotations
import argparse,contextlib,gzip,hashlib,json,os,shutil,socket,subprocess,sys,time
from pathlib import Path
from metattt.evaluation.safe_numpy_load import allow_libero_init_state_load
from metattt.evaluation.context_study_runtime import (atomic_json,code_identity,file_sha,
    frozen_identity,get_device,inject_study_adapters,load_model,read_protocol,seed_all)
from metattt.evaluation.context_eval import run_policy_episode,validate_result


@contextlib.contextmanager
def exclusive_worker_lock(path):
    stream=Path(path).open('a+b')
    stream.seek(0,2)
    if stream.tell()==0:stream.write(b'0');stream.flush()
    stream.seek(0)
    try:
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        stream.close();raise RuntimeError('This output is already owned by a live evaluation worker')
    try:yield
    finally:
        stream.seek(0)
        if os.name=='nt':msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
        stream.close()


def main():
    p=argparse.ArgumentParser()
    for name in ('checkpoint','protocol','matrix','benchmark-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--benchmark',choices=('libero','libero_plus'),required=True)
    p.add_argument('--condition',choices=('no_ttt','related','irrelated1','irrelated2'),required=True)
    p.add_argument('--adapter-checkpoint',type=Path)
    p.add_argument('--device',default='npu:0')
    p.add_argument('--num-shards',type=int,default=1);p.add_argument('--shard-index',type=int,default=0)
    p.add_argument('--render-backend',choices=('osmesa','egl'),default='osmesa')
    p.add_argument('--resume',action='store_true');p.add_argument('--retry-errors',action='store_true')
    p.add_argument('--preflight-only',action='store_true',help='Validate environment and complete suite names; no rollout')
    a=p.parse_args();protocol=read_protocol(a.protocol)
    if not 0<=a.shard_index<a.num_shards:raise ValueError('Invalid shard')
    if (a.condition=='no_ttt')!=(a.adapter_checkpoint is None):raise ValueError('Only baseline omits the adapter checkpoint')
    if file_sha(a.matrix)!=protocol['evaluation']['matrix_sha256']:raise ValueError('Matrix digest mismatch')
    all_jobs=[json.loads(l) for l in a.matrix.read_text(encoding='utf-8').splitlines() if l.strip()]
    if len(all_jobs)!=23680 or len({j['job_key'] for j in all_jobs})!=23680:raise ValueError('Not the full unique matrix')
    condition_jobs=[j for j in all_jobs if j['condition']==a.condition and j['benchmark']==a.benchmark]
    jobs=[j for i,j in enumerate(condition_jobs) if i%a.num_shards==a.shard_index]
    if not jobs:raise ValueError('Empty shard')
    if a.output.exists() and not a.resume:raise FileExistsError(a.output)
    a.output.mkdir(parents=True,exist_ok=True)
    with exclusive_worker_lock(a.output/'worker.lock'):
        run(a,protocol,all_jobs,jobs)


def run(a,protocol,all_jobs,jobs):
    root=Path(__file__).resolve().parents[2]
    status={'status':'STARTING','pid':os.getpid(),'hostname':socket.gethostname(),
            'benchmark':a.benchmark,'condition':a.condition,'num_shards':a.num_shards,
            'shard_index':a.shard_index,'expected_shard_jobs':len(jobs),'completed_shard_jobs':0,
            'preflight_only':a.preflight_only,'started_unix':time.time()}
    status_path=a.output/'status.json'
    try:
        revision=subprocess.check_output(['git','-C',str(a.benchmark_root),'rev-parse','HEAD'],text=True).strip()
        expected_revision=protocol['evaluation'][a.benchmark]['revision']
        if revision!=expected_revision:raise ValueError('Benchmark revision differs from pinned protocol')
        subprocess.run(['git','-C',str(a.benchmark_root),'diff','--exit-code','HEAD','--','.'],check=True,stdout=subprocess.DEVNULL)
        from metattt.evaluation.libero_config import prepare_libero_config
        prepare_libero_config(dependency_roots=[a.benchmark_root],config_root=a.output/'libero_config',dataset_root=a.output/'unused_datasets')
        os.environ['LIBERO_CONFIG_PATH']=str((a.output/'libero_config').resolve())
        os.environ['MUJOCO_GL']=a.render_backend
        sys.path.insert(0,str(a.benchmark_root.resolve()))
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        if a.benchmark_root.resolve() not in Path(benchmark.__file__).resolve().parents:
            raise ValueError('Imported the wrong LIBERO implementation')
        suites={};indices={}
        for suite_name in ('libero_object','libero_spatial'):
            suite=benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
            expected={j['task_name'] for j in all_jobs if j['benchmark']==a.benchmark and j['suite']==suite_name}
            names=[suite.get_task(i).name for i in range(suite.n_tasks)]
            if len(names)!=len(set(names)) or set(names)!=expected:raise ValueError('Runtime suite is filtered or has incorrect task names')
            suites[suite_name]=suite;indices[suite_name]={n:i for i,n in enumerate(names)}
        identity={'protocol_sha256':file_sha(a.protocol),'matrix_sha256':file_sha(a.matrix),
            'checkpoint_sha256':file_sha(a.checkpoint),
            'runtime_config_sha256':file_sha(a.checkpoint.parent.parent/'config.yaml'),
            'code_identity_digest':hashlib.sha256(json.dumps(code_identity(root),sort_keys=True).encode()).hexdigest(),
            'adapter_checkpoint_sha256':file_sha(a.adapter_checkpoint) if a.adapter_checkpoint else None,
            'benchmark_revision':revision,'benchmark':a.benchmark,'condition':a.condition,
            'render_backend':a.render_backend,'num_shards':a.num_shards,'shard_index':a.shard_index}
        previous=a.output/'identity.json'
        if previous.exists() and json.loads(previous.read_text())!=identity:raise ValueError('Cannot resume with different model/code/protocol identity')
        atomic_json(previous,identity);status['identity']=identity;atomic_json(status_path,status)
        if a.preflight_only:
            status.update(status='ENVIRONMENT_PREFLIGHT_PASS',rollouts_performed=False,
                runtime_suite_counts={n:s.n_tasks for n,s in suites.items()})
            atomic_json(status_path,status);return
        import numpy as np
        import torch
        from PIL import Image
        allow_libero_init_state_load()
        device=get_device(a.device);model=load_model(a.checkpoint,device)
        if a.adapter_checkpoint:
            artifact=torch.load(a.adapter_checkpoint,map_location='cpu',weights_only=False)
            aid=artifact['identity']
            for key in ('condition','protocol_sha256','checkpoint_sha256','runtime_config_sha256'):
                if aid[key]!=identity[key]:raise ValueError(f'Adapter identity mismatch: {key}')
            if aid['code_identity']!=code_identity(root):raise ValueError('Adapter trained with different executable model/data code')
            if artifact['training_history']['optimizer_steps']!=75 or artifact['training_history']['examples_seen']!=300:
                raise ValueError('Adapter is not a complete matched-budget result')
            if artifact.get('frozen_weights_unchanged') is not True:raise ValueError('Missing frozen-weight attestation')
            adapters=inject_study_adapters(model);adapters.load_adapter_state_dict(artifact['adapter_state'])
        model.eval().requires_grad_(False)
        weights_before=frozen_identity(model)
        versions={n:p._version for n,p in model.named_parameters()}
        stats=model.norm_stats[protocol['evaluation']['rollout']['action_statistics_key']]['action']
        chunk_size=int(model.future_action_window_size)+1
        if chunk_size!=7:raise ValueError('Unexpected checkpoint action chunk length')
        results=a.output/'results';results.mkdir(exist_ok=True)
        traces=a.output/'traces';traces.mkdir(exist_ok=True)
        def predict(images,instruction,state):
            with torch.inference_mode():
                response=model.predict_action(batch_images=[[Image.fromarray(x) for x in images]],instructions=[instruction],state=state)
            actions=np.asarray(response['normalized_actions'],dtype=np.float32)
            if actions.shape!=(1,chunk_size,7):raise ValueError('Unexpected action output dimensions')
            return actions[0]
        for job in jobs:
            stem=hashlib.sha256(job['job_key'].encode()).hexdigest();path=results/(stem+'.json')
            if path.exists():
                existing=json.loads(path.read_text(encoding='utf-8'));validate_result(job,existing)
                if any(existing.get(k)!=v for k,v in identity.items()):raise ValueError('Existing job has different run identity')
                if existing['status']=='completed':status['completed_shard_jobs']+=1;continue
                if not a.retry_errors:raise RuntimeError('Previous job error requires explicit --retry-errors')
                archive=a.output/'error_attempts';archive.mkdir(exist_ok=True)
                shutil.copy2(path,archive/(stem+f'.{time.time_ns()}.json'))
            record=dict(job,**{k:v for k,v in identity.items() if k not in job})
            env=None;began=time.monotonic()
            status.update(status='RUNNING',current_job_key=job['job_key']);atomic_json(status_path,status)
            try:
                suite=suites[job['suite']];index=indices[job['suite']][job['task_name']]
                task=suite.get_task(index);initial_states=suite.get_task_init_states(index)
                if job['init_state_index']>=len(initial_states):raise ValueError('Frozen initial-state index is unavailable')
                seed_all(job['action_seed'],device)
                settings=protocol['evaluation']['rollout']
                env=OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(index),
                    camera_heights=settings['camera_resolution'],camera_widths=settings['camera_resolution'],ignore_done=True)
                result=run_policy_episode(env,initial_states[job['init_state_index']],task.language,predict,stats,
                    horizon=settings['policy_horizon'][job['suite']],seed=job['action_seed'],chunk_size=chunk_size,
                    settling_steps=settings['settling_steps'],image_size=settings['policy_image_size'])
                if any(p._version!=versions[n] for n,p in model.named_parameters()):raise ValueError('Model weights changed during fixed evaluation')
                trace_path=traces/(stem+'.json.gz')
                with gzip.open(trace_path,'wt',encoding='utf-8') as stream:json.dump(result.pop('trace'),stream)
                record.update(result,elapsed_seconds=time.monotonic()-began,trace_sha256=file_sha(trace_path),
                              trace_path=str(trace_path),runtime_task_index=index)
                atomic_json(path,record);status['completed_shard_jobs']+=1
            except Exception as error:
                record.update(status='error',success=None,error_type=type(error).__name__,error=str(error),elapsed_seconds=time.monotonic()-began)
                atomic_json(path,record);raise
            finally:
                if env is not None:env.close()
        if frozen_identity(model)!=weights_before:raise ValueError('Fixed evaluation changed model parameters')
        status.update(status='COMPLETE',fixed_weights_unchanged=True,finished_unix=time.time())
        atomic_json(status_path,status)
    except Exception as error:
        status.update(status='FAILED',error_type=type(error).__name__,error=str(error),finished_unix=time.time())
        atomic_json(status_path,status);raise

if __name__=='__main__':main()
