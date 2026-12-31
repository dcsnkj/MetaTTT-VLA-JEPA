"""Closed-loop task execution and strict complete-matrix accounting.

No synthetic fallback is used by the real runner. Tests may inject a fake environment.
Task termination and task success are deliberately distinct.
"""
from __future__ import annotations
import hashlib,json
from collections import defaultdict
import numpy as np
from metattt.evaluation.libero_policy import (LiberoActionChunkBuffer,libero_policy_state,
    libero_step_signals,rotate_libero_image)


def prepare_policy_images(observation,size=224):
    import cv2
    return [cv2.resize(rotate_libero_image(observation[name]),(size,size),interpolation=cv2.INTER_AREA)
            for name in ('agentview_image','robot0_eye_in_hand_image')]


def run_policy_episode(environment,initial_state,instruction,predict_chunk,action_statistics,*,
                       horizon,seed,chunk_size=7,settling_steps=10,image_size=224):
    if horizon<=0 or settling_steps<0:raise ValueError('Invalid episode budget')
    environment.seed(seed);environment.reset()
    observation=environment.set_init_state(initial_state)
    initial_observation_sha256=hashlib.sha256(np.ascontiguousarray(observation['agentview_image']).tobytes()).hexdigest()
    for _ in range(settling_steps):
        observation,reward,done,_=environment.step([0,0,0,0,0,0,-1])
        signals=libero_step_signals(environment,reward=reward,done=done)
    signals=libero_step_signals(environment,reward=0,done=False)
    success_before_policy=signals.success
    action_buffer=LiberoActionChunkBuffer(chunk_size=chunk_size,action_statistics=action_statistics)
    trace=[];inferences=0
    if not signals.success:
        for step in range(horizon):
            normalized=None
            if action_buffer.needs_inference:
                images=prepare_policy_images(observation,image_size)
                state=libero_policy_state(observation)[None,None,:]
                normalized=np.asarray(predict_chunk(images,instruction,state),dtype=np.float32)
                if normalized.shape!=(chunk_size,7):raise ValueError('Wrong normalized action chunk shape')
                inferences+=1
            action=action_buffer.consume(normalized)
            observation,reward,done,_=environment.step(action.simulator)
            signals=libero_step_signals(environment,reward=reward,done=done)
            trace.append({'policy_step':step,'action':action.simulator.tolist(),
                          'reward':signals.reward,'done':signals.done,'success':signals.success})
            if signals.success:break
    return {'status':'completed','success':bool(signals.success),
            'policy_steps':len(trace),'policy_inferences':inferences,'settling_steps':settling_steps,
            'success_before_policy':success_before_policy,
            'success_source':'canonical_libero_task_predicate',
            'initial_observation_sha256':initial_observation_sha256,'trace':trace}


def validate_result(job,record):
    for key in ('job_key','pair_key','condition','benchmark','suite','task_name','init_state_index','action_seed'):
        if record.get(key)!=job[key]:raise ValueError(f'Result identity mismatch: {key}')
    if record.get('status')=='completed':
        if type(record.get('success')) is not bool:raise ValueError('Completed result needs a Boolean task outcome')
        if record.get('success_source')!='canonical_libero_task_predicate':raise ValueError('Not a task-success result')
    elif record.get('status')!='error':raise ValueError('Unknown result status')


def summarize_complete_matrix(jobs,records):
    expected={j['job_key']:j for j in jobs}
    if len(expected)!=len(jobs):raise ValueError('Duplicate matrix job')
    by_key={}
    for r in records:
        key=r.get('job_key')
        if key not in expected:raise ValueError('Unexpected result outside matrix')
        if key in by_key:raise ValueError('Duplicate result for one job; do not pick favorable attempts')
        validate_result(expected[key],r);by_key[key]=r
    missing=sorted(set(expected)-set(by_key))
    errors=sorted(k for k,r in by_key.items() if r['status']=='error')
    completed={k:r for k,r in by_key.items() if r['status']=='completed'}
    report={'status':'INCOMPLETE' if missing or errors else 'COMPLETE',
            'expected_jobs':len(jobs),'completed_jobs':len(completed),'missing_jobs':len(missing),
            'error_jobs':len(errors),'missing_job_keys':missing,'error_job_keys':errors,
            'final_success_rates':None,'final_paired_changes':None}
    if missing or errors:return report
    # Identity fields are mandatory; a hash of mere intended settings is not enough.
    identities=('protocol_sha256','matrix_sha256','checkpoint_sha256','runtime_config_sha256','code_identity_digest')
    for field in identities:
        values={r.get(field) for r in completed.values()}
        if None in values or len(values)!=1:raise ValueError(f'Unmatched study identity: {field}')
    for condition in ('no_ttt','related','irrelated1','irrelated2'):
        values={r.get('adapter_checkpoint_sha256') for r in completed.values() if r['condition']==condition}
        if condition=='no_ttt':
            if values!={None}:raise ValueError('Baseline must not load an adapted checkpoint')
        elif len(values)!=1 or None in values:raise ValueError('Condition uses missing or mixed adapted checkpoints')
    buckets=defaultdict(list)
    for r in completed.values():buckets[(r['benchmark'],r['suite'],r['condition'])].append(r)
    rates=[];changes=[]
    for (benchmark,suite,condition),rows in sorted(buckets.items()):
        rates.append({'benchmark':benchmark,'suite':suite,'condition':condition,
            'successes':sum(r['success'] for r in rows),'episodes':len(rows),
            'success_rate':sum(r['success'] for r in rows)/len(rows)})
        if condition=='no_ttt':continue
        baseline={r['pair_key']:r for r in buckets[(benchmark,suite,'no_ttt')]}
        if set(baseline)!={r['pair_key'] for r in rows}:raise ValueError('Paired evaluation coverage mismatch')
        recovered=sum(r['success'] and not baseline[r['pair_key']]['success'] for r in rows)
        regressed=sum(not r['success'] and baseline[r['pair_key']]['success'] for r in rows)
        n=len(rows)
        base_names={j['task_name'] for j in jobs if j['benchmark']=='libero' and j['suite']==suite}
        interval=paired_cluster_interval(rows,baseline,base_names)
        changes.append({'benchmark':benchmark,'suite':suite,'condition':condition,
            'episodes':n,'recovered':recovered,'regressed':regressed,
            'net_success_count_change':recovered-regressed,'uncertainty':interval,
            'success_rate_change_percentage_points':100*(recovered-regressed)/n,
            'descriptive_change':'increase' if recovered>regressed else 'decrease' if recovered<regressed else 'unchanged'})
    def grouped_rates(dimensions):
        grouped=defaultdict(list)
        for row in completed.values():
            grouped[tuple(row.get(k) for k in dimensions)].append(row)
        output=[]
        for key,items in sorted(grouped.items(),key=lambda kv:tuple(str(v) for v in kv[0])):
            successes=sum(r['success'] for r in items)
            output.append(dict(zip(dimensions,key),episodes=len(items),successes=successes,success_rate=successes/len(items)))
        return output
    report.update(final_success_rates=rates,final_paired_changes=changes,
        benchmark_totals=grouped_rates(('benchmark','condition')),
        per_task=grouped_rates(('benchmark','suite','task_name','condition')),
        per_perturbation=grouped_rates(('benchmark','suite','perturbation_category','difficulty_level','condition')))
    return report


def paired_cluster_interval(rows,baseline,base_task_names,seed=7,repetitions=10000):
    """Percentile bootstrap of paired deltas, clustering Plus variants by base task.

    An uncertainty summary across the evaluated task clusters, not proof of
    generalization to unseen tasks. Never treats correlated perturbations as IID.
    """
    clusters=defaultdict(lambda:[0,0])
    for row in rows:
        candidates=[n for n in base_task_names if row['task_name'].startswith(n)]
        if not candidates:raise ValueError('Cannot bind variant to its original task cluster')
        name=max(candidates,key=len)
        clusters[name][0]+=int(row['success'])-int(baseline[row['pair_key']]['success'])
        clusters[name][1]+=1
    values=np.asarray([clusters[k] for k in sorted(clusters)],dtype=float)
    rng=np.random.default_rng(seed)
    samples=rng.integers(0,len(values),size=(repetitions,len(values)))
    totals=values[samples].sum(axis=1)
    quantiles=np.quantile(100*totals[:,0]/totals[:,1],[.025,.975]).tolist()
    return {'method':'paired base-task cluster bootstrap percentile',
            'confidence_level':.95,'replicates':repetitions,'seed':seed,
            'task_clusters':len(values),'percentage_point_interval':quantiles,
            'interval_excludes_zero':quantiles[0]>0 or quantiles[1]<0}
