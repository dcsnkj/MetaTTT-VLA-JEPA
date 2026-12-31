import copy
import numpy as np
import pytest
from metattt.evaluation.context_eval import (run_policy_episode,summarize_complete_matrix,
    prepare_policy_images,paired_cluster_interval)
from metattt.scripts.eval_contact_context import exclusive_worker_lock

STATS={'min':[-1]*7,'max':[1]*7,'mask':[True]*6+[False]}

class Env:
    def __init__(self,success_at=None,done=True):self.success_at=success_at;self.done=done;self.n=0
    def obs(self):
        image=np.arange(12,dtype=np.uint8).reshape(2,2,3)
        return {'agentview_image':image,'robot0_eye_in_hand_image':image+1,
                'robot0_eef_pos':np.zeros(3),'robot0_eef_quat':np.array([0,0,0,1]),
                'robot0_gripper_qpos':np.zeros(2)}
    def seed(self,seed):self.seed_value=seed
    def reset(self):self.n=0;return self.obs()
    def set_init_state(self,state):return self.obs()
    def step(self,action):self.n+=1;return self.obs(),0.,self.done,{}
    def _check_success(self):return self.success_at is not None and self.n>=self.success_at


def policy(images,instruction,state):
    assert len(images)==2 and images[0].shape==(224,224,3)
    assert state.shape==(1,1,8)
    actions=np.zeros((7,7),dtype=np.float32);actions[:,6]=.75
    return actions


def test_done_without_success_is_not_a_success_or_early_stop():
    r=run_policy_episode(Env(done=True),None,'pick',policy,STATS,horizon=3,seed=7,settling_steps=0)
    assert r['success'] is False and r['policy_steps']==3
    assert r['policy_inferences']==1
    assert all(x['done'] and not x['success'] for x in r['trace'])
    assert all(x['action'][6]==-1 for x in r['trace'])


def test_real_success_predicate_stops_episode():
    r=run_policy_episode(Env(success_at=2,done=False),None,'pick',policy,STATS,horizon=5,seed=7,settling_steps=0)
    assert r['success'] is True and r['policy_steps']==2
    assert r['success_source']=='canonical_libero_task_predicate'


def test_settling_success_is_recorded_separately():
    r=run_policy_episode(Env(success_at=2),None,'pick',lambda *a:pytest.fail('No policy action expected'),STATS,horizon=5,seed=7,settling_steps=2)
    assert r['success_before_policy'] and r['policy_steps']==0


def test_camera_rotation_preserved():
    e=Env();images=prepare_policy_images(e.obs(),2)
    assert np.array_equal(images[0],e.obs()['agentview_image'][::-1,::-1])


def fixture_results():
    jobs=[];records=[]
    patterns={'no_ttt':[False,True],'related':[True,True],'irrelated1':[False,False],'irrelated2':[True,False]}
    for bench in ('libero','libero_plus'):
        for condition,outcomes in patterns.items():
            for index,success in enumerate(outcomes):
                task=f'task{index}'+('_view_1' if bench=='libero_plus' else '')
                pair=f'{bench}/{task}/0/7'
                job={'job_key':condition+'/'+pair,'pair_key':pair,'condition':condition,
                     'benchmark':bench,'suite':'libero_object','task_name':task,'init_state_index':0,'action_seed':7}
                record=dict(job,status='completed',success=success,success_source='canonical_libero_task_predicate',
                    protocol_sha256='p',matrix_sha256='m',checkpoint_sha256='c',runtime_config_sha256='r',
                    code_identity_digest='code',adapter_checkpoint_sha256=None if condition=='no_ttt' else condition)
                jobs.append(job);records.append(record)
    return jobs,records


def test_complete_paired_success_changes_and_intervals():
    jobs,records=fixture_results();report=summarize_complete_matrix(jobs,records)
    assert report['status']=='COMPLETE' and report['completed_jobs']==16
    changes={r['condition']:r for r in report['final_paired_changes'] if r['benchmark']=='libero'}
    assert changes['related']['success_rate_change_percentage_points']==50
    assert changes['irrelated1']['success_rate_change_percentage_points']==-50
    assert changes['irrelated2']['success_rate_change_percentage_points']==0
    assert changes['irrelated2']['recovered']==changes['irrelated2']['regressed']==1
    assert changes['related']['uncertainty']['task_clusters']==2


def test_missing_or_error_job_prevents_final_success_claim():
    jobs,records=fixture_results()
    r=summarize_complete_matrix(jobs,records[:-1])
    assert r['status']=='INCOMPLETE' and r['final_success_rates'] is None
    records[-1].update(status='error',success=None)
    r=summarize_complete_matrix(jobs,records)
    assert r['error_jobs']==1 and r['final_paired_changes'] is None


def test_duplicate_result_cannot_select_favorable_attempt():
    jobs,records=fixture_results()
    with pytest.raises(ValueError,match='Duplicate result'):summarize_complete_matrix(jobs,records+[records[0]])


def test_mixed_checkpoint_or_bad_outcome_rejected():
    jobs,records=fixture_results();records[0]['checkpoint_sha256']='other'
    with pytest.raises(ValueError,match='checkpoint'):summarize_complete_matrix(jobs,records)
    jobs,records=fixture_results();records[0]['success']=1
    with pytest.raises(ValueError,match='Boolean'):summarize_complete_matrix(jobs,records)


def test_baseline_cannot_use_adapter():
    jobs,records=fixture_results();records[0]['adapter_checkpoint_sha256']='leak'
    with pytest.raises(ValueError,match='Baseline'):summarize_complete_matrix(jobs,records)


def test_worker_lock_excludes_duplicate_live_owner_and_releases(tmp_path):
    path=tmp_path/'worker.lock'
    with exclusive_worker_lock(path):
        with pytest.raises(RuntimeError,match='live evaluation'):
            with exclusive_worker_lock(path):pass
    with exclusive_worker_lock(path):pass
