"""Real full-window preflight or one cumulative 75-step context adaptation.

One process per condition; always starts from the same original checkpoint.
No instance lifecycle or auto-restart logic. Output directory must be new.
"""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
from metattt.evaluation.context_study_runtime import (
 CONDITIONS,atomic_json,bank_identity,code_identity,file_sha,fixture_action,
 forward_backward_probe,frozen_identity,get_device,inject_study_adapters,
 load_model,make_dataset,read_protocol,seed_all,validate_model_token_diagnostics)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--condition',choices=CONDITIONS,default='related')
    p.add_argument('--device',default='npu:0')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--preflight-only',action='store_true')
    a=p.parse_args();protocol=read_protocol(a.protocol)
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    report={'status':'STARTING','condition':a.condition,'preflight_only':a.preflight_only,
            'real_rollouts_performed':False,'optimizer_steps':0,'started_unix':time.time()}
    status_path=a.output/'status.json';atomic_json(status_path,report)
    try:
        import numpy as np
        import torch
        from metattt.backbones.temporal_window import configure_video_training_window
        from metattt.adaptation.cumulative_context import train_cumulative_windows
        root=Path(__file__).resolve().parents[2]
        report.update(protocol_sha256=file_sha(a.protocol),checkpoint_sha256=file_sha(a.checkpoint),
            runtime_config_sha256=file_sha(a.checkpoint.parent.parent/'config.yaml'),
            bank_identity=bank_identity(a.bank),code_identity=code_identity(root),device=a.device)
        device=get_device(a.device);seed=protocol['adaptation']['seed'];seed_all(seed,device)
        report['status']='LOADING_MODEL';atomic_json(status_path,report)
        model=load_model(a.checkpoint,device)
        report['parameter_count']=sum(x.numel() for x in model.parameters())
        related,collator=make_dataset(a.bank,'related');fixture=collator([related[0]])
        action_original=fixture_action(model,fixture,seed,device)
        original_policy_prompt=model.replace_prompt
        window=configure_video_training_window(model,40)
        if model.replace_prompt!=original_policy_prompt:raise ValueError('Training window changed inference prompt')
        seed_all(seed,device);adapters=inject_study_adapters(model)
        if not all(n.startswith('qwen_vl_interface.') for n in adapters.trainable_parameter_names()):
            raise ValueError('Adapter whitelist escaped shared Qwen')
        action_zero=fixture_action(model,fixture,seed,device)
        zero_delta=float(np.max(np.abs(action_original-action_zero)))
        if zero_delta>1e-6:raise ValueError('Temporal configuration/zero LoRA changed baseline policy action')
        initial_adapter={n:t.detach().cpu().clone() for n,t in adapters.adapter_state_dict().items()}
        frozen_before=frozen_identity(model)
        report.update(status='FORWARD_BACKWARD_PREFLIGHT',window=window,
            trainable_parameters=sum(x.numel() for x in adapters.adapter_parameters()),
            trainable_names=list(adapters.trainable_parameter_names()),
            zero_adapter_action_delta=zero_delta,fixture_is_robot_telemetry=False)
        atomic_json(status_path,report)
        probes={}
        for group in CONDITIONS:
            dataset,group_collator=make_dataset(a.bank,group)
            probes[group]=forward_backward_probe(model,dataset,group_collator,adapters,window)
        if len({r['future_spatial_targets'] for r in probes.values()})!=1:
            raise ValueError('Condition token budgets differ')
        if frozen_identity(model)!=frozen_before:raise ValueError('Preflight changed frozen weights')
        if any(not torch.equal(t.detach().cpu(),initial_adapter[n]) for n,t in adapters.adapter_state_dict().items()):
            raise ValueError('Backward-only preflight unexpectedly updated adapters')
        report.update(preflight=probes,status='PREFLIGHT_PASS',real_model_40frame_verified=True)
        atomic_json(status_path,report)
        if a.preflight_only:
            atomic_json(a.output/'report.json',report);return
        dataset,collator=make_dataset(a.bank,a.condition)
        cfg=protocol['adaptation'];seed_all(seed,device)
        optimizer=torch.optim.AdamW(adapters.adapter_parameters(),lr=cfg['learning_rate'],weight_decay=0)
        progress_path=a.output/'steps.jsonl'
        def on_step(metric):
            observed=validate_model_token_diagnostics(model,window)
            metric=dict(metric,spatial_targets_per_example=observed['future_spatial_targets'])
            with progress_path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(metric)+'\n')
            report.update(status='TRAINING',optimizer_steps=metric['optimizer_step'],last_step=metric)
            atomic_json(status_path,report)
        history=train_cumulative_windows(model,dataset,collator,adapters,optimizer,
            epochs=cfg['epochs'],effective_batch_size=cfg['effective_batch_size'],seed=seed,
            max_grad_norm=cfg['max_grad_norm'],drift_weight=cfg['drift_weight'],on_step=on_step)
        if history['optimizer_steps']!=75 or history['examples_seen']!=300 or history['future_temporal_mass_exposures']!=5700:
            raise ValueError('Training did not complete the exact frozen budget')
        if frozen_identity(model)!=frozen_before:raise ValueError('Frozen parameters changed during adaptation')
        adapted={n:t.detach().cpu() for n,t in adapters.adapter_state_dict().items()}
        adapter_delta=max(float((adapted[n].float()-initial_adapter[n].float()).abs().max()) for n in adapted)
        action_adapted=fixture_action(model,fixture,seed,device)
        action_delta=float(np.max(np.abs(action_original-action_adapted)))
        # Do not select results by improvement or by a single fixture's action drift.
        # A zero net change is an experimental outcome, not permission to discard a condition.
        if not np.isfinite(adapter_delta) or not np.isfinite(action_delta):
            raise FloatingPointError('Nonfinite final adapter/action difference')
        identity={k:report[k] for k in ('condition','protocol_sha256','checkpoint_sha256',
            'runtime_config_sha256','bank_identity','code_identity')}
        artifact={'schema_version':1,'identity':identity,'adapter_state':adapted,
                  'optimizer_state':optimizer.state_dict(),'training_history':history,
                  'video_training_window':window,'frozen_weights_unchanged':True,
                  'fixture_action_delta':action_delta}
        target=a.output/'adapter_checkpoint.pt';temporary=a.output/'adapter_checkpoint.pt.tmp'
        torch.save(artifact,temporary);temporary.replace(target)
        atomic_json(a.output/'training_history.json',history)
        report.update(status='COMPLETE',optimizer_steps=75,examples_seen=300,
            future_temporal_mass_exposures=5700,
            future_spatial_target_exposures=300*window['future_spatial_token_targets'],
            adapter_checkpoint=str(target),adapter_checkpoint_sha256=file_sha(target),
            adapter_max_abs_delta=adapter_delta,fixture_action_delta=action_delta,
            adapter_changed=bool(adapter_delta>0),fixture_action_changed=bool(action_delta>0),
            outcome_based_checkpoint_selection=False,
            frozen_weights_unchanged=True,finished_unix=time.time())
        atomic_json(a.output/'report.json',report);atomic_json(status_path,report)
    except Exception as error:
        report.update(status='FAILED',error_type=type(error).__name__,error=str(error),finished_unix=time.time())
        atomic_json(status_path,report);raise

if __name__=='__main__':main()
