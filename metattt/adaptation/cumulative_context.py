"""Cumulative, all-window external-video adaptation (no episode reset).

This is a separate experimental path, not a relaxation of existing M5 rollback
transactions. Hyperparameters must be frozen before final benchmark outcomes.
"""
from __future__ import annotations
import math, random
import torch


def train_cumulative_windows(model, dataset, collator, adapters, optimizer, *,
                             epochs=3, effective_batch_size=4, seed=7,
                             max_grad_norm=1.0, drift_weight=1e-3, on_step=None):
    if not isinstance(epochs,int) or isinstance(epochs,bool) or epochs<1:
        raise ValueError('epochs must be a positive integer')
    if not isinstance(effective_batch_size,int) or isinstance(effective_batch_size,bool) or effective_batch_size<1:
        raise ValueError('effective_batch_size must be a positive integer')
    if not len(dataset):raise ValueError('Empty adaptation dataset')
    if not math.isfinite(max_grad_norm) or max_grad_norm<=0:
        raise ValueError('Invalid gradient clipping bound')
    if not math.isfinite(drift_weight) or drift_weight<0:
        raise ValueError('Invalid drift weight')
    adapters.assert_only_adapters_trainable()
    params=tuple(adapters.adapter_parameters())
    if not params:raise ValueError('No adapter parameters')
    if {id(p) for g in optimizer.param_groups for p in g['params']}!={id(p) for p in params}:
        raise ValueError('Optimizer must contain exactly the adapter whitelist')
    reference=adapters.adapter_state_dict()
    model.eval()  # deterministic backbone; gradients remain enabled on LoRA only
    rng=random.Random(seed);metrics=[];order_history=[];examples=0
    for epoch in range(epochs):
        order=list(range(len(dataset)));rng.shuffle(order);order_history.append(order)
        for start in range(0,len(order),effective_batch_size):
            indices=order[start:start+effective_batch_size]
            optimizer.zero_grad(set_to_none=True);losses=[];ids=[]
            for index in indices:
                batch=collator([dataset[index]])
                if tuple(batch.video.shape[:4])!=(1,2,40,3):
                    raise ValueError('Every microbatch must contain 2 views x all 40 frames')
                if tuple(batch.phase_token_mask.shape)!=(1,19) or not torch.all(batch.phase_token_mask==1):
                    raise ValueError('All 19 future temporal targets must participate')
                result=model(batch)
                if set(result)!={'wm_loss'}:
                    raise ValueError('External-video updates must use world-model loss only')
                loss=result['wm_loss']
                if loss.ndim!=0 or not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite or nonscalar world loss')
                (loss/len(indices)).backward()
                losses.append(float(loss.detach().cpu()));ids.extend(batch.video_id);examples+=1
            drift=adapters.normalized_drift_l2(reference)
            if drift.ndim!=0 or not torch.isfinite(drift):raise FloatingPointError('Invalid adapter drift')
            if drift_weight: (drift_weight*drift).backward()
            grads=[p.grad for p in params if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads):
                raise FloatingPointError('No finite gradient path to shared LoRA')
            norm=torch.nn.utils.clip_grad_norm_(params,max_grad_norm)
            if not torch.isfinite(norm) or float(norm.detach().cpu())<=0:
                raise FloatingPointError('Expected finite nonzero update gradient')
            optimizer.step()
            if not all(torch.isfinite(p).all() for p in params):
                raise FloatingPointError('Nonfinite adapter parameters after step')
            adapters.assert_only_adapters_trainable()
            metric={'optimizer_step':len(metrics)+1,'epoch':epoch+1,
                    'video_ids':ids,'examples':len(indices),'wm_loss':sum(losses)/len(losses),
                    'drift_loss':float(drift.detach().cpu()),'gradient_norm':float(norm.detach().cpu()),
                    'unique_input_frames_per_view':40,'views':2,
                    'future_temporal_mass':19*len(indices)}
            metrics.append(metric)
            if on_step is not None:on_step(metric)
    return {'epochs':epochs,'source_examples':len(dataset),'examples_seen':examples,
            'optimizer_steps':len(metrics),'effective_batch_size':effective_batch_size,
            'microbatch_size':1,'seed':seed,'input_view_frame_exposures':examples*2*40,
            'future_temporal_mass_exposures':examples*19,
            'reset_between_examples':False,'action_supervision_used':False,
            'epoch_index_orders':order_history,'steps':metrics}
