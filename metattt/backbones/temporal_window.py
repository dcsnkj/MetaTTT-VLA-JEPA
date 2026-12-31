"""Explicit inference-architecture reconfiguration for full-window video TTT.

Call AFTER strict checkpoint loading. No embeddings/weights are added or resized.
This changes only video-training prompts and the predictor's nonpersistent causal
mask. Real encoder/predictor forward/backward and action-invariance probes are
still required: a successful reconfiguration alone is NOT model validation.
"""
from __future__ import annotations


def configure_video_training_window(model, num_frames=40, *, mask_builder=None):
    if not isinstance(num_frames,int) or isinstance(num_frames,bool) or num_frames<4:
        raise ValueError('num_frames must be an integer >=4')
    cfg=model.config.framework.vj2_model
    encoder_cfg=model.vj_encoder.config
    tubelet=int(encoder_cfg.tubelet_size)
    if tubelet<=0 or num_frames%tubelet:
        raise ValueError('Complete temporal tubelets required')
    temporal_steps=num_frames//tubelet
    future_steps=temporal_steps-1
    if future_steps<1:raise ValueError('At least one future target is required')
    ids=list(model.action_token_ids)
    if future_steps>len(ids):
        raise ValueError('Window exceeds existing action-token vocabulary; do not add untrained tokens')
    token_format=cfg.special_action_token
    tokenizer=model.qwen_vl_interface.processor.tokenizer
    tokens=[token_format.format(i) for i in range(future_steps)]
    vocab=tokenizer.get_vocab()
    if any(t not in vocab for t in tokens):raise ValueError('Missing checkpoint action token')
    if any(tokenizer.convert_tokens_to_ids(t)!=ids[i] for i,t in enumerate(tokens)):
        raise ValueError('Checkpoint action-token mapping mismatch')
    per_step=int(cfg.num_action_tokens_per_timestep)
    if per_step<=0:raise ValueError('Invalid action-token count per step')
    predictor=model.vj_predictor
    if not predictor.is_frame_causal or predictor.tubelet_size!=1 or predictor.use_extrinsics:
        raise ValueError('Unsupported predictor temporal contract')
    if mask_builder is None:
        from starVLA.model.modules.world_model.vj2_modules import build_action_block_causal_attention_mask
        mask_builder=build_action_block_causal_attention_mask
    mask=mask_builder(temporal_steps,predictor.grid_height,predictor.grid_width,add_tokens=per_step)
    expected=temporal_steps*(predictor.grid_height*predictor.grid_width+per_step)
    if tuple(mask.shape)!=(expected,expected):raise ValueError('Causal mask dimensions mismatch')
    prompt=''.join(t*per_step for t in tokens)
    old_num_frames=int(cfg.num_frames)
    # All validations above are complete before mutating the loaded model.
    predictor.attn_mask=mask
    predictor.num_frames=temporal_steps
    predictor.is_video=True
    model.video_training_replace_prompt=prompt
    cfg.num_frames=num_frames
    return {'old_num_frames':old_num_frames,'num_frames':num_frames,
            'tubelet_size':tubelet,'encoded_temporal_steps':temporal_steps,
            'future_temporal_steps':future_steps,
            'spatial_tokens_per_step':predictor.grid_height*predictor.grid_width,
            'future_spatial_token_targets':future_steps*predictor.grid_height*predictor.grid_width,
            'conditioning_action_tokens':future_steps*per_step,
            'new_vocabulary_tokens':0,'policy_prompt_unchanged':True,
            'weights_modified_by_reconfiguration':False,
            'real_model_forward_backward_verified':False}
