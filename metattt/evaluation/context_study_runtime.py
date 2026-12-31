"""Shared audited utilities for the full 4-second context study."""
from __future__ import annotations
import hashlib,json,math,os,random,tempfile
from pathlib import Path

CONDITIONS=('related','irrelated1','irrelated2')
CODE_FILES=('metattt/backbones/temporal_window.py','metattt/adaptation/cumulative_context.py',
 'metattt/evaluation/context_study_runtime.py','starVLA/model/framework/VLA_JEPA.py',
 'starVLA/model/modules/vlm/QWen3.py','metattt/data/multiview_opencv_decoder.py',
 'metattt/data/phase_video_dataset.py','metattt/evaluation/libero_policy.py',
 'metattt/evaluation/context_eval.py','metattt/scripts/train_contact_context.py',
 'metattt/scripts/eval_contact_context.py','metattt/adaptation/lora.py',
 'metattt/backbones/vla_jepa.py','metattt/losses/masked_jepa_loss.py')


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False,suffix='.tmp') as out:
        json.dump(value,out,ensure_ascii=False,indent=2);out.write('\n');temporary=out.name
    os.replace(temporary,path)


def code_identity(root):
    return {name:file_sha(Path(root)/name) for name in CODE_FILES}


def read_protocol(path):
    p=json.loads(Path(path).read_text(encoding='utf-8'))
    b,a,e=p['bank'],p['adaptation'],p['evaluation']
    if b['expected_episodes']!=100 or b['all_split']!='train' or b['frames']!=40 or b['tubelet_size']!=2:
        raise ValueError('Unexpected frozen bank scope')
    if a['epochs']!=3 or a['effective_batch_size']!=4 or a['microbatch_size']!=1:
        raise ValueError('Unexpected cumulative training budget')
    if a['expected_optimizer_steps_per_condition']!=75 or a['learning_rate']!=1e-5:
        raise ValueError('Unexpected update budget')
    if a['reset_between_training_examples'] or a['reset_to_original_during_post_eval']:
        raise ValueError('This study requires cumulative training then fixed evaluation')
    if tuple(a['conditions'])!=CONDITIONS or e['total_expected_rollouts']!=23680:
        raise ValueError('Do not narrow conditions or full benchmark coverage')
    return p


def bank_identity(bank,verify_media=True):
    bank=Path(bank)
    paired=json.loads((bank/'paired_manifest.json').read_text(encoding='utf-8'))
    pairs=paired['pairs'];ids={r['video_id'] for r in pairs}
    if len(pairs)!=100 or len(ids)!=100 or any(r['split']!='train' or r['original_pool']=='harmful' for r in pairs):
        raise ValueError('Wrong source bank membership')
    media=json.loads((bank/'media_audit.json').read_text(encoding='utf-8'))
    if len(media['source_files'])!=200:raise ValueError('Missing canonical views')
    if verify_media:
        for source in media['source_files']:
            path=(bank/source['path']).resolve()
            if bank.resolve() not in path.parents:raise ValueError('Source media path escapes bank')
            if file_sha(path)!=source['sha256']:raise ValueError('Canonical source media changed')
    return {name:file_sha(bank/name) for name in ('paired_manifest.json','phase_manifest.json',
        'media_audit.json',*(f'{g}_train_selections.json' for g in CONDITIONS))}


def make_dataset(bank,condition):
    if condition not in CONDITIONS:raise ValueError('Unknown context condition')
    from metattt.data import PhaseVideoDataset,PhaseVideoCollator,load_phase_selections,build_phase_bank_decoder
    from metattt.data.phase_window import PhaseWindowConfig
    from metattt.memory import PhaseManifest
    bank=Path(bank);manifest=PhaseManifest.load(bank/'phase_manifest.json')
    selections=load_phase_selections(bank/f'{condition}_train_selections.json')
    if len(selections)!=100 or len({s.video_id for s in selections})!=100:
        raise ValueError('Every condition must use all 100 unique source episodes')
    decoder=build_phase_bank_decoder(manifest,output_size=(256,256),video_root=bank)
    cfg=PhaseWindowConfig(num_frames=40,pre_context_frames=0,post_context_frames=0,mask_mode='hard',soft_boundary_frames=0,short_video_policy='error')
    dataset=PhaseVideoDataset(manifest,selections,decoder,cfg)
    collator=PhaseVideoCollator(tubelet_size=2,reduction='mean',strict_tubelets=True,
        drop_first_encoded_step=True,retrieval_weight_mode='uniform',empty_target='error')
    return dataset,collator


def seed_all(seed,device):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    backend=getattr(torch,device.type,None)
    if device.type!='cpu' and backend is not None:backend.manual_seed_all(seed)


def get_device(name):
    import torch
    if name.startswith('npu'):
        import torch_npu  # noqa: F401; native device registration, no CUDA emulation
    device=torch.device(name)
    if device.type not in ('cpu','cuda','npu'):raise ValueError('Unsupported device')
    if device.type!='cpu':
        backend=getattr(torch,device.type)
        if not backend.is_available():raise RuntimeError(f'{device.type} is unavailable')
        backend.set_device(device)
    return device


def load_model(checkpoint,device):
    import torch
    from starVLA.model.framework.VLA_JEPA import VLA_JEPA  # noqa: F401: explicit registration
    from starVLA.model.framework.base_framework import baseframework
    model=baseframework.from_pretrained(str(checkpoint))  # strict state-dict load upstream
    model.to(device=device,dtype=torch.bfloat16 if device.type!='cpu' else torch.float32)
    model.eval().requires_grad_(False)
    return model


def inject_study_adapters(model):
    from metattt.adaptation.lora import inject_lora_adapters
    return inject_lora_adapters(model,
        include_patterns=(r'^qwen_vl_interface\.model\..*\.self_attn\.(q_proj|v_proj)$',),
        rank=4,alpha=8,dropout=0)


def tensor_sha(tensor):
    import torch
    data=tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def frozen_identity(model):
    return {name:{'shape':list(p.shape),'dtype':str(p.dtype),'sha256':tensor_sha(p)}
            for name,p in model.named_parameters() if not p.requires_grad}


def fixture_action(model,batch,seed,device):
    import numpy as np
    import torch
    from PIL import Image
    images=[Image.fromarray(batch.video[0,v,20].permute(1,2,0).numpy()).resize((224,224)) for v in range(2)]
    state=np.zeros((1,1,int(model.config.framework.action_model.state_dim)),dtype=np.float32)
    seed_all(seed,device)
    with torch.inference_mode():
        response=model.predict_action(batch_images=[images],instructions=[batch.lang[0]],state=state)
    actions=np.asarray(response['normalized_actions'],dtype=np.float32)
    if actions.shape!=(1,int(model.future_action_window_size)+1,7) or not np.isfinite(actions).all():
        raise ValueError('Invalid fixture action output')
    return actions


def validate_model_token_diagnostics(model,expected):
    import torch
    d=model.last_phase_wm_diagnostics
    if not d or d['input_frames']!=40 or d['processed_frames']!=40:
        raise ValueError('Real model did not preserve all 40 input frames')
    if d['prediction_shape']!=d['target_shape'] or d['prediction_shape'][1]!=expected['future_spatial_token_targets']:
        raise ValueError('Actual spatial target count disagrees with configured full window')
    if d['spatial_tokens_per_step']!=expected['spatial_tokens_per_step']:
        raise ValueError('Actual spatial grid mismatch')
    mass=torch.as_tensor(d['selected_temporal_mass']).detach().cpu()
    if mass.tolist()!=[19.0]:raise ValueError('Actual loss does not use all 19 future temporal positions')
    return {'input_frames':40,'processed_frames':40,'prediction_shape':list(d['prediction_shape']),
            'spatial_tokens_per_step':d['spatial_tokens_per_step'],'temporal_mass':19,
            'future_spatial_targets':expected['future_spatial_token_targets']}


def forward_backward_probe(model,dataset,collator,adapters,expected):
    import torch
    model.zero_grad(set_to_none=True)
    batch=collator([dataset[0]])
    output=model(batch)
    if set(output)!={'wm_loss'}:raise ValueError('Probe must use video-only world loss')
    loss=output['wm_loss']
    if loss.ndim!=0 or not torch.isfinite(loss):raise FloatingPointError('Invalid world loss')
    diagnostics=validate_model_token_diagnostics(model,expected)
    loss.backward();adapters.assert_only_adapters_trainable()
    gradients=[p.grad for p in adapters.adapter_parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError('No finite gradient path to shared adapters')
    norm=sum(float(g.detach().float().square().sum().cpu()) for g in gradients)**0.5
    if not math.isfinite(norm) or norm<=0:raise FloatingPointError('Nonfinite or zero adapter gradient')
    model.zero_grad(set_to_none=True)
    return dict(diagnostics,loss=float(loss.detach().cpu()),gradient_norm=norm,
                video_id=batch.video_id[0],actual_forward_backward=True,optimizer_steps=0)
