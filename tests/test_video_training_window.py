import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch

spec=importlib.util.spec_from_file_location('temporal_window_under_test',Path(__file__).resolve().parents[1]/'metattt/backbones/temporal_window.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Tokenizer:
    def __init__(self):self.vocab={f'<action_{i}>':100+i for i in range(32)}
    def get_vocab(self):return self.vocab
    def convert_tokens_to_ids(self,t):return self.vocab[t]


def fake():
    cfg=NS(num_frames=8,special_action_token='<action_{}>',num_action_tokens_per_timestep=2)
    return NS(config=NS(framework=NS(vj2_model=cfg)),vj_encoder=NS(config=NS(tubelet_size=2)),
        action_token_ids=list(range(100,132)),
        qwen_vl_interface=NS(processor=NS(tokenizer=Tokenizer())),
        vj_predictor=NS(is_frame_causal=True,tubelet_size=1,use_extrinsics=False,grid_height=2,grid_width=2,attn_mask='old',num_frames=4,is_video=True),
        replace_prompt='old',embodied_replace_prompt='UNCHANGED',weight=torch.nn.Parameter(torch.tensor([3.0])))


def mask_builder(t,h,w,add_tokens):
    width=h*w+add_tokens
    return torch.tril(torch.ones(t,t,dtype=torch.bool)).repeat_interleave(width,0).repeat_interleave(width,1)


def test_full40_prompt_and_causal_mask_without_new_weights():
    model=fake();weight=model.weight;before=weight.detach().clone()
    info=m.configure_video_training_window(model,40,mask_builder=mask_builder)
    assert model.config.framework.vj2_model.num_frames==40
    assert model.vj_predictor.num_frames==20
    assert model.vj_predictor.attn_mask.shape==(120,120)
    assert not model.vj_predictor.attn_mask[0,6]
    assert model.vj_predictor.attn_mask[6,0]
    assert model.video_training_replace_prompt==''.join(f'<action_{i}>'*2 for i in range(19))
    assert model.replace_prompt=='old'
    assert model.embodied_replace_prompt=='UNCHANGED'
    assert model.weight is weight and torch.equal(before,weight)
    assert info['future_temporal_steps']==19
    assert info['future_spatial_token_targets']==76
    assert info['new_vocabulary_tokens']==0


@pytest.mark.parametrize('frames',[0,3,39,True,8.5,100])
def test_invalid_temporal_request_does_not_mutate(frames):
    model=fake()
    with pytest.raises(ValueError):m.configure_video_training_window(model,frames,mask_builder=mask_builder)
    assert model.replace_prompt=='old'
    assert model.config.framework.vj2_model.num_frames==8
    assert model.vj_predictor.attn_mask=='old'


def test_missing_token_fails_closed():
    model=fake();del model.qwen_vl_interface.processor.tokenizer.vocab['<action_18>']
    with pytest.raises(ValueError,match='Missing'):m.configure_video_training_window(model,mask_builder=mask_builder)
    assert model.replace_prompt=='old'


def test_mapping_mismatch_fails_closed():
    model=fake();model.action_token_ids[18]=1
    with pytest.raises(ValueError,match='mapping'):m.configure_video_training_window(model,mask_builder=mask_builder)


def test_bad_mask_fails_without_mutation():
    model=fake()
    with pytest.raises(ValueError,match='dimensions'):
        m.configure_video_training_window(model,mask_builder=lambda *a,**k:torch.ones(1,1))
    assert model.replace_prompt=='old'


def test_real_framework_keeps_extended_prompt_out_of_policy_inference():
    import ast
    path=Path(__file__).resolve().parents[1]/'starVLA/model/framework/VLA_JEPA.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='VLA_JEPA')
    methods={n.name:n for n in cls.body if isinstance(n,ast.FunctionDef)}
    assert 'video_training_replace_prompt' in ast.unparse(methods['forward'])
    assert 'video_training_replace_prompt' not in ast.unparse(methods['predict_action'])
    assert 'self.replace_prompt' in ast.unparse(methods['predict_action'])
