import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from metattt.evaluation.context_study_runtime import (atomic_json,tensor_sha,code_identity,
    validate_model_token_diagnostics,read_protocol,make_dataset)

ROOT=Path(__file__).resolve().parents[1]


def test_code_identity_binds_every_existing_runtime_file():
    identity=code_identity(ROOT)
    assert 'starVLA/model/framework/VLA_JEPA.py' in identity
    assert 'metattt/scripts/eval_contact_context.py' in identity
    assert all(len(digest)==64 for digest in identity.values())


def test_tensor_hash_supports_bfloat16_and_scalar():
    x=torch.tensor(1.,dtype=torch.bfloat16)
    assert tensor_sha(x)==tensor_sha(x.clone())
    assert tensor_sha(x)!=tensor_sha(x+1)


def test_atomic_report_has_complete_json(tmp_path):
    path=tmp_path/'status.json';atomic_json(path,{'status':'one'});atomic_json(path,{'status':'two'})
    assert json.loads(path.read_text())=={'status':'two'}


def test_full_model_diagnostics_check_actual_spatial_targets():
    expected={'future_spatial_token_targets':4864,'spatial_tokens_per_step':256}
    d={'input_frames':40,'processed_frames':40,'prediction_shape':(1,4864,2048),
       'target_shape':(1,4864,2048),'spatial_tokens_per_step':256,'selected_temporal_mass':torch.tensor([19.])}
    model=NS(last_phase_wm_diagnostics=d)
    assert validate_model_token_diagnostics(model,expected)['future_spatial_targets']==4864
    d['processed_frames']=8
    with pytest.raises(ValueError,match='40 input'):validate_model_token_diagnostics(model,expected)
    d['processed_frames']=40;d['selected_temporal_mass']=torch.tensor([1.5])
    with pytest.raises(ValueError,match='19 future'):validate_model_token_diagnostics(model,expected)


def test_frozen_protocol_cannot_reenable_episode_reset(tmp_path):
    source=ROOT/'docs/contact4s_full_eval_20261005/PROTOCOL.json'
    p=read_protocol(source);p['adaptation']['reset_between_training_examples']=True
    dest=tmp_path/'protocol.json';dest.write_text(json.dumps(p))
    with pytest.raises(ValueError,match='cumulative'):read_protocol(dest)


def test_training_driver_does_not_require_favorable_action_probe_outcome():
    text=(ROOT/'metattt/scripts/train_contact_context.py').read_text(encoding='utf-8')
    assert 'if action_delta<=0:raise' not in text
    assert 'outcome_based_checkpoint_selection=False' in text
