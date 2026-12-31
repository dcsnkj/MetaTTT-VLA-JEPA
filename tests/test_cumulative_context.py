import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
import torch
from metattt.adaptation.lora import inject_lora_adapters

spec=importlib.util.spec_from_file_location('cumulative_under_test',Path(__file__).resolve().parents[1]/'metattt/adaptation/cumulative_context.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.shared=torch.nn.Linear(1,1);self.action_head=torch.nn.Linear(1,1)
    def forward(self,batch):
        return {'wm_loss':(self.shared(torch.ones(1,1))-2).square().mean()}


def setup(seed=7):
    torch.manual_seed(seed);model=Toy()
    adapters=inject_lora_adapters(model,include_patterns=('^shared$',),rank=1,alpha=1,dropout=0)
    optimizer=torch.optim.AdamW(adapters.adapter_parameters(),lr=.01,weight_decay=0)
    return model,adapters,optimizer


def collate(items):
    return NS(video=torch.zeros(1,2,40,3,1,1),phase_token_mask=torch.ones(1,19),video_id=(str(items[0]),))


def test_updates_accumulate_and_cover_every_example_every_epoch():
    model,adapters,opt=setup();before=adapters.adapter_state_dict()
    frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    seen=[]
    report=m.train_cumulative_windows(model,list(range(4)),collate,adapters,opt,
        epochs=3,effective_batch_size=2,seed=7,on_step=lambda x:seen.extend(x['video_ids']))
    assert report['optimizer_steps']==6 and report['examples_seen']==12
    assert report['future_temporal_mass_exposures']==12*19
    assert report['input_view_frame_exposures']==12*80
    assert all(seen.count(str(i))==3 for i in range(4))
    assert any(not torch.equal(before[n],p) for n,p in adapters.named_adapter_parameters())
    assert all(torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen)
    assert {int(s['step']) for s in opt.state.values()}=={6}


def test_three_conditions_have_identical_order_and_budget():
    reports=[]
    for _ in range(3):
        model,a,o=setup();reports.append(m.train_cumulative_windows(model,list(range(5)),collate,a,o,epochs=2,effective_batch_size=2))
    assert all(r['epoch_index_orders']==reports[0]['epoch_index_orders'] for r in reports)
    assert {r['future_temporal_mass_exposures'] for r in reports}=={190}
    assert {r['optimizer_steps'] for r in reports}=={6}


def test_old_three_token_mask_cannot_silently_train():
    model,a,o=setup()
    def bad(items):
        b=collate(items);b.phase_token_mask=torch.ones(1,3);return b
    with pytest.raises(ValueError,match='19'):m.train_cumulative_windows(model,[0],bad,a,o)


def test_optimizer_cannot_include_action_head():
    model,a,o=setup();o.add_param_group({'params':list(model.action_head.parameters())})
    with pytest.raises(ValueError,match='whitelist'):m.train_cumulative_windows(model,[0],collate,a,o)


def test_no_action_loss_allowed():
    model,a,o=setup();model.forward=lambda b:{'action_loss':torch.tensor(1.,requires_grad=True)}
    with pytest.raises(ValueError,match='world-model'):m.train_cumulative_windows(model,[0],collate,a,o)
