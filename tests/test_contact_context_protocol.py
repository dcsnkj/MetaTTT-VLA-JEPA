import importlib.util
from pathlib import Path
import pytest

PATH=Path(__file__).resolve().parents[1]/'metattt/data/contact_context_protocol.py'
spec=importlib.util.spec_from_file_location('context_protocol_under_test',PATH)
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def manifest():
    def row(e,c,s):return {'episode_index':e,'category':c,'split':s}
    return {'items':{'related_train':[row(1,'related','train')],
        'related_heldout':[row(2,'related','heldout')],
        'irrelevant':[row(3,'irrelevant','train')],
        'harmful':[row(4,'harmful','train')]}}


def test_all_nonharmful_sources_are_train_not_success_claims():
    rows,excluded=p.select_source_rows(manifest())
    assert [r['episode_index'] for r in rows]==[1,2,3]
    assert {r['split'] for r in rows}=={'train'}
    assert rows[1]['original_split']=='heldout'
    assert all(r['success_status']=='unknown' and not r['success_verified'] for r in rows)
    assert [r['episode_index'] for r in excluded]==[4]


def test_disguised_harmful_also_excluded():
    m=manifest();m['items']['related_train'][0]['category']='harmful'
    rows,excluded=p.select_source_rows(m)
    assert [r['episode_index'] for r in rows]==[2,3]
    assert {r['episode_index'] for r in excluded}=={1,4}


def test_duplicates_fail_across_included_and_excluded():
    m=manifest();m['items']['harmful'][0]['episode_index']=1
    with pytest.raises(ValueError,match='duplicate'):p.select_source_rows(m)


def test_unexpected_pool_fails():
    m=manifest();m['items']['extra']=[]
    with pytest.raises(ValueError,match='Unexpected'):p.select_source_rows(m)


def test_category_mismatch_fails():
    m=manifest();m['items']['irrelevant'][0]['category']='related'
    with pytest.raises(ValueError,match='category'):p.select_source_rows(m)


def test_source_split_not_silently_repaired():
    m=manifest();m['items']['related_heldout'][0]['split']='train'
    with pytest.raises(ValueError,match='split'):p.select_source_rows(m)


def test_exact_windows_not_sparse_sampling():
    w=p.four_second_windows(199,122,10)
    assert w=={'related':(102,142),'irrelated1':(0,40),'irrelated2':(159,199)}
    assert all(len(list(range(*v)))==40 for v in w.values())


@pytest.mark.parametrize('n,c,fps',[(39,20,10),(100,19,10),(100,81,10),
    (100,50,30),(100,50,float('nan')),(100,50,float('inf')),(100,50,True),
    (100,50.5,10),(True,20,10)])
def test_invalid_or_truncated_windows_fail(n,c,fps):
    with pytest.raises(ValueError):p.four_second_windows(n,c,fps)


def test_boundary_exactly_available_is_allowed():
    assert p.four_second_windows(40,20,10)['related']==(0,40)


def test_endpoint_overlap_recorded_not_shifted():
    w=p.four_second_windows(100,70,10)
    assert w['irrelated2']==(60,100)
    assert p.overlap_frames(w['related'],w['irrelated2'])==30
    assert p.overlap_frames(w['related'],w['irrelated1'])==0


def test_all_future_tokens_not_old_three_frame_target():
    assert p.full_window_future_mask()==[1.0]*19
    assert sum(p.full_window_future_mask())==19.0
    with pytest.raises(ValueError):p.full_window_future_mask(8,2)
