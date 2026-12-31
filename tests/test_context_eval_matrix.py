import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('context_matrix_under_test',Path(__file__).resolve().parents[1]/'metattt/scripts/build_context_eval_matrix.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def inputs():
    original={s:[f'{s}_base_{i}' for i in range(10)] for s in m.SUITES}
    plus={s:[f'{s}_variant_{i}' for i in range(2)] for s in m.SUITES}
    cls={s:[{'id':i+1,'name':n,'category':'Camera Viewpoints','difficulty_level':1} for i,n in enumerate(plus[s])] for s in m.SUITES}
    return original,plus,cls

def test_full_cross_product_and_pair_identity():
    jobs=m.make_matrix(*inputs(),original_trials=2)
    assert len(jobs)==4*(20*2+4)
    keys={c:{j['pair_key'] for j in jobs if j['condition']==c} for c in m.CONDITIONS}
    assert all(v==keys['no_ttt'] for v in keys.values())
    assert len({j['job_key'] for j in jobs})==len(jobs)
    assert all(j['init_state_index']==0 for j in jobs if j['benchmark']=='libero_plus')

def test_one_based_plus_id_not_used_as_zero_based_index():
    jobs=m.make_matrix(*inputs(),original_trials=1)
    rows=[j for j in jobs if j['benchmark']=='libero_plus']
    assert rows[0]['task_map_index']==0
    original,plus,cls=inputs();cls['libero_object'][0]['id']=0
    with pytest.raises(ValueError,match='one-based'):m.make_matrix(original,plus,cls)

def test_missing_or_duplicate_plus_variant_fails():
    a,b,c=inputs();c['libero_object'].pop()
    with pytest.raises(ValueError,match='coverage'):m.make_matrix(a,b,c)
    a,b,c=inputs();c['libero_object'][1]['name']=c['libero_object'][0]['name']
    with pytest.raises(ValueError,match='duplicate'):m.make_matrix(a,b,c)

def test_cannot_silently_drop_original_task():
    a,b,c=inputs();a['libero_spatial'].pop()
    with pytest.raises(ValueError,match='10 unique'):m.make_matrix(a,b,c)

def test_actual_official_inventory_has_all_23680_jobs():
    base=Path(__file__).resolve().parents[1]/'docs/contact4s_full_eval_20261005/provenance'
    import json
    jobs=m.make_matrix(m.load_task_map(base/'libero_suite_task_map.py'),m.load_task_map(base/'libero_plus_suite_task_map.py'),json.loads((base/'libero_plus_task_classification.json').read_text(encoding='utf-8')))
    assert len(jobs)==23680
    assert sum(j['condition']=='no_ttt' and j['benchmark']=='libero_plus' for j in jobs)==4920
    assert sum(j['condition']=='no_ttt' and j['benchmark']=='libero' for j in jobs)==1000
