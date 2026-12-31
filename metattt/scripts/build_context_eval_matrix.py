"""Build a complete, name-locked LIBERO + LIBERO-Plus evaluation matrix.

Parses upstream Python literals with ast.literal_eval; does not execute downloaded code.
"""
from __future__ import annotations
import argparse,ast,hashlib,json
from collections import Counter
from pathlib import Path

CONDITIONS=('no_ttt','related','irrelated1','irrelated2')
SUITES=('libero_object','libero_spatial')


def load_task_map(path):
    tree=ast.parse(Path(path).read_text(encoding='utf-8'))
    candidates=[]
    for node in tree.body:
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='libero_task_map' for t in node.targets):
            candidates.append(ast.literal_eval(node.value))
    if len(candidates)!=1:raise ValueError('Expected one literal libero_task_map assignment')
    return candidates[0]


def make_matrix(original,plus,classification,seed=7,original_trials=50):
    if not isinstance(original_trials,int) or isinstance(original_trials,bool) or original_trials<1:
        raise ValueError('original_trials must be positive')
    base=[]
    for suite in SUITES:
        if len(original[suite])!=10 or len(set(original[suite]))!=10:
            raise ValueError('Original suite must contain 10 unique tasks')
        for index,name in enumerate(original[suite]):
            for trial in range(original_trials):
                base.append({'benchmark':'libero','suite':suite,'task_map_index':index,
                    'task_name':name,'init_state_index':trial,'trial_index':trial,
                    'action_seed':seed,'perturbation_category':'original','difficulty_level':None})
        names=plus[suite];entries=classification[suite]
        if len(names)!=len(set(names)) or len(entries)!=len(names):
            raise ValueError('Plus map/classification coverage mismatch')
        by_name={r['name']:r for r in entries}
        if len(by_name)!=len(entries) or set(by_name)!=set(names):
            raise ValueError('Plus classification has duplicate or missing names')
        for index,name in enumerate(names):
            label=by_name[name]
            if label['id']!=index+1:raise ValueError('Plus one-based classification ID differs from task-map position')
            base.append({'benchmark':'libero_plus','suite':suite,'task_map_index':index,
                'task_name':name,'init_state_index':0,'trial_index':0,'action_seed':seed,
                'perturbation_category':label['category'],'difficulty_level':label['difficulty_level']})
    for row in base:
        row['pair_key']=f"{row['benchmark']}/{row['suite']}/{row['task_name']}/init{row['init_state_index']}/seed{seed}"
    if len({r['pair_key'] for r in base})!=len(base):raise ValueError('Duplicate base evaluation key')
    jobs=[dict(r,condition=condition,job_key=condition+'/'+r['pair_key']) for condition in CONDITIONS for r in base]
    return jobs


def main():
    p=argparse.ArgumentParser();p.add_argument('--provenance',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    original=load_task_map(a.provenance/'libero_suite_task_map.py')
    plus=load_task_map(a.provenance/'libero_plus_suite_task_map.py')
    cls=json.loads((a.provenance/'libero_plus_task_classification.json').read_text(encoding='utf-8'))
    jobs=make_matrix(original,plus,cls)
    if len(jobs)!=23680:raise ValueError('Full frozen scope must contain 23680 jobs')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(''.join(json.dumps(j,ensure_ascii=False)+'\n' for j in jobs),encoding='utf-8')
    report={'status':'MATRIX_ONLY_NOT_EXECUTED','total_jobs':len(jobs),
        'per_condition':dict(Counter(r['condition'] for r in jobs)),
        'per_benchmark_suite':dict(Counter(r['benchmark']+'/'+r['suite'] for r in jobs)),
        'matrix_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest(),
        'task_identity_uses_name_not_unverified_runtime_ordinal':True}
    a.output.with_suffix('.summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
