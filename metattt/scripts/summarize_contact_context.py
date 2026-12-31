"""Aggregate the COMPLETE frozen evaluation matrix; never infer missing outcomes."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from metattt.evaluation.context_study_runtime import atomic_json,file_sha,read_protocol
from metattt.evaluation.context_eval import summarize_complete_matrix


def main():
    p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True)
    p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--results-root',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    protocol=read_protocol(a.protocol)
    protocol_digest=file_sha(a.protocol);matrix_digest=file_sha(a.matrix)
    if matrix_digest!=protocol['evaluation']['matrix_sha256']:raise ValueError('Wrong matrix')
    jobs=[json.loads(l) for l in a.matrix.read_text(encoding='utf-8').splitlines() if l.strip()]
    if len(jobs)!=23680:raise ValueError('Full report requires the complete 23680-job matrix')
    paths=[]
    for root in a.results_root:
        if not root.is_dir():raise FileNotFoundError(root)
        paths.extend(p for p in root.rglob('*.json') if p.parent.name=='results')
    if len({p.resolve() for p in paths})!=len(paths):raise ValueError('Overlapping results roots')
    records=[];unfinished_workers=set()
    for path in paths:
        record=json.loads(path.read_text(encoding='utf-8'))
        worker=path.parent.parent
        status=json.loads((worker/'status.json').read_text(encoding='utf-8'))
        if status['status']!='COMPLETE' or status.get('fixed_weights_unchanged') is not True:
            unfinished_workers.add(str(worker))
        if record.get('protocol_sha256')!=protocol_digest:raise ValueError('Result protocol mismatch')
        if record.get('matrix_sha256')!=matrix_digest:raise ValueError('Result matrix mismatch')
        if record.get('benchmark_revision')!=protocol['evaluation'][record['benchmark']]['revision']:
            raise ValueError('Result benchmark revision mismatch')
        records.append(record)
    report=summarize_complete_matrix(jobs,records)
    if unfinished_workers:
        report.update(status='INCOMPLETE',unfinished_workers=sorted(unfinished_workers),
                      final_success_rates=None,final_paired_changes=None)
    report.update(protocol_sha256=protocol_digest,matrix_sha256=matrix_digest,
                  scientifically_complete=report['status']=='COMPLETE')
    atomic_json(a.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('missing_job_keys','error_job_keys')},indent=2))
    if report['status']!='COMPLETE':raise SystemExit(2)
if __name__=='__main__':main()
