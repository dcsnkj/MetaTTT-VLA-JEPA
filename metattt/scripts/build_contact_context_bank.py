"""Build full-4-second, all-train, three-condition RoboInter v6 bank.

Never infer success from category or noncontact from endpoint position. Refuses overwrite.
The standard phase manifest marks the full selected context as a TRAINING WINDOW,
not as framewise contact truth. Canonical loader pixels come from full source copies.
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
# Import the pure protocol without importing the package's optional model dependencies.
import importlib.util
spec = importlib.util.spec_from_file_location('contact_context_protocol', ROOT/'metattt/data/contact_context_protocol.py')
protocol = importlib.util.module_from_spec(spec); spec.loader.exec_module(protocol)
GROUPS = protocol.GROUPS


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def read_video(path, expected):
    cap=cv2.VideoCapture(str(path)); frames=[]
    if not cap.isOpened(): raise ValueError(f'Cannot open {path}')
    fps=cap.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            frames.append(frame)
    finally:cap.release()
    if len(frames)!=expected or abs(fps-10)>1e-6:
        raise ValueError(f'Bad video length/FPS: {path}, {len(frames)}, {fps}')
    if not frames or any(f.shape!=frames[0].shape for f in frames):
        raise ValueError('Inconsistent decoded dimensions')
    return frames


def export(path, frames):
    if len(frames)!=40:raise ValueError('Every export must contain 40 real frames')
    path.parent.mkdir(parents=True,exist_ok=True)
    h,w=frames[0].shape[:2]
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10.0,(w,h))
    if not writer.isOpened():raise ValueError(f'Cannot write {path}')
    try:
        for frame in frames:writer.write(frame)
    finally:writer.release()
    checked=read_video(path,40)
    # Compression changes pixels: compare each ordinal to its source, never to another crop.
    errors=[float(np.abs(a.astype(np.float32)-b.astype(np.float32)).mean()) for a,b in zip(frames,checked)]
    if max(errors)>15:raise ValueError(f'Unexpected re-encode mismatch: {path}')
    return {'path':path.as_posix(),'frames':40,'fps':10,'seconds':4.0,
            'sha256':sha(path),'max_per_frame_reencode_mae':max(errors)}


def config_text(bank_name, group):
    return f'''# Full-window training contract; runtime/model must also support 40 frames.
# Does NOT attest task success or classify endpoint windows as noncontact.
datasets:
  video_data:
    dataset_py: metattt_phase_video
    phase_manifest: {bank_name}/phase_manifest.json
    selection_file: {bank_name}/{group}_train_selections.json
    video_root: {bank_name}
    decoder: multi_view_opencv
    view_names: [primary, wrist]
    canonical_view: primary
    num_frames: 40
    tubelet_size: 2
    num_views: 2
    decode_size: [256, 256]
    pre_context_frames: 0
    post_context_frames: 0
    mask_mode: hard
    soft_boundary_frames: 0
    short_video_policy: error
    tubelet_reduction: mean
    strict_tubelets: true
    retrieval_weight_mode: uniform
    empty_target: error
    per_device_batch_size: 1
    num_workers: 0
    shuffle: false
    pin_memory: false
'''


def build(source, features_path, output):
    source,output=source.resolve(),output.resolve()
    if output==source or source in output.parents or output in source.parents:
        raise ValueError('Source/output must be separate, nonnested directories')
    if output.exists():raise FileExistsError(output)
    original_path=source/'contact_bank_manifest_v2.json'
    raw=json.loads(original_path.read_text(encoding='utf-8'))
    rows,excluded=protocol.select_source_rows(raw)
    if len(rows)!=100 or len(excluded)!=50:raise ValueError('Expected exactly 100 included and 50 excluded sources')
    features=json.loads(features_path.read_text(encoding='utf-8'))
    if features['source_manifest_sha256']!=sha(original_path):raise ValueError('Feature/source provenance mismatch')
    feature_map={r['episode_index']:r for r in features['episodes']}
    for row in rows:
        protocol.four_second_windows(row['length'],row['contact_frame'],row['fps'])
        for view in ('primary','wrist'):
            if not (source/row['category']/row['original_split']/view/f"episode_{row['episode_index']:06d}.mp4").is_file():
                raise FileNotFoundError(row)
    output.mkdir(parents=True)
    dump(output/'build_status.json',{'status':'building','task_success_not_verified':True})
    dump(output/'exclusions.json',{'policy':'Exclude all original harmful sources, not inferred failure labels','episodes':excluded})
    shutil.copy2(original_path,output/'original_source_manifest.json')
    pairs=[];videos=[];audit=[];source_files=[]
    selections={g:[] for g in GROUPS}
    try:
        for index,row in enumerate(rows,1):
            eid=row['episode_index'];vid=f'rh20t_{eid:06d}';name=f'episode_{eid:06d}.mp4'
            windows=protocol.four_second_windows(row['length'],row['contact_frame'],row['fps'])
            feat=feature_map[eid]
            if feat['length']!=row['length'] or feat['contact_frame']!=row['contact_frame']:
                raise ValueError('Annotation mismatch')
            decoded={}; canonical={}
            for view in ('primary','wrist'):
                src=source/row['category']/row['original_split']/view/name
                dst=output/'source_media'/'train'/view/name;dst.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(src,dst)
                digest=sha(src)
                if sha(dst)!=digest:raise ValueError('Source copy checksum mismatch')
                canonical[view]=dst.relative_to(output).as_posix()
                source_files.append({'path':canonical[view],'source_path':src.as_posix(),'sha256':digest})
                decoded[view]=read_video(dst,row['length'])
            if all(np.array_equal(a,b) for a,b in zip(decoded['primary'],decoded['wrist'])):
                raise ValueError('Duplicated primary/wrist views')
            groups={};spans=[]
            for group,(start,end) in windows.items():
                ff=feat['frames'][start:end]
                groups[group]={'source_context_window':[start,end],'source_target_span':[start,end],
                    'source_time_seconds':[start/10,end/10],'seconds':4.0,'num_frames':40,
                    'expected_future_token_mask':protocol.full_window_future_mask(),
                    'expected_future_temporal_mass':19.0,'full_context_is_semantic_contact':False,
                    'overlap_with_related_frames':protocol.overlap_frames((start,end),windows['related']),
                    'contains_annotated_contact_event':start<=row['contact_frame']<end,
                    'proxy_contact_frames':sum(bool(f['proxy_contact']) for f in ff),
                    'open_gripper_frames':sum(f['open']>0.5 for f in ff),
                    'export_views':{}}
                for view in ('primary','wrist'):
                    path=output/group/'train'/view/name
                    rec=export(path,decoded[view][start:end]);rec['path']=path.relative_to(output).as_posix()
                    rec.update(video_id=vid,group=group,view=view,source_window=[start,end])
                    audit.append(rec);groups[group]['export_views'][view]=rec['path']
                spans.append({'phase_name':group,'start_frame':start,'end_frame':end,
                    'metadata':{'label_semantics':'full 4-second training window, NOT framewise phase truth',
                                'original_contact_frame':row['contact_frame']}})
                selections[group].append({'video_id':vid,'phase_name':group,'span_index':0,'retrieval_score':0.0})
            metadata={'decoder':'multi_view_opencv','required_views':['primary','wrist'],
                'contact_frame':row['contact_frame'],'split':'train','original_split':row['original_split'],
                'original_pool':row['original_pool'],'source_episode_index':eid,
                'success_status':'unknown','success_verified':False,'window_semantics':'contact-centered vs fixed endpoints'}
            videos.append({'video_id':vid,'video_path':canonical['primary'],'num_frames':row['length'],'fps':10,
                'instruction':row['task'],'phase_spans':spans,'source':'RoboInter-Data/RH20T',
                'viewpoint':'multi_view','license_tag':'source_dataset','metadata':metadata})
            pairs.append({'video_id':vid,'source_episode_index':eid,'split':'train','original_pool':row['original_pool'],
                'original_split':row['original_split'],'instruction':row['task'],'num_source_frames':row['length'],
                'contact_frame':row['contact_frame'],'source_views':canonical,'success_status':'unknown',
                'success_verified':False,'groups':groups})
            if index%10==0:print(json.dumps({'episodes_exported':index,'of':len(rows)}),flush=True)
        dump(output/'phase_manifest.json',{'videos':videos})
        dump(output/'paired_manifest.json',{'schema_version':1,'bank_id':'robointer-contact-context-v6',
            'source_manifest_sha256':sha(original_path),'annotation_features_sha256':sha(features_path),
            'all_sources_are_training':True,'success_verified':False,'semantic_phase_segmentation':False,
            'group_names':list(GROUPS),'pairs':pairs})
        for group in GROUPS:
            dump(output/f'{group}_train_selections.json',{'selections':selections[group]})
            path=output/'configs'/f'{group}_train.yaml';path.parent.mkdir(exist_ok=True)
            path.write_text(config_text(output.name,group),encoding='utf-8')
        summary={'status':'PASS','source_episodes':100,'train_episodes':100,'heldout_episodes':0,
            'excluded_original_harmful':50,'source_views':len(source_files),'exported_clips':len(audit),
            'clip_frames':40,'clip_seconds':4,'fps':10,'conditions':list(GROUPS),
            'original_pool_counts':dict(Counter(r['original_pool'] for r in rows)),
            'endpoint_overlap_episodes':{g:sum(p['groups'][g]['overlap_with_related_frames']>0 for p in pairs) for g in GROUPS[1:]},
            'endpoint_proxy_contact_episodes':{g:sum(p['groups'][g]['proxy_contact_frames']>0 for p in pairs) for g in GROUPS[1:]},
            'success_verified':False,'actual_loader_verified':False,'actual_model_40frame_verified':False,
            'training_performed':False,'rollout_performed':False}
        dump(output/'media_audit.json',dict(summary,source_files=source_files,exports=audit))
        dump(output/'build_status.json',summary)
        return summary
    except Exception as error:
        dump(output/'build_status.json',{'status':'FAILED','error':str(error),'partial_files_preserved':True})
        raise


def main():
    p=argparse.ArgumentParser();p.add_argument('--source-bank',type=Path,required=True)
    p.add_argument('--features',type=Path,required=True);p.add_argument('--output-bank',type=Path,required=True)
    a=p.parse_args();print(json.dumps(build(a.source_bank,a.features,a.output_bank),indent=2))

if __name__=='__main__':main()
