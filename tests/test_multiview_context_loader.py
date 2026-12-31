import json
from pathlib import Path
from types import SimpleNamespace as NS
import cv2
import numpy as np
import pytest
import torch
from metattt.data.multiview_opencv_decoder import MultiViewOpenCVFrameDecoder
from metattt.data.vla_jepa_loader import build_phase_video_dataloader


def write_clip(path,base,n=40):
    path.parent.mkdir(parents=True,exist_ok=True)
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10.,(32,32))
    assert writer.isOpened()
    for i in range(n):writer.write(np.full((32,32,3),base+2*i,dtype=np.uint8))
    writer.release()


def source(tmp_path):
    write_clip(tmp_path/'primary'/'episode.mp4',20)
    write_clip(tmp_path/'wrist'/'episode.mp4',120)
    return 'primary/episode.mp4'


def test_real_two_view_mp4_decode_with_requested_source_frames(tmp_path):
    path=source(tmp_path);decoder=MultiViewOpenCVFrameDecoder(video_root=tmp_path,output_size=16)
    pixels=decoder(path,(0,20,39))
    assert pixels.shape==(2,3,3,16,16)
    assert not torch.equal(pixels[0],pixels[1])
    for i,frame in enumerate((0,20,39)):
        assert abs(float(pixels[0,i].float().mean())-(20+frame*2))<5
        assert abs(float(pixels[1,i].float().mean())-(120+frame*2))<5


@pytest.mark.parametrize('indices',[(),(-1,),(True,),(0.5,)])
def test_invalid_indices_fail_before_decode(tmp_path,indices):
    decoder=MultiViewOpenCVFrameDecoder(video_root=tmp_path)
    with pytest.raises(ValueError):decoder('primary/episode.mp4',indices)


def test_mismatched_view_lengths_rejected(tmp_path):
    write_clip(tmp_path/'primary'/'episode.mp4',20,40)
    write_clip(tmp_path/'wrist'/'episode.mp4',120,39)
    decoder=MultiViewOpenCVFrameDecoder(video_root=tmp_path)
    with pytest.raises(ValueError,match='identical frame counts'):decoder('primary/episode.mp4',(0,))


def test_standalone_config_loads_full40_without_framework(tmp_path):
    path=source(tmp_path)
    manifest={'videos':[{'video_id':'one','video_path':path,'num_frames':40,'fps':10,
       'instruction':'pick and place','phase_spans':[{'phase_name':'related','start_frame':0,'end_frame':40}],
       'source':'fixture','viewpoint':'multi_view','license_tag':'fixture',
       'metadata':{'decoder':'multi_view_opencv','required_views':['primary','wrist']}}]}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    (tmp_path/'selection.json').write_text(json.dumps({'selections':[{'video_id':'one','phase_name':'related'}]}))
    video=NS(phase_manifest=str(tmp_path/'manifest.json'),selection_file=str(tmp_path/'selection.json'),
        video_root=str(tmp_path),decoder='multi_view_opencv',view_names=['primary','wrist'],
        canonical_view='primary',num_frames=40,tubelet_size=2,num_views=2,decode_size=[16,16],
        pre_context_frames=0,post_context_frames=0,per_device_batch_size=1,num_workers=0,
        shuffle=False,pin_memory=False)
    batch=next(iter(build_phase_video_dataloader(NS(datasets=NS(video_data=video)))))
    assert batch.video.shape==(1,2,40,3,16,16)
    assert batch.phase_token_mask.tolist()==[[1.]*19]
