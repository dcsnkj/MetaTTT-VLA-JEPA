"""Four-second contact-context protocol; source relevance is NOT success truth."""
from __future__ import annotations
import math

GROUPS = ('related', 'irrelated1', 'irrelated2')
ALLOWED_POOLS = ('related_train', 'related_heldout', 'irrelevant')


def select_source_rows(manifest):
    items = manifest['items']
    if set(items) != set(ALLOWED_POOLS) | {'harmful'}:
        raise ValueError('Unexpected original pools; review scope explicitly')
    rows, excluded, seen = [], [], set()
    for pool, entries in items.items():
        for raw in entries:
            row = dict(raw, original_pool=pool)
            eid = row['episode_index']
            if not isinstance(eid, int) or isinstance(eid, bool) or eid in seen:
                raise ValueError('Invalid or duplicate episode id')
            seen.add(eid)
            if pool == 'harmful' or row.get('category') == 'harmful':
                excluded.append(dict(row, exclusion_reason='user_excluded_original_harmful'))
                continue
            expected_category = 'irrelevant' if pool == 'irrelevant' else 'related'
            if row.get('category') != expected_category:
                raise ValueError('Original pool/category mismatch')
            original_split = row['split']
            expected_split = 'heldout' if pool == 'related_heldout' else 'train'
            if original_split != expected_split:
                raise ValueError('Original split mismatch')
            rows.append(dict(row, original_split=original_split, split='train',
                             success_status='unknown', success_verified=False))
    return sorted(rows, key=lambda r:r['episode_index']), sorted(excluded, key=lambda r:r['episode_index'])


def four_second_windows(length, contact_frame, fps):
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (length, contact_frame)):
        raise ValueError('Frame coordinates must be integers')
    if not isinstance(fps, (int,float)) or isinstance(fps, bool) or not math.isfinite(fps) or abs(fps-10)>1e-6:
        raise ValueError('This frozen protocol requires 10 FPS')
    if length < 40 or contact_frame-20 < 0 or contact_frame+20 > length:
        raise ValueError('Full contact +/-2s is unavailable; no padding or shifting allowed')
    return {'related':(contact_frame-20,contact_frame+20),
            'irrelated1':(0,40), 'irrelated2':(length-40,length)}


def overlap_frames(left, right):
    return max(0, min(left[1],right[1])-max(left[0],right[0]))


def full_window_future_mask(num_frames=40, tubelet_size=2):
    if num_frames != 40 or tubelet_size != 2:
        raise ValueError('Frozen 40-frame / 2-frame tubelet contract')
    # The first tubelet supplies context; all remaining future tubelets are targets.
    return [1.0] * (num_frames//tubelet_size-1)
