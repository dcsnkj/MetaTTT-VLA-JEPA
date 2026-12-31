# M3 Real LIBERO Phase-Bank Validation

## Scope

This validation builds a small phase-level retrieval bank from the existing
real LIBERO RGB captures and encodes every reviewed phase occurrence with the
frozen, pretrained V-JEPA2 ViT-L checkpoint. It validates the real data path:

```text
reviewed LIBERO frame sequences
  -> context window plus target-phase frame mask
  -> frozen V-JEPA2 phase-tubelet pooling
  -> integrity-checked embedding cache
  -> exact phase index
  -> cross-video contact-only selections and masks
```

It is an engineering smoke test. It does not evaluate a learned policy, TTT
benefit, retrieval generalization, or the proposal's success-rate hypotheses.

## Inputs and provenance

- Boundary fixture: `tests/fixtures/m4_libero_manual_boundary_audit_v1.json`
- Captures:
  - `.runtime/m4_boundary_review_v1/spatial_0/frames/`
  - `.runtime/m4_boundary_review_v1/object_0/frames/`
  - `.runtime/m4_boundary_review_v1/goal_1/frames/`
- V-JEPA2: `facebook/vjepa2-vitl-fpc64-256`, revision
  `b3c1679b7c34d3255ef3547f27c7b226aefab26f`
- Device: one MetaX C500

The fixture is integrity-bound to the capture JSON files, but its labels were
reviewed with prior knowledge of the oracle trace and have
`independent_human_verified=false`. The generated manifest therefore assigns
phase confidence and video quality `0.5`, carries
`paper_use_status=requires_independent_human_verification`, and uses the
license tag `local_research_only`.

## Reproduction

From the final repository root on `finn_cci_c500`:

```bash
export CUDA_VISIBLE_DEVICES=0
export MACA_PATH=/opt/maca-3.8.0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
export XDG_CACHE_HOME="$PWD/.runtime/cache"
export TORCH_HOME="$PWD/.runtime/cache/torch"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

/mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python -B \
  -m metattt.scripts.build_libero_phase_bank \
  --weights /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/vjepa2-vitl-fpc64-256 \
  --output-dir "$PWD/.runtime/m3_libero_phase_bank_v1"
```

The final run used tmux session `metattt_m3_phase_bank_v5_20260905`; the
session exited naturally with code 0.

## Results

| Measure | Result |
|---|---:|
| Videos | 3 |
| Phase entries | 10 |
| Coverage | approach 3, pre_contact 3, contact 3, engage 1 |
| Embedding dimension | 1024 |
| Model load | 7.831 s |
| Encoding | 3.886 s total, 388.585 ms/entry |
| Exact retrieval | 0.225 ms/query over 19 queries |
| Peak allocated device memory | 1,555,326,976 bytes |
| Exact self-query Recall@1 | 1.0 |
| Exact self-query correct-phase Recall@1 | 1.0 |
| Leave-one-video-out Recall/correct-phase Recall@1 | 0.5 / 0.5 |
| Leave-one-video-out Recall/correct-phase Recall@2 | 1.0 / 1.0 |

The self-query metric checks that an encoded occurrence survives cache/index
round-trip and retrieves its own key. It is not an unseen-query metric. The
leave-one-video-out target set is every other video containing the same
reviewed phase; it measures phase coverage only, not independently judged
semantic relevance. With two relevant videos, Recall@1 is necessarily 0.5
when one result is returned.

For a `contact` query from the spatial bowl capture, the query video was
excluded and the exact index selected two distinct videos:

- goal bowl: context frames 27-31, target contact frames 32-34, future
  tubelet mask `[0.0, 0.5, 1.0]`;
- alphabet-soup package: context frames 41-45 and 47-48, target contact frame
  46, future tubelet mask `[0.0, 0.5, 0.0]`.

Both selection records have `phase_name=contact`. The non-contact frames remain
available as encoder/model context, while their phase-frame mask is zero.

## Runtime artifacts

All outputs are ignored runtime evidence under
`.runtime/m3_libero_phase_bank_v1/`:

| Artifact | SHA-256 |
|---|---|
| `manifest.json` | `13da9d0b0baa895fc0a30044b33dadaae9975f639557542de6679f3b9c73e7d7` |
| `phase_embeddings.pt` | `ae465590efbde10892c6d0e6e3dea6757b595abf99c40f1fbaca2bce8f35b3fc` |
| `contact_selections.json` | `5bde91cf252fe6b91282212da4f5de95f460962bafabaf878da431982d411f7a` |
| `report.json` | `f42a75f623fc8879d040a6ba3a04a95fb03aa09d0e18668d771eb0a37e622d6f` |

The normalized phase-entry fingerprint stored inside the report is
`b1e6d98dae8a327947be435f00ecabaaeb86962136448a5661a20b003087e426`.
This content-level fingerprint, rather than the Torch archive's container hash,
binds a future acceleration index to entry keys, order, and vectors.

## Validated dual-view review bridge

The phase-bank encoder-batch builder now accepts an explicit frame decoder.
This connects a completed blind-review manifest to
`MultiViewImageSequenceFrameDecoder` without changing the original single-view
default. A synthetic completed-review integration test exercises the full
validation/import path, three reviewed phases, and an eight-frame two-camera
window. It obtains `[1,2,8,3,2,2]`, preserves distinct but aligned camera pixels,
selects only contact frames 2--5, and converts the frame mask to contact-only
future tubelets. Injecting error only into the release/context token leaves the
main masked JEPA loss exactly zero, while target-phase error produces nonzero
loss.

This test originally closed only the code-path gap. The following real reviewed
bank now exercises the same path with independent labels.

## Independently reviewed dual-view bank v1

The v1 blind pack's completed annotations passed the hard gate with 10 episodes,
1048 frames, 60 contiguous phase segments, and 2096 verified images. The labels
are bound to annotation SHA-256
`2fc49c2f54da925cccb0eaa930e9db0f29253cd844192d6efc3ba7a972376558`.
The imported manifest remains an immutable `encoded=false` provenance candidate;
the separate cache and report prove that encoding completed without rewriting it.

On one MetaX C500, `metattt.scripts.build_reviewed_phase_bank` decoded both real
camera views, required every batch to contain distinct agent/wrist pixels, encoded
all reviewed spans with the frozen V-JEPA2 ViT-L weights, round-tripped the safe
cache, and built the exact index. Results:

| Measure | Result |
|---|---:|
| Videos / reviewed frames | 10 / 1048 |
| Phase entries | 60 |
| Coverage | approach/pre_contact/contact/engage/manipulate/release = 10 each |
| Embedding dimension | 1024 |
| Distinct dual-view batches | 60 / 60 |
| Decode / model load / encode | 21.001 / 17.278 / 10.857 s |
| Encoding rate | 180.951 ms/entry |
| Peak allocated device memory | 1,738,319,872 bytes |
| Self-query Recall@1 | 1.0 |
| Leave-one-video-out phase-set Recall@1 / @2 | 1/9 / 2/9 |

The leave-one-video-out denominator is all nine other videos with the same phase,
so these values mean the one or two returned hard-filtered phase matches were
relevant; they are not a semantic ranking score. A contact query excluded itself
and returned three unique contact videos. No TTT or policy rollout was performed.

Runtime artifacts are under `.runtime/m3_libero_phase_bank_reviewed_v1/`:

| Artifact | SHA-256 |
|---|---|
| `manifest.json` | `35271cecd0c90101fa3103b62dc88ac5ea152f932e04ab6486c32b7353e35582` |
| `phase_embeddings.pt` | `48938640284247faafd2977b895ad239734102af8e59babcc02089a88848f5ce` |
| `contact_selections.json` | `17bf06f4843f78eb709e673b0aa37db5b070f7637993574ff260dab91d4d76e0` |
| `reviewed_bank_report.json` | `5603be5ff73a6769ef3d7fdb6a73ed96c9685b2c46d16b329ea5bf6781a902e5` |

The content fingerprint binding entry keys, order, and vectors is
`e205e08ae3e287c16e541e29aed5607908db871f2deceb9356ab1f5450ec188b`.

## Failures found and fixed

1. MetaX rejected a `torch.device` argument to
   `torch.cuda.reset_peak_memory_stats`. The script now sets the current device
   and calls the compatible no-argument memory APIs. The retained failure log
   is `run_attempt1_invalid_device.log`.
2. Cache reload reconstructed `PhaseEmbeddingEntry` and normalized an already
   normalized float32 vector a second time. The tiny numerical change broke the
   byte-level FAISS/index fingerprint. Vector normalization is now idempotent,
   and a regression test requires an exactly stable fingerprint across cache
   save/load. The retained failure log is `run_attempt2_fingerprint.log`.

## What remains

- Add held-out relevance judgments and independent labels for v2/v3 to broaden
  task/init coverage; v1 now supplies the first eligible reviewed bank.
- Install FAISS only in a project-owned environment when authorized, then
  compare candidate recall and latency against this exact reference index.
- Evaluate correct-phase versus full-video, wrong-phase, and matched-random
  token updates in learned-policy rollouts under M5.
- Do not use these self/coverage metrics as evidence for policy improvement.
