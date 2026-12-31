# M0 Repository and Runtime Audit

Last updated: 2026-09-05 (Asia/Shanghai)

## Decision

Use the modified VLA-JEPA repository as the first executable MetaTTT backbone
while preserving the revised proposal's scientific interface:

```text
failure phase -> source videos -> within-video phase tokens
              -> self-supervised shared-policy LoRA update
              -> held-out/action-safety validation -> commit or rollback
```

The revised proposal names the WAM-TTT paper as the preferred scientific
substrate. No official implementation was linked from arXiv:2607.06988 during
the audit. The public `Cocoyawn/WAM-TTT` repository is an unrelated VLANeXt
token-mixer ablation and must not be treated as the implementation by Feng et
al. The backbone deviation is explicit rather than silently substituting
WorldAgen or another project for WAM-TTT.

Final executable repository:

```text
/mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/VLA-JEPA
```

## VLA-JEPA integration audit

The original upstream path sampled contiguous video windows, used a global mean
L1 world loss, and had no phase boundary, temporal mask, LoRA, or transactional
test-time state. The current repository now provides:

- video-level retrieval followed by per-video target-phase span selection;
- exact decoded-frame tracking and frame-to-tubelet masks;
- `[B,T,N,D]` per-video normalized masked JEPA loss;
- human-video batches that require no robot action label;
- a shared-Qwen LoRA allow list with target encoder, world predictor, and action
  model/head protected by a deny list;
- an independent bounded TTT optimizer, held-out/nonphase/action checks, and
  exact snapshot/commit/rollback;
- raw, Accelerate, and source-validated ZeRO-0/1/2 lifecycle paths; ZeRO-3 is
  rejected until state snapshots are partition-aware;
- an M3 exact phase index, optional FAISS candidate interface, and a strict M4
  diagnosis-to-retrieval bridge.

The verified gradient path is:

```text
phase-masked world loss -> shared Qwen/VLA LoRA -> changed action output
```

The frozen V-JEPA2 target encoder runs without gradients. Predictor-only updates
remain a negative ablation rather than the formal method.

## Runtime inventory

| Purpose | Runtime | Validated state |
|---|---|---|
| MetaTTT unit/integration and C500 model smoke | `/mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python` | Python 3.10.20, PyTorch `2.8.0+metax3.3.0.2`, pytest 9.1.1, 8 C500 devices visible |
| Real LIBERO simulator/API smoke | `/root/envs/gr00t_libero/bin/python` | read-only reuse; LIBERO, robosuite 1.4.0, MuJoCo 3.9.0, OSMesa validated |
| System Python | `/usr/bin/python3` | Python 3.10.12, no PyTorch; not used |

No package was installed into either existing environment. A dedicated MetaTTT
environment has not yet been created. MetaX model/optimizer runs require
`MACA_PATH=/opt/maca-3.8.0`; LIBERO headless rendering requires both
`MUJOCO_GL=osmesa` and `PYOPENGL_PLATFORM=osmesa`.

All writable runtime locations must remain inside the project boundary. For
LIBERO runs this means redirecting `HOME`, `XDG_CACHE_HOME`, Mesa shader cache,
`LIBERO_CONFIG_PATH`, dataset output, logs, and structured results to the final
repository's ignored `.runtime/` directory. Benchmark code, assets, BDDL files,
init states, and `/root/envs/gr00t_libero` are read-only references.

## Weights and model validation

The required model artifacts are now available under:

```text
/mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/
```

The fixed set contains Qwen3-VL-2B, V-JEPA2 ViT-L, and VLA-JEPA-LIBERO. The
runtime checkpoint is:

```text
/mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/runtime/
VLA-JEPA-LIBERO/checkpoints/VLA-JEPA-LIBERO.pt
```

It references the downloaded snapshot by symlink and is not duplicated. Fixed
revisions are recorded in `weights/download_manifest.json`; weights, caches,
logs, and runtime outputs are not committed to Git or synchronized to Windows.

Validated real-weight evidence:

- Qwen forward: `[1,79,2048]`, BF16;
- V-JEPA2 forward: `[1,1024,1024]` for `[1,8,3,256,256]` input;
- VLA-JEPA checkpoint strict load: 1,617 state keys;
- 56 Qwen q/v projections matched exactly;
- 802,816 LoRA parameters were the only trainable parameters;
- a three-step phase-masked update produced non-zero gradients, changed the real
  action output, passed held-out/nonphase/action gates, and committed;
- sampled V-JEPA2 encoder, world predictor, and action-model parameters remained
  bitwise unchanged.

This is a real-weight gradient-path smoke with deterministic random pixels, not
a task success experiment.

## Real LIBERO availability and validation

A real LIBERO `OffScreenRenderEnv` was created on 2026-09-05 using existing
resources and a fixed `libero_spatial` task/init state. The deterministic
controller produced:

```text
approach -> pre_contact -> contact
```

The first target contact occurred at step 37 for `akita_black_bowl_1`; the
contact event was `[37,38)` and ended because of `object_motion`. All 32
observation fields were available, and distance/contact/grasp/gripper/success
signals were resolved by `LiberoOracleAdapter`. Exact commands, resource paths,
results, boundary semantics, and limitations are recorded in
`docs/m4_real_libero_validation.md`.

The follow-up BDDL resolver audit covered 130 task registrations across
`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, and `libero_90`:
111 tasks resolved a unique manipulated entity automatically, while 19
multi-target tasks correctly required an explicit active-goal index. There were
zero resolver errors. Real contact smoke tests then passed in three suites for
`akita_black_bowl_1`, `alphabet_soup_1`, and `akita_black_bowl_1`. The installed
LIBERO registry also advertises `libero_100`, but that suite currently raises an
upstream `KeyError: 'libero_100'` during construction because its task map is
missing; this is recorded rather than hidden.

## Current test baseline

At the 2026-09-09 development state:

- focused M4/bridge/phase-metric suite: `21 passed`;
- full CPU/synthetic integration suite: `239 passed in 326.00s` (the unusual
  duration was caused by AFS latency; all tests passed);
- C500 M1, M2 raw, M2 Accelerate, M3 retrieval, M4 oracle, real-component, and
  real-weight smoke paths have passed as recorded in `handoff.md`;
- real LIBERO smoke completed in 14.59 s;
- `git diff --check` passed.

## Remaining blockers and required inputs

The original missing-weight blocker is closed. The project still lacks the
following evidence needed for the proposal's main result:

- a real phase-labelled human/robot video bank;
- FAISS installed in a project-owned environment and real index save/load tests;
- real-bank Recall@K, correct-phase Recall@K, coverage, and latency;
- a manually labelled multi-task boundary ground-truth set and fixture
  handle/site mapping for open/close/turn-on tasks;
- RoboCasa and EgoLoc/VLM oracle-vs-auto validation;
- learned VLA-JEPA LIBERO rollout integrated with the MetaTTT loop;
- matched-token No-TTT/full-video/correct-phase/wrong-phase/random-token success
  experiments and negative-transfer reporting;
- a real two-C500 ZeRO-2 launch. A fail-closed preflight confirms PyTorch
  `2.8.0+metax3.3.0.2`, Accelerate `1.5.2`, DeepSpeed `0.16.9`, and two visible
  GPUs, but the installed DeepSpeed imports through
  `/opt/maca-3.8.0/tools/cu-bridge/bin/nvcc`, which is absent on the host (only
  `cucc` is provided). This is a runtime/toolchain blocker, not ZeRO-2 evidence.

Until those experiments are complete, model/API smoke results must not be
presented as policy performance or evidence that correct-phase TTT improves
success rate.
