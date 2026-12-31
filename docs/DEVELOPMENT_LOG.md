# MetaTTT on VLA-JEPA

This repository is the executable MetaTTT research implementation built on the
VLA-JEPA backbone. MetaTTT diagnoses a failed manipulation phase, retrieves
relevant source videos, and trains only on the matching phase tokens rather than
all videos or the full duration of each retrieved video.

The new implementation lives in `metattt/`; thin integration changes in
`starVLA/dataloader/__init__.py` and
`starVLA/model/framework/VLA_JEPA.py` connect it to the upstream data and model
paths. Start with `handoff.md` for the current status, safety rules, test evidence,
and next task. See `docs/framework_design.md` for the full design and
`docs/MetaTTT_Research_Proposal_Revised.pdf` for the active proposal.

Current validated scope:

- phase manifest, exact video decoding, phase-window and tubelet masking;
- per-video normalized masked JEPA loss and video-only batches;
- explicit shared-policy LoRA whitelist and independent TTT optimizer;
- transactional snapshot/commit/rollback and episode-isolated fast state;
- leakage-safe train/held-out phase-token splitting and action-drift validation;
- a dedicated Accelerate/DeepSpeed ZeRO-0/1/2 deployment lifecycle that never
  advances the offline optimizer or scheduler;
- a deterministic phase-embedding index with failure/object/action scoring,
  hard filters, per-video deduplication, diversity constraints, and selection
  files consumed directly by the phase-video dataloader;
- an inference-only phase-encoder batch contract, integrity-checked embedding
  cache, a V-JEPA2 phase-masked pooling adapter, and an optional persistent
  phase-separated FAISS candidate backend;
- a reproducible real-frame LIBERO phase-bank builder that reads numbered RGB
  captures directly, retains temporal context, pools only reviewed phase
  tubelets, verifies cache fingerprints, and emits contact-only selections;
- a privileged LIBERO/RoboCasa oracle state machine with contact boundaries,
  failure/risk/confidence outputs, strict phase-only retrieval gates, and a
  mandatory no-update decision when phase confidence is too low.
- a dependency-light LIBERO BDDL target resolver that selects the manipulated
  goal subject, maps region predicates back to owning fixtures, and rejects
  multi-target tasks unless the active subgoal or an audited override is given;
- a goal-specific articulated-fixture resolver that maps drawer regions, stove
  buttons, and doors to one MuJoCo joint body and only that part's collision
  geometries instead of treating the whole fixture as the contact target; slide
  drawers additionally select a front elongated handle instead of a nearby
  mounting post;
- a deterministic slide-fixture state machine with pregrasp, orientation
  alignment, advance, close, joint-axis pull, and bounded regrasp stages, plus
  per-step RGB, contact-pair, EEF-pose, phase, and joint-position evidence;
- an integrity-checked, per-episode manual boundary audit that reports frame,
  macro IoU/F1, and transition-aware boundary metrics without creating false
  transitions between episodes.
- a bounded real VLA-JEPA LIBERO policy runner with exact training-time action
  scaling, chunk freshness checks, raw state-shape validation, separate
  reward/done/task-predicate logging, and an observational M4 phase trace.
- a condition-locked M5 controller covering No-TTT, correct-phase, full-video,
  wrong-phase, and same-count-random controls; it freezes the retrieved videos,
  seeds, update budget and held-out-video split, matches per-video token mass
  where scientifically appropriate, and discards stale action chunks after a
  committed update;
- a live-query bridge that encodes the latest eight robot frames with the real
  frozen V-JEPA2 encoder, hard-gates retrieval to the accepted diagnostic phase,
  and connects M4 diagnosis -> M3 retrieval -> M2 transactional adaptation ->
  continued learned-policy rollout;
- an oracle-blinded phase-review exporter that copies preregistered learned-policy
  frames into a public dual-view annotation pack while keeping report identity,
  oracle diagnostics, triggers and outcomes in a separate private mapping.
- a validated-review-to-M3 bridge that accepts an explicit dual-view decoder,
  preserves aligned `agentview`/`wrist` inputs, and carries only the reviewed
  within-video phase mask into encoder batches while retaining single-view
  compatibility for the original smoke bank.
- a study-level M5 eligibility gate and summarizer that rejects post-selected,
  controlled, or degenerate-random units, requires preregistered outcome-blind
  selection, an independently labeled phase bank with a reviewer attestation
  digest, and minimum task/seed/unit coverage before computing paper statistics
  such as paired success-rate differences, rescue/negative-transfer counts,
  Wilson confidence intervals, commit/rollback rates, and adaptation cost.

Synthetic unit/integration tests and MetaX C500 smoke tests are available under
`tests/`. The real pretrained components have passed a single-C500 gradient-path
smoke, and a three-video real-frame phase bank has passed an exact-index
data-path smoke. Policy success-rate experiments still require a larger,
independently labeled bank and the matched evaluation data described in
`docs/m0_audit.md`.

Validated baseline as of 2026-09-06: the full repository suite is `229 passed`;
the real-weight phase-masked LoRA path changes the VLA-JEPA action output while
leaving protected modules unchanged; and a real LIBERO environment produced the
oracle trace `approach -> pre_contact -> contact`, with first target contact at
step 37 and event `[37,38)`/`object_motion`. See
`docs/m4_real_libero_validation.md` for the exact environment, command, evidence,
and limitations. In addition, the real VLA-JEPA-LIBERO learned policy has now
completed one No-TTT `libero_spatial` task 0/init 0 episode in 75 policy steps,
with task predicate/reward/done=`true/1/true`. This single episode validates the
M5 baseline path but is not a success-rate estimate or MetaTTT result. The new
condition-locked runner also completed two real-checkpoint `correct_phase`
episodes on init states 1 and 2. Both solved the task, but neither executed a
TTT update: init 1 produced an accepted `manipulate` diagnosis that the locked
`expected_phase=contact` protocol correctly rejected, and init 2 produced no
adaptation candidate. These are strict-gating and rollout-plumbing results, not
correct-phase benefit. A later natural `pre_contact` failure on
`libero_spatial/4` exercised all five locked conditions: correct/full/wrong were
rolled back, same-count-random was committed and forced a fresh action chunk,
and all conditions eventually succeeded. This is engineering evidence for both
transaction branches, not a success-rate comparison. See
`docs/m5_real_policy_baseline.md`.

### Real learned-policy No-TTT baseline

`tests/smoke_m5_libero_policy.py` loads the real 2.77B-parameter checkpoint,
freezes every parameter, runs exactly one bounded LIBERO episode, and records
both camera inputs, normalized and executed action chunks, reward, `done`, the
independent task predicate, phase signals, device memory and timing. The
authoritative v3 run first contacted the target at policy step 40 and succeeded
at step 74; it made 11 action-chunk inference calls, with `0.1578 s` steady-state
mean inference latency. The detailed command, hashes, failed-attempt record and
claim boundary are in `docs/m5_real_policy_baseline.md`.

### Condition-locked M5 adaptation runner

`tests/smoke_m5_libero_ttt.py` implements the real M4 -> M3 -> M2 -> policy
loop and writes one auditable report per task/init/condition. All paired
conditions share a SHA-256 experiment lock over the checkpoint, task, initial
state, action seed, diagnosis, ranked videos, held-out videos, action chunk,
update steps, learning rate and random-token seed. Correct-phase is the
reference phase-token budget. Wrong-phase and same-count-random preserve that
budget separately for every training video; full-video deliberately uses the
same fixed videos and every future token, and is reported as a fixed-video
control rather than falsely labelled token-matched. Validation always uses
disjoint videos with the correct phase.

The first two strict contact-gating runs are retained under ignored runtime
directories:

- `.runtime/m5_correct_phase_spatial0_init1_v6/`: success in 78 policy steps;
  the step-47 `manipulate` candidate was rejected by the contact-only experiment
  gate, so no retrieval or update occurred;
- `.runtime/m5_correct_phase_spatial0_init2_v7/`: success in 81 policy steps;
  no failure candidate occurred, so no update occurred.

The first real five-condition update pair uses `libero_spatial/4`, init 0, seed
7, with a natural `pre_contact` diagnosis at step 51. All reports share the same
lock and pre-trigger actions. Correct-phase, full-video and wrong-phase updates
failed held-out validation and rolled back. Same-count-random passed, committed,
discarded the stale chunk, and inferred a fresh chunk on step 52. The new
`metattt.scripts.audit_m5_reports` command checks the five reports' lock,
retrieval, action prefix, budgets, transactions and stale-chunk behavior; the
real audit passed with no violations. A genuine accepted `contact` update,
multi-seed paired runs and a larger independently labelled bank are still
  required for any scientific comparison. Two search batches were committed
  before execution in `configs/m5_contact_search_batch_v{1,2}.json`. All 20 fixed
  task/init/seed runs completed successfully; none emitted an accepted `contact`
  failure. Non-contact `pre_contact`, `engage`, and `manipulate` candidates were
  all rejected by the contact-only gate. These are engineering search episodes,
  not success-rate samples.

The runner also exposes two bounded, auditable post-contact action probes. After
the oracle observes the first real target contact, `hold_closed_after_contact`
or `hold_open_after_contact` replaces only the next fixed number of simulator
actions with zero pose delta and respectively LIBERO gripper `+1` or `-1`. The
policy action and executed action are logged separately, activation happens at
most once, and neither oracle input nor phase labels are modified. These modes
exist to test whether a physical loss of a weak first contact produces the
unchanged oracle's `contact` failure signal; they are not MetaTTT conditions and
must be preregistered before a real run.

The first preregistered No-TTT open-hold probe used `libero_goal/9`, init 0,
seed 7 and five intervention steps. Its unperturbed policy actions matched the
prior rollout exactly through first contact at step 78; executed actions at
steps 79--83 were `[0,0,0,0,0,0,-1]`. The unchanged oracle rejected an engage
failure at step 81, then accepted `unstable_contact` at step 84 with evidence
`contact_lost_before_stable_engagement`. No trainable parameters or adaptation
were present, and the task later succeeded at step 155. This validates the
causal diagnostic probe only, not a MetaTTT benefit.

For any follow-up paired experiment, the experiment lock now also hashes the
post-contact intervention mode and duration. The report auditor checks those
locked values against each run's runtime record and compares both the original
policy action and executed perturbed action through the trigger, preventing
physically different probes from being treated as paired conditions.

The first contact-triggered five-condition engineering run exposed a degenerate
random control: with this three-token mask, random seed 107 selected exactly the
correct-phase mask. The condition builder now rejects that case before an
update, and the report auditor marks historical report sets with full random/
correct overlap invalid. This preserves the run as useful mechanism evidence
while preventing it from being presented as a valid five-condition comparison.

The fully rerun v2 pair uses preregistered seed 7, whose random masks have only
`[0.5,0.5]` overlap with the per-video correct-phase mass `[1.5,1.5]`. The
strict audit passes with one shared trigger/lock and no violations. Correct,
full-video, and random updates committed; wrong-phase rolled back; all five
episodes succeeded. This completes the contact-triggered engineering path but
remains a single controlled, post-selected unit and cannot establish an outcome
advantage.

Any future paper-level aggregation now has to go through
`metattt.scripts.summarize_m5_study`. The tool refuses to compute aggregate
success-rate metrics for the post-selected v1/v2 engineering pairs, the blank
review packs, or any unit that fails the paired audit, and it suppresses the
whole study if the manifest is not independently labeled and outcome blind.

### Real LIBERO phase-bank smoke

`metattt.scripts.build_libero_phase_bank` consumes the integrity-checked M4
captures without converting them to MP4, encodes each reviewed phase with the
real frozen V-JEPA2 ViT-L checkpoint, round-trips the embedding cache, evaluates
the exact index, and writes a cross-video `contact` selection. On the initial
three-video bank it produced 10 vectors of dimension 1024 with phase coverage
`approach=3`, `pre_contact=3`, `contact=3`, and `engage=1`. The selected windows
retain context frames but mark only the contact interval in the mask.

See `docs/m3_real_phase_bank_validation.md` for the command, metrics, artifacts,
failed attempts, and limitations. Its Recall@K values are self-query and
same-phase coverage checks, not unseen-query generalization or policy evidence.

### Stage 1 source-selection study

Stage 1 now has a separate six-condition path for `No-TTT`, `All-data`,
`Random-k`, `Oracle-k`, `Irrelevant-k`, and `Mixed`. It freezes exact source
video IDs per shift and keeps the diagnosed phase, uniform video weighting,
TTT budget, and held-out validation videos identical across conditions. The
paper gate is `delta_select = SR_oracle-k - SR_all-data`, which must be positive
for every registered shift; incomplete jobs are not evaluable.

The current candidate pool contains 9 dual-view, frame-by-frame temporal
reversals with mirrored half-open phase spans. These are auditable anti-causal
*candidates*, not automatically accepted misleading examples. The second
registered shift is a wrist-camera blackout, already checked in a real LIBERO
environment alongside the bounded post-contact open-gripper shift.

Independent relevance review is mandatory. Give a reviewer only
`.runtime/stage1_relevance_review_v1/public/`; keep `private/` hidden. The
reviewer must label all 18 opaque candidates for both shifts, supply a unique
rank within each shift/role, and attest that they did not see proposed roles,
private mapping, or Stage 1 outcomes. The blank template is deliberately
rejected. After review, validate and import without overwriting prior evidence:

```bash
python -m metattt.scripts.validate_stage1_relevance_review \
  --bundle-root .runtime/stage1_relevance_review_v1 \
  --annotations .runtime/stage1_relevance_review_v1/public/annotation_template.json \
  --output .runtime/stage1_relevance_review_v1/completed_validation.json
python -m metattt.scripts.import_stage1_relevance_review \
  --bundle-root .runtime/stage1_relevance_review_v1 \
  --annotations .runtime/stage1_relevance_review_v1/public/annotation_template.json \
  --output-pool .runtime/stage1_selection_pool_reviewed_v1.json \
  --pool-id stage1-selection-pool-reviewed-v1
```

Registration additionally requires a clean-revision real checkpoint/LoRA
runtime load report and the real-LIBERO shift report. This prevents a symlinked
runtime checkpoint from being resolved to the released checkpoint's stale
configuration. The registered launcher preserves the logical checkpoint path,
uses one worker-scoped LIBERO config per GPU, refuses reused output roots, and
passes exact registered video IDs into the real LIBERO rollout runner. Formal
registration must wait until the independent review makes the pool
`paper_ready=true`; no Stage 1 success-rate jobs have been launched yet.

### Real LIBERO oracle smoke

`tests/smoke_m4_libero_real.py` creates a real LIBERO `OffScreenRenderEnv`,
loads a fixed benchmark initial state, resolves the target from the parsed BDDL
goal, reaches it with a deterministic Cartesian controller, and sends the real
contact/grasp/success signals through `LiberoOracleAdapter` and
`OraclePhaseMonitor`. It is an API/integration test, not a learned-policy success
experiment. Multi-target tasks must pass `--active-goal-index`; an explicit
`--target-object` is retained only as an audited override.

On `finn_cci_c500`, first copy
`configs/libero_real_c500.example.yaml` to a project-owned runtime config, then
run with OSMesa and project-owned caches:

```bash
mkdir -p .runtime/libero_home .runtime/cache/mesa \
  .runtime/libero_config .runtime/libero_datasets
cp configs/libero_real_c500.example.yaml .runtime/libero_config/config.yaml
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD"
export HOME="$PWD/.runtime/libero_home"
export XDG_CACHE_HOME="$PWD/.runtime/cache"
export MESA_SHADER_CACHE_DIR="$PWD/.runtime/cache/mesa"
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export LIBERO_CONFIG_PATH="$PWD/.runtime/libero_config"
/root/envs/gr00t_libero/bin/python -B tests/smoke_m4_libero_real.py \
  --output "$PWD/.runtime/libero_real_smoke.json"
```

Audit target resolution against the installed real LIBERO registry and BDDL
files without creating MuJoCo environments:

```bash
/root/envs/gr00t_libero/bin/python -B \
  tests/smoke_m4_libero_target_resolution.py \
  --output "$PWD/.runtime/libero_target_resolution_audit.json"
```

### Manual LIBERO boundary audit

The tracked fixture
`tests/fixtures/m4_libero_manual_boundary_audit_v1.json` records preliminary
visual phase labels for three captured transition neighborhoods together with
capture SHA-256 values and annotation provenance. Evaluate it from the repository
root while the corresponding ignored `.runtime/m4_boundary_review_v1/` evidence
is present:

```bash
PYTHONPATH="$PWD" /mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python -B \
  tests/evaluate_m4_libero_boundaries.py \
  --output "$PWD/.runtime/m4_boundary_review_v1/boundary_audit_v1.json"
```

The current 25-frame audit reports frame accuracy `0.88`, macro IoU `0.8304`,
macro F1 `0.8961`, and transition-aware boundary F1 `0.9231` at a one-step
tolerance. These are engineering audit metrics, not learned-policy results. The
annotator knew the oracle trace before review, and the fixture is explicitly
marked as not independently human verified; independent confirmation is required
before using it as paper ground truth.

### Blinded learned-policy phase review

The preregistered ten-episode M5 contact-search batch can be exported for an
independent phase-boundary review without exposing its oracle phase, diagnostic
candidates, trigger state, success, reward, or source report identity:

```bash
PYTHONPATH="$PWD" /mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python -B \
  -m metattt.scripts.build_blind_phase_review \
  --registration configs/m5_contact_search_batch_v1.json \
  --reports-root "$PWD/.runtime/m5_contact_search_batch_v1" \
  --output-dir "$PWD/.runtime/m5_blind_phase_review_v1" \
  --blind-salt "$METATTT_BLIND_SALT"
```

Give reviewers only `.runtime/m5_blind_phase_review_v1/public/`. Keep
`private_mapping.json` inaccessible until their labels and attestation are final.
Pack v1 contains 10 episodes, 1048 policy frames, and 2096 copied images. Its
independent review is now complete: 60 contiguous phase segments passed the
provenance, bundle, manifest, and image-hash gates. Pack v2 adds 10 episodes,
1040 frames, and 2080 images from unseen init-state 1 units. Pack v3 adds 6
previously unrun `libero_goal` precision-placement episodes, 773 frames, and
1546 images. The v2/v3 templates remain blank and are not phase-bank eligible.

After the reviewer returns a completed copy, run the hard import gate:

```bash
PYTHONPATH="$PWD" /mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python -B \
  -m metattt.scripts.validate_blind_phase_review \
  --bundle-dir "$PWD/.runtime/m5_blind_phase_review_v1" \
  --annotations /path/to/completed_annotations.json
```

It requires named/date-stamped independent review, explicit confirmation that
oracle and diagnostic sources were unseen, `paper_use_status=review_complete`,
all episodes and frames, contiguous non-overlapping legal phase segments, intact
manifest/template bindings, and every copied image hash. The blank template is
deliberately rejected and cannot authorize phase-bank import.

Only after validation succeeds, create the non-encoded M3 manifest candidate:

```bash
PYTHONPATH="$PWD" /mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python -B \
  -m metattt.scripts.import_blind_phase_review \
  --bundle-dir "$PWD/.runtime/m5_blind_phase_review_v1" \
  --annotations /path/to/completed_annotations.json \
  --output /path/to/new_phase_manifest.json
```

The importer re-runs validation internally, refuses to overwrite an existing
target, emits a loadable `metattt.phase_manifest.v1`, and marks it
`encoded=false`. It does not change the current bank, compute embeddings, or
train a model. Each path denotes an episode root; `MultiViewImageSequenceFrameDecoder`
then reads aligned `agentview/` and `wrist/` files as two distinct model views
using the recorded six-digit frame pattern.

The M3 `build_encoder_batches` path now accepts that decoder explicitly. A
synthetic completed-review integration test covers validator -> importer ->
phase window -> `[B,2,T,C,H,W]` encoder batch, checks temporal alignment and
distinct pixels, and verifies that context/other-phase frame and future-token
weights remain zero in the main masked loss. The default decoder is unchanged,
so the existing three-video single-view bank remains reproducible.

The validated v1 manifest can be encoded without modifying the old bank:

```bash
python -m metattt.scripts.build_reviewed_phase_bank \
  --manifest .runtime/m3_libero_phase_bank_reviewed_v1/manifest.json \
  --weights /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/vjepa2-vitl-fpc64-256 \
  --output-dir .runtime/m3_libero_phase_bank_reviewed_v1 \
  --device cuda:0
```

The real C500 run produced 60 dual-view 1024-dimensional entries across 10
videos, with 10 occurrences each of approach, pre-contact, contact, engage,
manipulate, and release. All 60 batches had distinct camera views and the cache
round trip passed. `build_phase_bank_decoder` now lets the M5 runner consume
either this metadata-declared multi-view bank or the legacy image-sequence bank.
Self/leave-one-video-out measurements remain cache and phase-coverage audits,
not held-out relevance or policy-effect evidence.

Audit real articulated targets without claiming fixture manipulation success:

```bash
/root/envs/gr00t_libero/bin/python -B \
  tests/smoke_m4_libero_fixture_resolution.py \
  --output "$PWD/.runtime/m4_fixture_resolution_audit.json"
```

This checks a middle cabinet drawer, the stove button, and a microwave door in
real MuJoCo environments. The mapping smoke resolves position, motion, contact,
grasp, and task-predicate inputs for the selected joint part. A separate
read-only drawer probe records every collision shape, the joint axis/range, and
the EEF pose:

```bash
/root/envs/gr00t_libero/bin/python -B \
  tests/probe_m4_libero_fixture_geometry.py \
  --suite libero_goal --task-id 0 \
  --output "$PWD/.runtime/m4_fixture_drawer_geometry_probe.json"
```

Run the handle-aligned trajectory smoke only with the same OSMesa and
project-owned runtime variables shown above:

```bash
/root/envs/gr00t_libero/bin/python -B \
  tests/smoke_m4_libero_fixture_trajectory.py \
  --suite libero_goal --task-id 0 --init-state-id 0 \
  --max-steps 360 --required-joint-travel 0.14 \
  --max-regrasp-attempts 3 --require-task-success \
  --capture-dir "$PWD/.runtime/m4_fixture_drawer_trajectory" \
  --output "$PWD/.runtime/m4_fixture_drawer_trajectory/report.json"
```

The validated run selected horizontal handle bar `wooden_cabinet_1_g29`, made
first contact at step 93, used one bounded regrasp, established stable contact
on both finger pads at step 163, and traversed
`approach -> pre_contact -> contact -> engage -> manipulate -> post_condition`.
At step 216 the real LIBERO task predicate, reward, and done flag became
`true/1/true`; the final drawer qpos was `-0.14298 m`. This is a complete real
simulator task trajectory produced by a deterministic privileged controller,
not a learned fixture policy or evidence that MetaTTT improves success rate.

### MetaTTT deployment lifecycle

Load the VLA-JEPA checkpoint into the raw model first. Then call
`MetaTTTDeployment.prepare(...)` from
`starVLA.training.metattt_deployment` with a fresh `Accelerator`, the phase
dataloader, and `configs/metattt_adaptation.example.yaml`. LoRA is injected
before distributed wrapping, and the returned `deployment.model` must be used
for both action rollout and phase-token adaptation. Call
`deployment.adapt_on_phase_tokens(...)` at a failure trigger and
`deployment.reset_episode()` at the configured episode boundary.

This deployment API deliberately does not accept the offline cotrain optimizer
or scheduler. Gradient accumulation must be one. DeepSpeed ZeRO-3 is rejected
until adapter snapshot/rollback is made partition-aware; ZeRO-0/1/2 use the
TTT optimizer as the engine's sole optimizer.

Before attempting a real multi-GPU launch, run the fail-closed runtime check:

```bash
python -m metattt.scripts.check_deepspeed_runtime --required-gpus 2
```

The check inspects package versions, visible GPUs, `CUDA_HOME`, the required
`nvcc -V` probe, and the Accelerate launcher without importing DeepSpeed. On
the current MetaX host, PyTorch, Accelerate, DeepSpeed, and two C500 GPUs are
available, but `/opt/maca-3.8.0/tools/cu-bridge/bin/nvcc` is absent (only
`cucc` is provided). The installed DeepSpeed 0.16.9 imports through that exact
`nvcc` path, so the real ZeRO-2 launch remains blocked and must not be reported
as completed. Use an administrator-supported MetaX DeepSpeed/toolchain rather
than an unverified compiler-name wrapper.

## Upstream VLA-JEPA

The remainder of this README is retained from the upstream project at commit
`b49b016b53d5`.

<h3 align="center" style="font-size:48px; font-weight:bold; color:#9C276A; margin: 0;">
  <a href="https://arxiv.org/abs/2602.10098" style="color:#9C276A; text-decoration: none;">
    VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model
  </a>
</h3>

<div align="center">
<p>
  <a href="https://arxiv.org/abs/2602.10098">
    <img src="https://img.shields.io/badge/Paper-PDF-orange.svg" alt="Paper PDF">
  </a>
  <a href="https://ginwind.github.io/VLA-JEPA/">
    <img src="https://img.shields.io/badge/Project-Page-Green.svg" alt="Project Page">
  </a>
  <a href="https://huggingface.co/ginwind/VLA-JEPA">
    <img src="https://img.shields.io/badge/🤗-Hugging_Face-yellow.svg" alt="Hugging Face">
  </a>
  <a href="https://github.com/tatsu-lab/stanford_alpaca/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License">
  </a>
</p>
<p align="center">
  ⭐ If our project helps you, please give us a star on GitHub to support us!
</p>
</div>

<div align="center">
  <img src="assets/VLA-JEPA.png" width="90%" alt="VLA-JEPA overview" />
</div>
  
<a id="table-of-contents"></a>
## Table of Contents
- [Table of Contents](#table-of-contents)
- [🚧 TODO](#todo)
- [⚙️ Environment Setup](#environment-setup)
- [🔥 Training](#training)
  - [0️⃣ Pretrained Model Preparation](#pretrained-model-preparation)
  - [1️⃣ Data Preparation](#data-preparation)
  - [2️⃣ Start Training](#start-training)
  - [3️⃣ Optional: Custom Dataset Training](#optional-custom-dataset-training)
- [📊 Evaluation](#evaluation)
  - [LIBERO](#libero)
  - [LIBERO-Plus](#libero-plus)
  - [SimplerEnv](#simplerenv)
- [🤝 Acknowledgement](#acknowledgement)
- [📝 Citation](#citation)
  
<a id="todo"></a>
## 🚧 TODO
- [x] Partial training code
- [x] LIBERO evaluation code
- [x] LIBERO-Plus evaluation code
- [x] SimplerEnv evaluation code
- [x] Training codes for custom datasets

<a id="environment-setup"></a>
## ⚙️ Environment Setup

```
git clone https://github.com/ginwind/VLA-JEPA

# Create conda environment
conda create -n VLA_JEPA python=3.10 -y
conda activate VLA_JEPA

# Install requirements
pip install -r requirements.txt

# Install FlashAttention2
pip install flash-attn --no-build-isolation

# Install project
pip install -e .
```

This repository's code is based on the [starVLA](https://github.com/starVLA/starVLA).

<a id="training"></a>
## 🔥 Training

<a id="pretrained-model-preparation"></a>
### 0️⃣ Pretrained Model Preparation
Download the [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and the [V-JEPA2 encoder](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).  

<a id="data-preparation"></a>
### 1️⃣ Data Preparation

Download the following datasets:

- [ssv2](https://huggingface.co/datasets/morpheushoc/something-something-v2)
- [Droid](https://huggingface.co/datasets/IPEC-COMMUNITY/droid_lerobot)
- [LIBERO](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset)
- [BridgeV2](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot)
- [Fractal](https://huggingface.co/datasets/IPEC-COMMUNITY/fractal20220817_data_lerobot)

For robot datasets, you need to add a `modality.json` file under the `meta/` subdirectory of each LeRobot dataset. The `modality.json` files for LIBERO, BridgeV2, Fractal, and Droid are provided under `./examples` (BridgeV2 and Fractal are under `./examples/SimplerEnv`).

<a id="start-training"></a>
### 2️⃣ Start Training
Depending on whether you are conducting pre-training or post-training, select the appropriate training script and YAML configuration file from the [`/scripts`](./scripts) directory.

Ensure the following configurations are updated in the YAML file:
- `framework.qwenvl.basevlm` and `framework.vj2_model.base_encoder` should be set to the paths of your respective checkpoints.
- Update `datasets.vla_data.data_root_dir`, `datasets.video_data.video_dir`, and `datasets.video_data.text_file` to match the paths of your datasets.

Once the configurations are updated, you can proceed to start the training process.

<a id="optional-custom-dataset-training"></a>
### 3️⃣ Optional: Custom Dataset Training
VLA-JEPA supports training on both robot datasets and human video datasets. You can run custom training by specifying robot data and/or human videos in your configuration.

- **Robot Data:** We support training with datasets in the LeRobot v2.1 format. Convert your custom robot dataset to LeRobot v2.1 first.
  - Define a custom robot dataset config class in [`data_config.py`](./starVLA/dataloader/gr00t_lerobot/data_config.py) (its video-key fields should match the values predefined in `modality.json`; see [`modality.json`](./examples/Droid/modality.json)), and add a mapping from `robot_type` to the config class in `ROBOT_TYPE_CONFIG_MAP`.
  - `robot_type` is specified by `DATASET_NAMED_MIXTURES` in [`mixtures.py`](./starVLA/dataloader/gr00t_lerobot/mixtures.py): the dict key corresponds to `datasets.vla_data.data_mix` in the YAML training config, and the value is a tuple of sub-datasets. Each sub-dataset tuple contains three items: subdirectory, version, and `robot_type`. The `robot_type` selects the corresponding config for state/action normalization and other field alignment.
  - Finally, update the YAML config accordingly and launch training.

- **Human Video:** You can implement your own DataLoader and update the mapping from `dataset_py` to a dataloader in `build_dataloader` within [`./starVLA/dataloader/__init__.py`](./starVLA/dataloader/__init__.py). Alternatively, use our video dataloader and configure `datasets.video_data` in the YAML file:
  - dataset_py: use our video dataloader (no change needed)
  - video_dir: directory that contains video files; each file is named by its `index`, and the suffix is controlled by `extensions`
  - text_file: a headerless CSV where the first column is `index` and the second column is the video text description
  - CoT_prompt: prompt template for latent-action training (no change needed)
  - extensions: list of video file extensions



<a id="evaluation"></a>
## 📊 Evaluation

Download the model checkpoints from Hugging Face: https://huggingface.co/ginwind/VLA-JEPA

**Environment:** Install the required Python packages into your `VLA-JEPA` environment:
```bash
pip install tyro matplotlib mediapy websockets msgpack
pip install numpy==1.24.4
```

<a id="libero"></a>
### LIBERO

- **LIBERO setup:** Prepare the LIBERO benchmark in a separate conda environment following the official LIBERO instructions: https://github.com/Lifelong-Robot-Learning/LIBERO

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/LIBERO/eval_libero.sh`](./examples/LIBERO/eval_libero.sh) and set the `LIBERO_HOME` environment variable (line 4) to your local LIBERO code path, and set the `sim_python` variable (line 9) to the Python executable of the LIBERO conda environment. Finally, set the `your_ckpt` variable (line 11) to the path of the downloaded `LIBERO/checkpoints/VLA-JEPA-LIBERO.pt`.

- **Run evaluation:** Launch the evaluation (the script runs the four task suites in parallel across 4 GPUs):
```bash
bash ./examples/LIBERO/eval_libero.sh
```

<a id="libero-plus"></a>
### LIBERO-Plus


- **LIBERO-Plus setup:** Clone the LIBERO-Plus repository: https://github.com/sylvestf/LIBERO-plus. In [`./examples/LIBERO-Plus/libero_plus_init.py`](./examples/LIBERO-Plus/libero_plus_init.py), update line 121 to point to your `LIBERO-Plus/libero/libero/benchmark/task_classification.json`. Replace the original `LIBERO-Plus/libero/libero/benchmark/__init__.py` with the provided modified implementation (see [`./examples/LIBERO-Plus/libero_plus_init.py`](./examples/LIBERO-Plus/libero_plus_init.py)) to enable evaluation over perturbation dimensions. Finally, follow the official LIBERO-Plus installation instructions and build the benchmark in a separate conda environment.

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/LIBERO-Plus/eval_libero_plus.sh`](./examples/LIBERO-Plus/eval_libero_plus.sh) and set the `LIBERO_HOME` environment variable (line 4) to your local LIBERO-Plus code path, and set the `sim_python` variable (line 9) to the Python executable of the LIBERO-Plus conda environment. Finally, set the `your_ckpt` variable (line 11) to the path of the downloaded `LIBERO/checkpoints/VLA-JEPA-LIBERO.pt`.

- **Run evaluation:** Launch the evaluation (the script runs the seven pertubation dimensions in parallel across 7 GPUs):
```bash
bash ./examples/LIBERO-Plus/eval_libero_plus.sh
```

<a id="simplerenv"></a>
### SimplerEnv

- **SimplerEnv setup:** Clone the SimplerEnv repository: https://github.com/simpler-env/SimplerEnv and follow the official SimplerEnv installation instructions and build the benchmark in a separate conda environment.

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh`](examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh) and set the `SimplerEnv_PATH` environment variable to your local SimplerEnv code path, and set the `sim_python` variable to the Python executable of the SimplerEnv conda environment. Finally, set the `MODEL_PATH` variable to the path of the downloaded `SimplerEnv/checkpoints/VLA-JEPA-Simpler.pt`.

- **Run evaluation:** Launch the evaluation:
```bash
bash examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh
```

- **Compute success rates:** After the previous step, SimplerEnv will generate evaluation rollout videos for each sub-task. You can then compute task success rates with [`examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh`](examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh) as follows:
```bash
# <task_suite> must be one of: pick_coke_can | move_near | drawer | long_horizon_apple_in_drawer | bridge_put_on.
# Note: bridge_put_on corresponds to the WidowX robot evaluation; the other four correspond to the Google Robot evaluation.
# <model_path> is the path to `VLA-JEPA-Simpler.pt`, and <log_dir> is the root directory that contains the generated videos
# (by default, this is saved under `./results` within the evaluation output directory).
bash ./examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh <task_suite> <model_path> <log_dir>
```

**Notes:** Ensure each process has access to a GPU and verify that all checkpoint paths in the configuration files are correct before running the evaluation. For LIBERO, we evaluate the 4 task suites in parallel on 4 GPUs. For LIBERO-Plus and SimplerEnv, we run evaluations in parallel on 8 GPUs. If you have fewer GPUs available, modify the parallelization logic in the launch scripts accordingly.


<a id="acknowledgement"></a>
## 🤝 Acknowledgement

We extend our sincere gratitude to the [starVLA](https://github.com/starVLA/starVLA) project and the [V-JEPA2](https://github.com/facebookresearch/vjepa2) project for their invaluable open-source contributions.

<a id="citation"></a>
## 📝 Citation

If you find our code or models useful in your work, please cite [our paper](https://arxiv.org/abs/2602.10098):
```
@misc{vlajepa2026,
          title={VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model}, 
          author={Jingwen Sun and Wenyao Zhang and Zekun Qi and Shaojie Ren and Zezhi Liu and Hanxin Zhu and Guangzhong Sun and Xin Jin and Zhibo Chen},
          year={2026},
          eprint={2602.10098},
          archivePrefix={arXiv},
          primaryClass={cs.RO},
          url={https://arxiv.org/abs/2602.10098}, 
    }
```
