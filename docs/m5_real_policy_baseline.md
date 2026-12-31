# M5 Real VLA-JEPA LIBERO Policy and Condition-Locked TTT Validation

Last updated: 2026-09-09 (Asia/Shanghai)

Status: `PARTIAL` — the real No-TTT baseline and five-condition M5 control path
are implemented. One natural `pre_contact` diagnosis has now exercised real
retrieval, masked LoRA update, held-out validation, rollback/commit, stale-chunk
handling, and continued rollout across a five-condition paired engineering set.
No eligible `contact` diagnosis has executed TTT, and paper-scale matched-condition
success-rate estimation has not started. The first independently reviewed
dual-view phase bank is now encoded and loadable by the M5 runner; this closes
the bank-provenance/decoder prerequisite but does not retroactively qualify the
post-selected engineering pairs.

## 1. What this result establishes

The released VLA-JEPA-LIBERO checkpoint can directly control a real LIBERO
`OffScreenRenderEnv` in the same process as the project-owned M4 oracle. On
`libero_spatial` task 0, initial state 0, seed 7, the No-TTT policy reached the
real task predicate after 75 policy steps:

| field | result |
|---|---:|
| task predicate / reward / done | `true / 1 / true` |
| first successful policy step | `74` |
| first target-contact policy step | `40` |
| action chunk size | `7` |
| model inference calls | `11` |
| model load time | `70.0791 s` |
| first inference | `3.3080 s` |
| steady-state inference mean | `0.1578 s` |
| peak device memory | `5,830,111,232 bytes` |
| model parameters | `2,770,333,319` |
| trainable parameters during baseline | `0` |

This is the first real learned-policy task trajectory in this repository. It
establishes the M5 baseline path, not a success rate and not a MetaTTT gain.

## 2. Exact policy contract

`tests/smoke_m5_libero_policy.py` intentionally does not invoke the upstream
multi-suite, 50-trial shell script. It runs one task and one initial state and
records every action and predicate.

- Checkpoint loading preserves the runtime symlink path so its sibling
  `config.yaml` selects the verified project-owned Qwen3-VL and V-JEPA2 assets.
- Agent and wrist images are rotated 180 degrees, matching upstream LIBERO
  evaluation, then resized to `224 x 224`.
- The state is raw `[eef xyz, eef axis-angle, two gripper qpos]` with shape
  `[1,1,8]`. The released LIBERO data config does not normalize state.
- The first six action channels are unnormalized with training-time `min/max`;
  the gripper stays binary and is mapped to LIBERO `-1=open,+1=close`.
- One seven-step action chunk is inferred at policy steps `0,7,...,70`; the
  buffer refuses missing chunks, wrong shapes, or mid-chunk replacement.
- The canonical success signal is the real `_check_success()` task predicate.
  `reward` and `done` are recorded separately and never substituted for it.
- All model parameters are frozen and `ttt_enabled=false`.
- Phase-bank decoding is selected from manifest metadata. Reviewed banks use
  their real aligned agent/wrist directories; legacy banks retain the original
  repeated image-sequence behavior.
- The 10 object-settling steps are logged but excluded from the oracle phase
  timeout clock. Oracle monitoring is observational and does not change actions.

## 3. Phase and action evidence

The 75 policy observations were classified as:

```text
approach=37, pre_contact=3, contact=1,
engage=3, manipulate=30, post_condition=1
```

Target contact remained true from policy step 40 through step 74. The monitor
retained policy step 40 as a non-empty contact phase and emitted no adaptation
decision in the successful baseline. The gripper command was open for 38 steps
and closed for 37. All normalized, unnormalized, and simulator actions were
finite. A second successful run produced bitwise-identical simulator actions.

## 4. Runtime evidence

Authoritative v3 evidence (ignored by Git):

```text
.runtime/m5_no_ttt_spatial0_init0_v3/report.json
SHA-256 34287ed4980dc71f10d9f90b6b65e8c4bb42b113e128e709047aa45757e09ce6

.runtime/m5_no_ttt_spatial0_init0_v3/capture_sha256.txt
SHA-256 9108a6c22a08ef30d13a0d8ecc1f03cbbf96ba9bdc81b63c1459190fa0ab0548
```

The capture manifest binds 150 PNG inputs: agent and wrist views for each of
75 policy steps. The report contains all normalized, unnormalized and executed
actions, chunk offsets, inference times, reward, done, task predicate, target
contact, grasp/motion signals, phase and diagnostic decision.

Failure and correction history is retained:

- v1 stopped before inference because resolving the checkpoint symlink made
  the loader use the released run's stale `/home/dataset-local/...` paths.
- v2 completed the same learned-policy success, but its diagnostic monitor
  incorrectly counted 10 simulator settling steps toward the approach timeout.
- v3 preserves the symlink for loading and starts the oracle clock at policy
  step zero. Its actions match v2 exactly and it is the authoritative record.

## 5. Reproduction

Run long evaluation in one named `tmux` session after confirming the target
GPU is free. All writable state must remain below the project `.runtime/`
directory. The two appended dependency paths are read-only; appending them
keeps the model environment's torch, transformers and numpy packages dominant.

```bash
cd /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/VLA-JEPA
export CUDA_VISIBLE_DEVICES=0
export MACA_PATH=/opt/maca-3.8.0
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export HOME="$PWD/.runtime/home-m5"
export XDG_CACHE_HOME="$PWD/.runtime/cache-m5"
export HF_HOME="$PWD/.runtime/cache-m5/huggingface"
export TORCH_HOME="$PWD/.runtime/cache-m5/torch"
export LIBERO_CONFIG_PATH="$PWD/.runtime/libero_config"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa

/mnt/afs/liwenhao/agent/<USER>/envs/lda/bin/python \
  tests/smoke_m5_libero_policy.py \
  --checkpoint /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/runtime/VLA-JEPA-LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --suite libero_spatial --task-id 0 --init-state-id 0 \
  --max-policy-steps 250 --num-wait-steps 10 --seed 7 \
  --capture-dir "$PWD/.runtime/m5_no_ttt_spatial0/capture" \
  --output "$PWD/.runtime/m5_no_ttt_spatial0/report.json" \
  --libero-python-path /root/envs/gr00t_libero/lib/python3.10/site-packages \
  --libero-python-path /mnt/afs/zhengmingkai/raozf/benchmark/Isaac-GR00T/external_dependencies/LIBERO
```

## 6. What remains unproven

- One five-condition paired episode is not a success-rate estimate or confidence
  interval. It was selected after observing a stable `pre_contact` trigger and is
  engineering evidence, not an unbiased evaluation sample.
- Adaptation occurred for `pre_contact`, not the still-targeted `contact` failure.
  All five conditions succeeded, so this pair says nothing reliable about their
  relative success rates.
- The existing 3-video/10-entry phase bank is an engineering smoke bank without
  independent labels or held-out relevance judgments; it is insufficient for
  a paper claim.
- Pre-frozen learned-policy fixture coverage now includes successful
  middle-drawer and stove episodes plus one retained microwave failure; broader
  multi-init/multi-seed coverage, negative transfer, RoboCasa and
  oracle-versus-automatic localization remain open.

## 7. Condition-locked M5 implementation

`tests/smoke_m5_libero_ttt.py` now implements the complete engineering control
path:

```text
real learned-policy rollout
  -> M4 oracle diagnosis
  -> latest 8 agent-view frames encoded by the real frozen V-JEPA2 encoder
  -> M3 exact-index retrieval hard-filtered to the diagnosed phase
  -> immutable cross-condition experiment lock
  -> condition-specific phase/full/random token batch
  -> M2 shared-policy LoRA transaction
  -> held-out-video phase/nonphase/action validation
  -> commit or rollback
  -> discard any pre-update action chunk after commit
  -> continued rollout
```

The experiment lock hashes all fields that must be identical in a paired
comparison: checkpoint, suite/task/init state, action seed, horizon, settle
steps, action-chunk size, trigger step, diagnosed phase, ranked source videos,
train/validation video split, wrong-phase definition, frame/tubelet shape,
update steps, learning rate and random-token seed. Conditions may change only
the token-selection rule:

| condition | update data | budget statement |
|---|---|---|
| `no_ttt` | no update batch | no adaptation |
| `correct_phase` | diagnosed-phase tokens from locked training videos | reference phase-token mass |
| `full_video` | all future tokens from the same locked videos | fixed-video control; intentionally not called token-matched |
| `wrong_phase` | pre-registered wrong phase from the same videos | capped separately per video to exact reference token mass |
| `same_count_random` | seeded random tokens from each correct-phase context window | exact per-video reference token mass |

Every adapting condition validates on locked videos disjoint from the training
videos. Validation always uses the correct diagnosed phase plus its exact
nonphase complement. This permits a fair held-out check even for the full-video
training condition and prevents training/validation leakage.

The runner records query norm/dimension, retrieval ranking, experiment `lock_id`,
decoded windows, frame/tubelet masks, reference and actual token mass, losses,
gradient/update metrics, parameter drift, validation decision, transaction
outcome, stale-chunk disposal and all subsequent policy steps. No success label
or human-video action label enters the gradient.

## 8. First real condition-locked runs

Both runs used the real VLA-JEPA-LIBERO checkpoint on one MetaX C500, the real
LIBERO `libero_spatial/0` environment, seed 7, and the current three-video phase
bank. `expected_phase=contact` was deliberately kept strict.

| run | init | outcome | diagnostic evidence | adaptation |
|---|---:|---|---|---|
| v6 | 1 | success, 78 policy steps, 12 inference calls | step 47 produced `should_adapt=true`, phase `manipulate`, confidence `0.862745`, risk `0.95`, failure `object_control_failure` | rejected by the pre-registered contact-only experiment gate; no retrieval/update |
| v7 | 2 | success, 81 policy steps, 12 inference calls | no adaptation candidate | no retrieval/update |

Authoritative ignored artifacts:

```text
.runtime/m5_correct_phase_spatial0_init1_v6/report.json
SHA-256 866003c9a792bdfd6703df5bd65675c0d0c5b6ea05fdbb1ba01c95bef864b5f4

.runtime/m5_correct_phase_spatial0_init2_v7/report.json
SHA-256 6c3bba18d5c08e037498cfe2054d255eb082bd5b2dc1683db3d0ce328d57a646
```

v6 is positive evidence that an accepted diagnosis cannot silently expand to a
different phase just because the small bank lacks that phase. The bank contains
only `approach`, `pre_contact`, `contact`, and `engage`; the runner did not
reinterpret `manipulate` as contact and did not fall back to full-video. v7 is a
clean no-trigger success. Neither run demonstrates retrieval quality, an actual
gradient step, commit/rollback behavior in the real environment, or MetaTTT
policy improvement.

Attempts v1-v5 remain as failure provenance. v1 and v3 were terminated during
slow AFS environment discovery. v2 exposed a missing `timm`; v4 exposed an old
`transformers` without `VJEPA2VideoProcessor`; v5 exposed a `tokenizers`
version mismatch. The working setup uses `/root/envs/fastwam_plus/bin/python`
with project-owned `.runtime/vendor` read-only links to compatible `timm`,
`transformers`, and `tokenizers`. Those links and all runtime reports are ignored
and are not part of the Git deliverable.

## 9. First real five-condition paired update

Natural contact-gated search was extended through `libero_spatial/0` init states
3-7, `libero_object/0` init states 0-1, and `libero_spatial` tasks 4 and 7 at
init state 0. All nine additional episodes succeeded. They produced several
`pre_contact` and `manipulate` candidates but no accepted `contact` failure; no
phase was relabelled and no fallback was used.

`libero_spatial/4`, init state 0, seed 7 reproducibly emitted a natural
`pre_contact_timeout_without_progress` diagnosis at policy step 51. A second,
explicitly configured engineering run therefore set `expected_phase=pre_contact` and
`wrong_phase=contact`. All five reports share lock
`577ab6397f02bc6c96d4da575015941495841a050cdf3e0e85db8ce9de4c791a`,
the same trigger, recent-frame query, ranked retrieval, train/held-out videos,
pre-trigger actions, update budget, and action seed.

| condition | per-video train token mass | transaction | held-out phase improvement | action drift | outcome |
|---|---:|---|---:|---:|---|
| `no_ttt` | none | no update | — | — | success, 128 steps |
| `correct_phase` | `1.5, 1.5` | rollback | `-7.5817e-5` | `0.0026133` | success, 128 steps |
| `full_video` | `3.0, 3.0` | rollback | `-6.6638e-5` | `0.0017594` | success, 128 steps |
| `wrong_phase` | `1.5, 1.5` | rollback | `-1.7548e-4` | `0.0018752` | success, 128 steps |
| `same_count_random` | `1.5, 1.5` | commit | `+1.7643e-5` | `0.0015530` | success, 131 steps |

Correct-phase retrieval selected three `pre_contact` spans with a 1024-D unit
query vector. Two videos were used for training and the third was held out.
Each training mask was `[0.5, 1.0, 0.0]`, so context remained in the input while
only 1.5 future-token mass per video entered the main loss. Three real updates
had nonzero gradient norms (`0.00279`, `0.00278`, `0.00285`). The held-out loss
did not improve, so the transaction restored both model and optimizer state.

The seeded random condition used mask `[0.0, 0.5, 1.0]`, preserving the exact
per-video token mass but overlapping the correct mask by only `0.5`. Its small
positive held-out improvement passed the current safety thresholds, so the
transaction committed. The remaining stale chunk was discarded at step 51 and
a fresh post-update action chunk was generated at step 52. This is the first
real-environment evidence for both transaction branches. It is not evidence
that random tokens outperform correct-phase tokens: this is one selected pair,
all conditions succeeded, and the bank has only three non-independent videos.

Authoritative ignored artifacts:

```text
.runtime/m5_correct_phase_spatial4_init0_precontact_v17/report.json
SHA-256 5f099ce50040078ba5eb5c1bd48afb99563ab39a5dba15da4290fc469c0f9c16
.runtime/m5_no_ttt_spatial4_init0_precontact_v18/report.json
SHA-256 d73b91df5af3665b03642533021138178f2d4023e0b73fb7c955f310a8bc4123
.runtime/m5_full_video_spatial4_init0_precontact_v19/report.json
SHA-256 321bda5e0bcabe61c19413ef438e194725ea358ff32a87924306483a982a65fe
.runtime/m5_wrong_phase_spatial4_init0_precontact_v20/report.json
SHA-256 b4aec7e7e27eae8950337c3a0a568704de84bb7ae8e252d8e6a43de80384e084
.runtime/m5_same_count_random_spatial4_init0_precontact_v21/report.json
SHA-256 338f7ae718e5d49b0d41b2fe2fe42f0b2e08db686c59ec99c00ec597c5fdc3f6
.runtime/m5_spatial4_precontact_paired_v1/audit.json
SHA-256 7a6f995aeec4059da6bb07aae5566038213108209ada268d5d4c55a294fa1483
```

`metattt.scripts.audit_m5_reports` verifies the exact five-condition set,
experiment lock payload, retrieval order, trigger, pre-adaptation action prefix,
held-out split, condition-specific token budgets, transaction XOR, and mandatory
fresh chunk after a commit. The audit above passed with zero violations.

## 10. Outcome-blind contact search batch v1

Before producing any new outcomes, ten previously unrun task/init/seed units
were frozen in `configs/m5_contact_search_batch_v1.json` and committed as
`c5e1a5f`. The registration fixes the checkpoint revision, phase-bank hashes,
runtime-config hash, run order, contact-only gate, update budget, and the rules
to execute all units without phase relabelling or full-video fallback. Its
SHA-256 is
`181bd4953ea22551eb9bd6bab827733763b82afb967e03324848caf5776543ac`.

| suite/task | init/seed | candidates | success | policy steps |
|---|---|---|---:|---:|
| `libero_spatial/1` | `0/7` | none | yes | 104 |
| `libero_spatial/2` | `0/7` | none | yes | 91 |
| `libero_spatial/3` | `0/7` | `pre_contact` (2) | yes | 87 |
| `libero_spatial/5` | `0/7` | `pre_contact` (2) | yes | 95 |
| `libero_spatial/6` | `0/7` | `manipulate` (1) | yes | 106 |
| `libero_spatial/8` | `0/7` | none | yes | 91 |
| `libero_spatial/9` | `0/7` | none | yes | 111 |
| `libero_object/1` | `0/7` | `manipulate` (1) | yes | 123 |
| `libero_object/2` | `0/7` | none | yes | 115 |
| `libero_object/3` | `0/7` | `pre_contact` (5), `manipulate` (1) | yes | 125 |

All reports record project revision `c5e1a5f761384df58f5ebebd104afe0ed0a531cf`,
`required_expected_phase=contact`, and `triggered=false`. Thus no retrieval or
TTT update ran in this batch. The five reports with candidates demonstrate that
the experiment did not silently reinterpret alignment or post-grasp failures as
contact failures. Ten successful episodes are engineering coverage, not a
success-rate estimate or evidence against adaptation on genuinely failing
episodes.

Authoritative ignored report SHA-256 values, in manifest order:

```text
spatial1 48628a8166a97b2b3ebb505ece6eac3236a33cb611534158b4bbf19625c1324c
spatial2 63c0b0679fd7cea3d0ff043297bc0fdfccdab0dc6c53cd58822fc30cb583d862
spatial3 b3aacac97cf92495443b8dbc441c5332e0038d408353703d6fe99f8ac8653e5f
spatial5 ce32b5cfae9577e9ed99de17386e8419d78ace8b07de092a497dca7c2040b3a1
spatial6 4dd7d51cca924b7bca69b7840450d168e4e26b55261e2186438e6923ddd7143c
spatial8 0590c10c47eb0d500e1f8d391849720fac0002e8aa3107d0325aa834de50cd55
spatial9 cf708daff89af968f8c1498ba401d160506c107bf6cc792df9e3793d10e189b2
object1  274cbf94e336ec111a5ad7cabbd101c22849df6609c7ea3e97ea22fcaade2796
object2  aa83cc0f6e0cfcd0d75d8f66ca6cc9ffe88d5448730dc9fe72d283e648f631e8
object3  61ffc477816419b6e37d19eac9b3d5a57d41fe53d681e18499df619c050d24db
```

### 10.1 Outcome-blind contact search batch v2

After batch v1 finished, the same ten tasks with previously unrun init state 1
were frozen in `configs/m5_contact_search_batch_v2.json` before execution. The
registration commit is `18b8d97`; its SHA-256 is
`8cc01c82156e13a3b31b05f7a34ce70da1415dd7bb6518342abe573462851795`.
It retains the contact-only gate, executes all units, forbids phase relabelling
and full-video fallback, and is explicitly ineligible for paper statistics.

| suite/task | init/seed | candidates | success | policy steps |
|---|---|---|---:|---:|
| `libero_spatial/1` | `1/7` | none | yes | 99 |
| `libero_spatial/2` | `1/7` | `pre_contact` (3) | yes | 94 |
| `libero_spatial/3` | `1/7` | none | yes | 89 |
| `libero_spatial/5` | `1/7` | `manipulate` (1) | yes | 88 |
| `libero_spatial/6` | `1/7` | `pre_contact` (4) | yes | 102 |
| `libero_spatial/8` | `1/7` | `engage` (1) | yes | 93 |
| `libero_spatial/9` | `1/7` | `engage` (1) | yes | 115 |
| `libero_object/1` | `1/7` | `pre_contact` (7), `manipulate` (2) | yes | 119 |
| `libero_object/2` | `1/7` | none | yes | 116 |
| `libero_object/3` | `1/7` | `pre_contact` (3), `manipulate` (1) | yes | 125 |

All reports record revision `18b8d979d5b93e3e3b42c42485ef735387269d60`,
`required_expected_phase=contact`, `triggered=false`, and zero accepted
candidates. The three shards report zero failures. Report SHA-256 values:

```text
spatial1 a41f37702554a15690b9d2349d858257cc1f425227e23ca01f5cbca7fd51e4ea
spatial2 311f8aab2c30a7cfdc70af1f48630217795d0b6fde23762099671a4a307298d3
spatial3 8e2bb7e6eff8ff4fa0fea00a415f7d7068987725936f03eb4e68daac69e65881
spatial5 718157c56ad88454ed4a3aaff7b9a7d767f2a55a552f66d8ffa76cde0e6f2ac8
spatial6 d6b6075edd665309b2a190da58276661ab46fde256d32902b380fd1c80f88b89
spatial8 8deb2e12ac2009cc868c3d0603c8be46824ec80298338846db362c4e7925a465
spatial9 c19671c67dd67dec326c6c40a9334ab5adc0740ee9703ca9f13538f600bcd827
object1  6f1b225fa3425642b514d28f6cc874dbd1d196ecb2ccd3a199016ca5ee89e3d0
object2  a1f9373d9d97b58f7a6ab49010ce05a9664111e5ef2337786798e513428a9dfa
object3  cb213ea9e85c0d9825f60a178587d754b514759b8b2016c183bdb7d900b9257f
```

### 10.2 Outcome-blind LIBERO-Goal contact search batch v3

After both easier batches completed without a contact trigger, six previously
unrun single-object precision-placement units from `libero_goal` were frozen in
`configs/m5_contact_search_batch_v3.json` before execution. Compound multi-object
and articulated tasks were excluded to avoid confounding target-resolution
complexity with contact-failure search. The preregistration commit is `1c60bf6`;
its SHA-256 is
`e1dbcec9cce4bd929e6916c62e7dd38f8736aa1c808e5b9d8e99e5aebb1d4c41`.

| suite/task | init/seed | candidates | success | policy steps |
|---|---|---|---:|---:|
| `libero_goal/1` | `0/7` | none | yes | 88 |
| `libero_goal/2` | `0/7` | `approach` (120) | no | 250 |
| `libero_goal/4` | `0/7` | `approach` (6), `manipulate` (1), `release` (1) | yes | 127 |
| `libero_goal/6` | `0/7` | `pre_contact` (5), `manipulate` (1) | yes | 87 |
| `libero_goal/8` | `0/7` | none | yes | 75 |
| `libero_goal/9` | `0/7` | `approach` (24) | yes | 146 |

All three GPU shards exited with status zero and every report records revision
`1c60bf6f55f769ca29581944b8d752cd17ed7407`. The result is 5/6 task success,
158 diagnostic candidates, zero accepted contact triggers, and therefore no
retrieval, adaptation, or parameter write. In particular, the failed wine-bottle
placement remained an `approach` failure rather than being relabelled as contact.
This is an outcome-blind engineering search, not a success-rate estimate or an
adaptation comparison.

Authoritative ignored report SHA-256 values:

```text
goal1 db713ef84e6084e314f384a531c1c2eff694606ad40cf22238348b7dd392c62b
goal2 e68d52f6cbb6a2af74b2954f977e22718145504fadbf26a3bdc58364675e762a
goal4 580ab674b30b52f48885090cceb407da4480266cccbfc52f1a6fc9542e604674
goal6 d9e43f35cc4afb8dedb6997c158c43c37fa82a7410579447e3e81a4fc28a81e1
goal8 401d8c4cd619e7fcd4d1c93723f436163b921dad38baf3bfdb89cca2211ceb65
goal9 94172eba1a2154d710571c9df0a8022a33c90d83336bf58d73bc7169b18d425d
```

### 10.3 Auditable post-contact action probe

Natural search across the 26 preregistered units produced no accepted contact
failure. The runner therefore now supports a bounded physical intervention that
does not change the oracle, diagnostic thresholds, phase labels, retrieval, or
model parameters. After the first observed real target contact, it activates at
most once and replaces a fixed number of subsequent simulator actions with zero
pose delta plus either the LIBERO closed-gripper command (`+1`) or open-gripper
command (`-1`). The original policy action and actual simulator action remain
separate in every step record, while the source contact step and all application
steps are included in the final report.

The open-hold mode is the preferred first causal probe because closing can move
the rollout directly into `engage`. Its purpose is only to test whether breaking
a low-speed first contact makes the unchanged oracle emit
`contact_lost_before_stable_engagement` or `unstable_contact`. A real run must be
No-TTT and preregistered with a frozen task/init/seed and duration. Phase
relabeling and full-video fallback remain forbidden. Even a successful contact
trigger would establish a diagnosis/intervention path, not a MetaTTT gain; a
separate frozen five-condition experiment would still be required.

The first probe was frozen in `configs/m5_contact_open_probe_v1.json`, committed
as `e6d4f9b` before execution, and has registration SHA-256
`96a5e49e6dad246091f70ec1fc2d97a831b3ccd1622457f5409659075c9289da`.
It ran exactly one `libero_goal/9`, init 0, seed 7 No-TTT episode with five
open-hold steps. The report revision is the registration commit. All 79 policy
actions through the first contact step matched the earlier unperturbed batch-v3
run exactly. First contact remained at step 78 with `stable_grasp=false` and
object speed `0.0057097626850008965`.

The intervention replaced simulator actions at policy steps 79--83 with
`[0,0,0,0,0,0,-1]` while retaining each distinct policy action in the report.
The oracle produced an engage failure at step 81, which the contact-only
experiment gate rejected. Contact was re-established at step 83 and lost at
step 84; the unchanged oracle then emitted the accepted `contact` diagnosis,
`failure_type=unstable_contact`, risk `0.92`, confidence `0.8627451`, and
evidence `contact_lost_before_stable_engagement`. The No-TTT condition performed
retrieval for auditability but had no train batch, no trainable parameter and no
adaptation transaction. The policy later recovered and succeeded at step 155
(`156` policy steps).

The probe audit verified the frozen revision, exact pre-intervention action
prefix, source contact step, five executed intervention actions, contact-only
accepted candidate, absence of parameter writes, final task predicate, and 312
dual-view capture images. Report SHA-256:

```text
51b2ee6cbb96593b18055e2c8a9c97432bb0a8ac2ec13c60e4900950184a7cbe
```

This is the first real accepted contact diagnosis in M5, but it is deliberately
induced and therefore only validates the causal trigger path. The experiment
lock now includes the intervention mode and duration. The paired-report auditor
also compares original policy actions, executed actions, and per-step
intervention metadata through the trigger, then verifies every runtime mode and
duration against the lock. A new preregistration is still mandatory before the
five-condition engineering pair is run.

### 10.4 First contact-triggered five-condition engineering pair

The follow-up pair was frozen in `configs/m5_contact_open_paired_v1.json`,
committed as `3eba9ff` before execution, and has registration SHA-256
`f8901c77475ddc38a4e2ea5e5b0adb9db3a80f3f751a80b0310267f98246c3cf`.
All five conditions ran from independent checkpoint loads with the same
`libero_goal/9` init 0/seed 7, open-hold 5-step intervention, contact trigger at
step 84, ranked three-video retrieval and lock
`4c86f389c47f07163f76de722a27760ca9c48ca4d13b1b77f9bd1f2facee736d`.
All reports record revision `3eba9ff`; the original policy action, executed
action and intervention metadata agree through the trigger.

Correct-phase used per-video token mass `[1.5,1.5]`, achieved held-out phase
improvement `0.0001082420`, action drift `0.00156093`, and committed. Full-video
used `[3.0,3.0]`, while wrong-phase and same-count-random used `[1.5,1.5]`;
their phase improvements were respectively `-0.000240326`, `-0.000318289`, and
`-0.000551701`, so all three rolled back. Correct-phase discarded its stale
chunk and inferred a fresh one. Every condition later succeeded in 156 policy
steps, so this single controlled pair provides no success-rate separation.

The first version of the auditor passed this set, but post-run inspection found
that random seed 107 produced exactly the same token mask as correct-phase on
both training videos (`reference_overlap_mass=[1.5,1.5]`). This makes the random
control scientifically degenerate even though its token budget is correct. The
builder and auditor now hard-reject full random/correct mask identity. Re-audit
under the stricter rule returns `passed=false` with exactly that violation;
SHA-256 `7aac740c555fcaf054d6fc3ebb01f0bcc67e72617947949de0241a1a15f10c7d`.
The run remains valid evidence for the contact-triggered correct/full/wrong
update and transaction paths, but not a valid five-condition comparison.

Report SHA-256 values:

```text
no_ttt            44bac59276e8e77def685f5cccc7029ea1c1a6e08458e6d769536774045a469d
correct_phase      7fdc3bb2d6db69c5602209db68e276bf59b9defb4628166687639f64bd21db21
full_video         7200a3ceb7a17b5674fc70bf090ceb2091d880a3b4a8adb19da891aea234c0c5
wrong_phase        6278e52325812a1dd753f2bd215e4a529a3b924439c85514053d5492cf650a0f
same_count_random  f2fa3092700c62b60de3259889f3a047273d43ee69ae93527d28f53596cb4e9b
```

### 10.5 Non-degenerate contact-triggered pair v2

The hard gate was committed before a new registration. V2 was then frozen in
`configs/m5_contact_open_paired_v2.json`, committed as `3369e07` before any v2
rollout, with registration SHA-256
`7fc3e92b955b9d59725d7787032e3aeb612892fbd0e03b336abaaeae6f7e8e79`.
Seed 7 was selected using only the frozen reference mask: it is the smallest
non-negative seed with overlap no greater than `0.5` on either row. All five
conditions were rerun from fresh checkpoint loads; no v1 report was reused.

The strict audit passes with zero violations, trigger step 84, and shared lock
`349f0cb96d934d234a632601f7d39dde0a6ada6963f79239fc859bd71e6e4db9`.
Correct-phase mask is `[[0,0.5,1],[0,0.5,1]]`; random is
`[[1,0.5,0],[0.5,1,0]]` with overlap `[0.5,0.5]`. All adapting conditions had
finite nonzero gradients for three steps. Outcomes:

| condition | token mass/video | held-out phase improvement | transaction | action drift | policy steps / success |
|---|---:|---:|---|---:|---:|
| No-TTT | none | n/a | none | n/a | 156 / yes |
| correct-phase | 1.5 | +0.000214577 | commit | 0.00140671 | 156 / yes |
| full-video | 3.0 | +0.000079513 | commit | 0.00137115 | 157 / yes |
| wrong-phase | 1.5 | -0.000120640 | rollback | 0.00129673 | 156 / yes |
| same-count-random | 1.5 | +0.000045061 | commit | 0.00165469 | 148 / yes |

Every commit discarded the stale action chunk and performed fresh inference on
the next policy step. The correct-phase held-out improvement is larger than the
other conditions in this one run, but all conditions succeed and random finishes
earliest. The unit was deliberately selected after the No-TTT causal probe, and
the bank contains only three non-independent simulator videos. Consequently,
neither the loss ordering nor policy-step ordering is a MetaTTT benefit result.

Report and audit SHA-256 values:

```text
no_ttt            6072a96eb627216914ea673ca6efc573374152ba3482f760c9816cc4213de41e
correct_phase      4c15a28a37fe6c94218ff748b310118d4c89ee896f19a5a8742437d891ccd515
full_video         216bd171c41eb3a4130db2e8320c65a30540f6502ee1244216aa28254a8f98e1
wrong_phase        1ac6c0b9835f07534c85f3fc00c120348c8a8cc7fce79ac23d61aa84b4760277
same_count_random  043a56c88fdc9b26305aa82470569adbb6e48dea54ada22ea04172ce0d5ac1bd
paired audit       b1a794c886f9331943d3a976311c2293df33b96603706510ea035de2e0fa9fa8
```

### 10.6 Study-level eligibility gate and paper summary tooling

Passing the per-unit paired audit is necessary but not sufficient for a paper
success-rate table. The study layer in
`metattt/evaluation/m5_study.py` therefore refuses to aggregate unless the whole
manifest is independently selected and outcome blind. Study schema v2 separates
natural failures from preregistered controlled shifts:

- every unit declares `study_type=natural_failure` or
  `study_type=preregistered_controlled_shift`, an explicit `shift_class`,
  `paper_statistics_eligible=true`,
  `selection_provenance=preregistered_outcome_blind`, `post_selected=false`,
  `controlled_probe=false`, and carries a registration id plus frozen
  registration SHA-256. Both each unit digest and the whole-study digest are
  recomputed from canonical sorted JSON; report paths may be attached after
  execution, but changing any frozen registration field rejects the study;
- the phase bank is independently labeled and its manifest, embedding-cache and
  reviewer-annotation-attestation SHA-256 values are recorded in the registration
  and every runtime report;
- the manifest binds the full expected project git revision, and each report's
  suite/task/init/action-seed and revision must match the manifest;
- every unit freezes the static experiment-lock fields (checkpoint, horizon,
  phase/wrong phase, frame/tubelet shape, update budget, random seed and
  perturbation) plus retrieval/validation counts; each report must match them;
- the study must contain at least 10 eligible units across at least 2 tasks and
  2 action seeds. These are hard minimums for the aggregator to run at all, not
  a claim that the sample is statistically powered;
- any failed unit audit, duplicate unit or lock, missing report set, degenerate
  random/correct overlap, or post-selected/probe unit rejects the whole study
  and suppresses every aggregate metric.

For `natural_failure`, `shift_class` must be `natural`, no controlled-shift
metadata may be present, and every report must lock and execute contact
perturbation as `none/0`. For proposal §4.5 controlled-failure experiments,
`preregistered_controlled_shift` requires a non-natural shift class plus a frozen
shift id, intervention, mode, positive step count, activation rule, seven-value
simulator action, and `applied_to_all_conditions=true`. The study audit compares
that registration against every condition's experiment lock, runtime source and
applied steps, and each applied trace action. This makes a controlled shift
paper-eligible as a separately labelled shift experiment; it does not turn the
old one-off causal probe or post-selected engineering pair into paper evidence,
and it must never be presented as natural-deployment success rate.

The real runner now records the exact phase-bank manifest and embedding SHA-256,
the annotation attestation SHA-256 carried by the reviewed manifest, and a
manifest-derived adaptation-view protocol. A reviewed dual-view bank is reported
as `declared_dual_view_agentview_and_wrist`; the legacy smoke bank remains
explicitly labelled as duplicated single-view input.

The command-line entry is
`metattt.scripts.summarize_m5_study <manifest.json> [--output summary.json]`. It
resolves each unit's five report paths relative to the manifest, refuses to
overwrite an existing output, and exits with code 1 on any eligibility
violation. The summary reports per-condition success rate with a 95% Wilson
interval, paired success-rate differences for correct-phase versus the other
four conditions, rescue and negative-transfer counts against No-TTT,
policy-step differences, commit/rollback rates, mean phase improvement and
action drift, adaptation token mass, gradient steps, inference calls, and
inference/adaptation/rollout seconds.

The engineering v1 and v2 pairs are deliberately excluded from paper statistics:
both registrations mark `paper_statistics_eligible=false`, and v1 additionally
failed the degenerate-random gate. Their reports can be used only to reproduce
the rejection path. The existing blank review packs are likewise ineligible
until independent annotations and the phase-bank manifest digest are frozen.

### 10.7 Frozen reviewed-bank controlled-shift study v1

`configs/m5_controlled_contact_shift_reviewed_v1.json` is the first schema-v2
registration. It was created before any listed unit was run and binds executable
code revision `535cd2168b04ade7c544a1d2d299693ea1b2207c`, the reviewed dual-view
bank manifest/cache/annotation digests, and canonical study registration digest
`c0026b90f1fdfc944c6b26507f339c1c8e54652b90bd0e84ad82420053a020b0`.
The JSON file SHA-256 is
`704416e66a20211cc23bcb41ef3945608787cdacb3bc628413749c2b1bf38467`.

The ten previously unrun units cover `libero_spatial` tasks 1 and 2, init states
2--6, and action seeds 7 and 11. Every unit freezes contact diagnosis,
`manipulate` as the matched-mass wrong phase, Top-3 retrieval with one held-out
video, 8 frames, tubelet 2, three updates at `1e-5`, and the identical
`hold_open_after_contact/5` shift. Random-token seed 0 was selected only from the
frozen bank masks: all 45 possible two-training-video pairs were checked, none
was tensor-identical or fully overlapping on both rows, and the maximum observed
per-row overlap ratio was 0.5. No new rollout outcome entered that choice.

This registration commits to retaining all units and all five conditions,
including no-trigger or failed runs; no phase relabel, full-video fallback, or
outcome-based stopping is allowed. Because the registration itself is committed
after the frozen executable revision, execution must use a clean checkout of
the registered revision while reading a verified copy of this manifest. The
registration alone is not evidence of a MetaTTT gain.

## 11. Oracle-blinded phase review pack

The ten preregistered learned-policy captures were exported to
`.runtime/m5_blind_phase_review_v1` with
`metattt.scripts.build_blind_phase_review`. The builder validates every frozen
suite/task/init/seed unit, the required expected phase, continuous policy steps,
and the presence of both `agentview` and `wrist` input images. It copies into a
temporary directory, verifies every copied SHA-256, and publishes atomically
without overwriting an existing output.

Only the `public/` directory may be given to an independent reviewer. It contains
task instructions, opaque episode IDs, 1048 policy frames, 2096 dual-view images,
per-image hashes, generic phase-label instructions, and a blank annotation
template. It contains no registration name, source report path, oracle phase,
diagnostic candidate, trigger, failure type, reward, success, or TTT outcome.
`private_mapping.json` retains the frozen registration and source-report mapping
and must remain hidden until labels and the reviewer attestation are final.

| artifact | value |
|---|---|
| bundle ID | `blind-phase-review-cac2df74df3204a8` |
| episodes / policy frames / images | `10 / 1048 / 2096` |
| total bytes | `114257262` |
| public manifest SHA-256 | `dbdf089a9c8035113afff952a15bc266e942072cf107622aef323e37bc0703c7` |
| blank annotation template SHA-256 | `6eb8792fb698e6ca029f72ea4e2bbe5ad6b64e7f18eed1b20de97c904c7cc865` |
| private mapping SHA-256 | `a14e3bbc7d4dae686d03d1c061a20f6056bf8544a5698a3ddcf3c7beda4dc2c9` |

Batch v2 was exported separately as
`blind-phase-review-9d89d176ce637b07`: 10 episodes, 1040 frames, 2080 images,
and 113263609 bytes. Its manifest/template/private-mapping SHA-256 values are
`44ae9c6a...dbfae`, `d98e8aec...7a821`, and `06dc7f62...de3fe` respectively.
All 2080 image hashes match and its template is also blank. Neither pack has
independent labels yet.

Batch v3 was exported independently as
`blind-phase-review-57e3be0f236f5317`: 6 episodes, 773 frames, 1546 images,
and 75984459 bytes. Its manifest/template/private-mapping SHA-256 values are
`280cc7bb...f0669`, `678bb4d5...a9903`, and `d9e58215...74471`. A full
post-build audit recomputed all 1546 image hashes with zero mismatches, found no
hidden source fields, confirmed zero segments and blank attestations, and
verified that the real validator rejects the blank template at the missing
annotator gate. This third pack also has no independent labels and is ineligible
for phase-bank encoding.

A post-build audit recomputed all 2096 image hashes with zero mismatches, checked
the public key set for hidden source fields, confirmed all annotations and
attestations remain blank, and matched the manifest/template hashes stored in the
private mapping. This is a review-ready data package only. No independent human
has labeled it yet, so none of its frames may be added to the paper-use phase bank.

`metattt.scripts.validate_blind_phase_review` is the mandatory post-review import
gate. It rechecks the manifest/template bindings and every image, requires all ten
opaque episode IDs in frozen order, requires every frame to be covered by
contiguous legal phase segments, and accepts only a named/date-stamped reviewer
attestation with `independent_human_verified=true`, both source-seen fields false,
and `paper_use_status=review_complete`. Running it against the real blank template
returns exit code 1 at `provenance.annotator must be a non-empty string`; no import
approval object is produced.

After successful validation, `metattt.scripts.import_blind_phase_review` can
produce an M3-readable `metattt.phase_manifest.v1`. It calls the full validator
again, refuses to overwrite an existing path, preserves all reviewed half-open
phase spans, points each video at its episode root, records both camera
directories and the six-digit frame pattern, and marks every record
`encoded=false`. It does not modify the current three-video bank, build V-JEPA2
embeddings, or launch TTT. Against the real blank template it returns exit code 1
and creates no output manifest.

`MultiViewImageSequenceFrameDecoder` consumes that contract and stacks aligned
`agentview` and `wrist` frames as two distinct views. Tests verify frame order,
duplicate-index behavior, missing/unsafe paths, and unequal pixels across views;
the original single-view decoder and old bank remain backward compatible.

`build_encoder_batches` now accepts this decoder explicitly. A synthetic
completed-review test runs the complete gate/import/window/batch path, verifies
`[B,2,T,C,H,W]`, aligned distinct camera values, contact-only frame/tubelet
masks, and zero main-loss contribution from context and other phases. The real
v1/v2 templates remain blank and were not passed to encoding or training.

## 12. Verification and regressions fixed

- M5 report-audit tests: `4 passed in 1.76s`.
- Full repository suite after locking the post-contact intervention: `210 passed in 14.10s`.
- M5 report-audit plus study-summarizer tests: `22 passed in 5.01s`.
- Full repository suite after adding the study-level eligibility layer:
  `229 passed in 19.67s` with `MACA_PATH=/opt/maca-3.8.0`.
- The prior unperturbed five-condition report set still passes the updated audit,
  preserving compatibility with reports produced before intervention fields existed.
- The real M5 script passes Python compilation.
- The new live-query test verifies the inference-only V-JEPA2 query contract.
- A full-suite run caught and fixed two backward-compatibility regressions:
  the `metattt.adaptation` package once dropped existing Accelerate/DeepSpeed
  public exports, and the original single-batch adaptation entry incorrectly
  rejected standard `.module` wrappers. Both distributed fake-engine paths and
  all new held-out-video paths now pass together.

The first test command without `MACA_PATH` failed inside MetaX Triton discovery;
the authoritative test runs explicitly set `MACA_PATH=/opt/maca-3.8.0`. This is
an environment requirement, not an algorithmic result.

## 13. Reproducing the condition runner

Use a fresh output directory and one named `tmux` session. The shown command
keeps every writable cache and report below the repository and reuses external
LIBERO code read-only:

```bash
cd /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/VLA-JEPA
export CUDA_VISIBLE_DEVICES=0 MACA_PATH=/opt/maca-3.8.0
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/.runtime/vendor:$PWD"
export HOME="$PWD/.runtime/home-m5"
export XDG_CACHE_HOME="$PWD/.runtime/cache-m5"
export HF_HOME="$PWD/.runtime/cache-m5/huggingface"
export TORCH_HOME="$PWD/.runtime/cache-m5/torch"
export LIBERO_CONFIG_PATH="$PWD/.runtime/libero_config"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

/root/envs/fastwam_plus/bin/python tests/smoke_m5_libero_ttt.py \
  --checkpoint /mnt/afs/liwenhao/agent/<USER>/MetaTTT_learn/weights/runtime/VLA-JEPA-LIBERO/checkpoints/VLA-JEPA-LIBERO.pt \
  --phase-bank-dir "$PWD/.runtime/m3_libero_phase_bank_v1" \
  --condition correct_phase \
  --suite libero_spatial --task-id 0 --init-state-id 3 --seed 7 \
  --expected-phase contact --wrong-phase-name pre_contact \
  --retrieval-top-k 3 --validation-video-count 1 \
  --query-frames 8 --update-steps 3 --learning-rate 1e-5 \
  --allow-no-trigger \
  --output "$PWD/.runtime/m5_correct_phase_spatial0_init3/report.json" \
  --capture-dir "$PWD/.runtime/m5_correct_phase_spatial0_init3/capture" \
  --libero-python-path /root/envs/gr00t_libero/lib/python3.10/site-packages \
  --libero-python-path /mnt/afs/zhengmingkai/raozf/benchmark/Isaac-GR00T/external_dependencies/LIBERO
```

After producing all five JSON reports, run the paired contract audit before any
comparison:

```bash
/root/envs/fastwam_plus/bin/python -m metattt.scripts.audit_m5_reports \
  <no_ttt.json> <correct_phase.json> <full_video.json> \
  <wrong_phase.json> <same_count_random.json> --output <audit.json>
```

## 14. Next required evidence

1. Register the next fixed LIBERO task/init/seed batch before execution and
   continue until a real accepted `contact` diagnosis occurs; do not lower a
   `pre_contact` or `manipulate` diagnosis to contact.
2. On the first contact trigger, verify the report contains real retrieval,
   masks, token masses, losses, nonzero gradients, drift, validation,
   commit/rollback, stale-chunk behavior and later rollout steps.
3. Repeat the five locked conditions on contact-triggered and independently
   selected task/init/seed units; do not reuse this selected pre-contact pair as
   an unbiased performance sample.
4. Give only the prepared `public/` pack to an independent reviewer, run
   `validate_blind_phase_review` on the returned completed copy, and only expand
   the phase bank when it returns `approved_for_phase_bank_import=true`; then run
   `import_blind_phase_review`, audit the manifest, and use the tested explicit
   dual-view decoder path before encoding it into a new non-overwriting bank.
5. Run paired multi-task, multi-seed evaluation with confidence intervals,
   negative transfer and adaptation cost.

Until steps 1-5 are complete, the engineering implementation may be described
as condition-ready, but the proposal's correct-phase advantage remains untested.
