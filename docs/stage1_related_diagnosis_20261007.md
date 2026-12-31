# Related Adaptation Diagnosis

## Completed primary comparison (2026-10-07 15:10)

The full original LIBERO-Plus baseline/related comparison is now available:
baseline **4075/4920 (82.8252%)**, related **4080/4920 (82.9268%)**.
The observed difference is **+0.1016 percentage points**, not a decline.
Related rescues 86 baseline failures and loses 81 baseline successes.
Exact paired McNemar p=0.7570. Name-prefix family-bootstrap sensitivity
interval: **[-0.2613,+0.4769] percentage points** (10000 resamples,
suite-stratified, seed 20261007). This does not establish improvement,
equivalence, or a systematic harmful effect.

Object: baseline 1995/2518 versus related 2000/2518.
Spatial: both 2080/2402. The net gain of five is entirely in Object.
Original LIBERO still has the one-net-failure difference (995 vs 996/1000).

Therefore the original broad premise "related is worse than base" does not
hold for the completed Plus comparison. Earlier marginal-rate decreases
were affected by unmatched coverage; the completed original LIBERO
difference is tiny and statistically unresolved. Shared-LoRA action changes
and nonlinear threshold propagation are observed, but they do not by
themselves explain a systematic deterioration that these data do not show.

The remaining objective is honest mechanism discrimination and prospective
candidate validation, not forcing an improvement or explaining away an
established negative effect. At 15:08, the overall original experiment had
16504 completed records and 16 live workers; irrelated1/irrelated2 remained
incomplete. No candidate NPU/closed-loop experiment has run.

## Scope and current evidence

Read-only analysis on notebook-ckx (`9b6ac857-0247-48be-930e-e02a99378e2c`), 2026-10-07 around 01:04-01:10 Asia/Shanghai. Original full evaluation remains running with 16 processes. No model, original code, evaluation rule, or original result was modified.

Sources:

- `/home/ma-user/work/<USER>/outputs/ctx6_full/**/results/*.json`
- `/home/ma-user/work/<USER>/outputs/context_v6_train_20261005/{related,irrelated1,irrelated2}/{status,training_history}.json`
- `/home/ma-user/work/<USER>/code/metattt_context_v6_20261005/metattt/adaptation/cumulative_context.py`
- Same code root: `metattt/adaptation/lora.py`, `metattt/scripts/eval_contact_context.py`.
- Prior protocol and bank documentation: `docs/contact4s_full_eval_20261005/PROTOCOL.json` and `BANK_README.md`.
- Local reproducible read-only queries: `.ckx_diagnose.sh`, `.ckx_train_summary.sh`, using `.ckx_remote.ps1`.

## What is actually lower?

Completed original LIBERO Object+Spatial: baseline 996/1000; related 995/1000. Related rescues 3 baseline failures and loses 4 baseline successes. Exact paired McNemar p=1.0. Object is 500/500 in both conditions. Thus the observed -0.1 percentage point difference is one net failure in Spatial, not evidence of systematic deterioration. It does not prove equivalence or exclude small effects.

In the later paired Plus snapshot there are 2827 common jobs, 49 rescues and 46 regressions. Related is **+0.106 percentage points**, exact paired McNemar p=0.83756. The earlier comparison of marginal success rates used different completed task sets and cannot establish a negative treatment effect.

An episode-level normal approximation gives a Plus difference interval of about [-0.57,+0.78] percentage points. This is exploratory, ignores dependence among variants of the same underlying task, and is not the final inferential interval. Original LIBERO has too few discordances to rely on the corresponding normal approximation.

All numbers are partial snapshots, not final evaluation results. Current positive differences must not be promoted as established improvement.

## Where gains and losses occur

Paired Plus snapshot (2827 jobs):

| Perturbation | Paired n | Rescues | Regressions |
|---|---:|---:|---:|
| Background Textures | 308 | 1 | 1 |
| Camera Viewpoints | 460 | 18 | 18 |
| Language Instructions | 452 | 3 | 2 |
| Light Conditions | 261 | 1 | 0 |
| Objects Layout | 439 | 5 | 5 |
| Robot Initial States | 448 | 9 | 10 |
| Sensor Noise | 459 | 12 | 10 |

Difficulty 3 has 17 rescues vs 7 regressions; difficulty 5 has 11 vs 18. These exploratory subgroup differences are incomplete, multiply compared, and not proof of a difficulty-specific mechanism. Do not select only favorable groups for final reporting.

## Training evidence

All three training runs report 75 optimizer steps, 300 example exposures, real 40-frame forward/backward verification, frozen base weights, and nonzero adapter and action changes. Zero-adapter action delta is zero. This weighs against "the adapter did not train or was never connected to the policy" as a general explanation.

| Condition | Epoch 1 mean WM loss | Epoch 3 mean WM loss | Synthetic fixture max action delta |
|---|---:|---:|---:|
| related | 1.9068906355 | 1.9063943279 | 0.07421875 |
| irrelated1 | 1.9278021848 | 1.9271631122 | 0.03125 |
| irrelated2 | 1.9329709232 | 1.9324708176 | 0.0068359375 |

Related loss declines approximately 0.026% between epoch means. These are online training losses, not fixed-checkpoint held-out measurements. This does not establish generalization, saturation, or an optimum training budget. Cross-condition loss levels use different inputs and are not directly comparable as method quality.

The action fixture is explicitly not real robot telemetry. Its single maximum difference does not measure average rollout action error or identify physical units.

## Mechanism supported by code, not yet causally validated

`train_cumulative_windows` requires world-model loss only. It updates shared Qwen LoRA, also used by the policy, while freezing the action head. It has parameter-space drift regularization but no direct action-consistency term. Thus improving external-video prediction does not mechanically guarantee retaining or improving task actions.

The related run updates 802816 adapter parameters. At step 75, raw mean squared parameter drift is 4.1676685e-8. Multiplying by the protocol drift weight 1e-3 yields about 4.17e-11 in the objective, versus WM loss about 1.90.

Loss magnitude alone does not prove gradient irrelevance. For the implemented mean squared parameter penalty, ideal real-arithmetic gradient norm is `2 * lambda * sqrt(drift / parameter_count)`, about 4.56e-10 at that step, versus logged total gradient norm 0.00604. This strongly suggests very weak parameter anchoring at the recorded point; actual dtype and optimizer effects still require direct measurement. Do not claim that increasing the coefficient necessarily improves success.

Working hypothesis: a small change in an auxiliary objective can alter action-sensitive shared representations, yielding approximately balanced rescues and regressions. Current evidence supports this as a candidate, not the proven cause of the one net LIBERO loss.

Other unresolved contributors:

- Original-task ceiling: only four baseline failures out of 1000.
- Contact-window and control quality: the bank includes full four-second windows; first/last windows are not verified non-contact labels. Prior bank audit reports proxy contact in 19/100 first windows and 79/100 last windows, with five tail/contact overlaps.
- All-window equally weighted latent prediction may dilute contact-specific signal; no contact-weighting ablation exists yet.
- External source videos versus deployment task distribution: plausible mismatch, not yet quantified causally.

## Next validation steps

1. Finish original frozen four-condition evaluation and construct a fixed paired table with source-task cluster uncertainty; record all rescues and regressions and all error/missing records.
2. On a prespecified diagnostic observation set independent of the inspected benchmark outcomes, compare baseline and adapters' action differences and fixed-checkpoint WM losses. Validate regularizer gradient norms in actual training dtype.
3. Register an isolated adapter-strength ablation (baseline, 0.5 strength, full strength) with unchanged observations, initial states, seeds, and success rule. Scale the adapter contribution, not both LoRA factors. Zero must exactly reproduce baseline. Label reuse of the original evaluation tasks as exploratory.
4. If diagnostic evidence supports action drift, test a separately trained action-consistency or correctly scaled trust-region variant. Use a separate development source for choosing hyperparameters and reserve an untouched validation source or clearly state that independent confirmation is unavailable.
5. Run new accelerator work only when it can be scheduled without disrupting original full evaluation. Preserve original adapters, source identity, outputs, and full negative results. Do not patch running evaluation code to relax resume identity checks.

## Completion status

The apparent Plus decline is explained by unmatched subsets; original LIBERO's tiny negative difference is statistically unresolved. Shared-policy drift with weak parameter anchoring is an evidence-backed hypothesis awaiting ablation. No causal mechanism, corrective modification, or final Stage 1 improvement has yet been experimentally established. The broader objective remains unfinished.

## Implementation progress after the initial diagnosis

At 2026-10-07 01:21, a fresh remote inspection confirmed 16 original evaluation
processes, 11809 completed records and no error records. All workers have
produced new results since restart. Remaining original work still occupies
the authorized evaluation slots.

The isolated diagnostic implementation and prospective exploratory protocol
are now in `docs/stage1_strength_ablation_20261007/`.
Four CPU tests of the actual project's LoRA implementation passed.
The frozen pilot manifest selects 275 Plus jobs without reading outcomes,
for 825 paired rollouts at strengths 0, 0.5 and 1.
Next work: implement a separate evaluation runner with explicit intervention
identity and exact baseline gate, verify real-checkpoint policy equivalence,
then schedule the registered pilot when original evaluation capacity is free.
Do not route modified strength results into original `ctx6_full` directories
or claim that passing the implementation tests establishes experimental gain.

At 01:36 the original experiment had 11903 completed records and 16 live
evaluation processes, with no error records. The separate strength runner
has since been implemented locally and all seven CPU checks passed. Its
full remote runtime and actual policy baseline-equivalence gate remain
unverified; no new closed-loop intervention has been launched. See
`docs/stage1_strength_ablation_20261007/PROTOCOL.md` for the fixed pilot
and explicit remaining gates.

## 02:04 snapshot and remote compatibility audit

At 2026-10-07 02:04:56, 12094 records were completed and 16 evaluation
processes were live. Plus baseline was 4074/4919, related 2547/3066.
For exactly the 3066 common jobs, baseline was 2543 and related 2547:
52 rescues, 48 regressions, net +4 (approximately +0.1305 percentage points).
This still does not support a systematic negative effect or establish gain.
The original evaluation continued producing results; no error records were
present in that scan.

Read-only AST inspection of the actual remote source confirms the runner's
dependencies `exclusive_worker_lock`, `run`, `load_model`,
`inject_study_adapters`, and `fixture_action` exist. This verifies interface
availability, not full runtime compatibility.

The original `fixture_action` uses two external-video images and an all-zero
robot state. Its reported action deltas must therefore not be presented as
physical robot telemetry or a representative rollout action-error measure.
A baseline-equivalence engineering gate may use such controlled fixtures,
but assessing policy drift needs diverse real evaluation observations and
paired closed-loop outcomes. No real-checkpoint gate has run yet.

At 02:41:44, the real-checkpoint **CPU engineering gate** was launched;
at 02:42:54 PID 243788 was live and loading the verified checkpoint.
This supersedes the preceding "not run yet" status, but no gate pass or
closed-loop benefit has been observed. Details and bounded resource limits
are in the strength-ablation protocol. Query `.ckx_gate_status.sh` before
deciding the next action; do not restart based on a stale status file.

## 02:55 baseline completion

At 2026-10-07 02:55:57, all 4920 Plus baseline results were completed:
4075 successes (82.8252%). Object: 1995/2518; Spatial: 2080/2402.
Original total was 12470 completed records with 16 live evaluation processes.

Related had 2692 successes among 3271 completed jobs. On those same jobs,
baseline had 2687 successes: 56 rescues versus 51 regressions, net +5
(+0.15286 percentage points). The full baseline rate must still not be
directly contrasted with the incomplete related marginal rate.

CPU gate PID 243788 was confirmed live at 02:55:43, 14 minutes after launch,
and had advanced to baseline fixture index 2. No strength comparison was yet
available. Keep the original time limit; if it expires, preserve the failed
attempt and diagnose throughput before allocating another run.

CPU gate v1 subsequently timed out (exit 124; no process remaining, checked
03:15). One revised, separately recorded v2 attempt uses the same samples
and checks, a two-hour CPU limit, and per-result persistence based on measured
throughput. It was confirmed live at 03:28, at baseline fixture 0.
This is a resource-budget correction, not evidence for or against the
adaptation method. No complete engineering or closed-loop pass exists yet.

## 04:26 update

The four CPU zero-strength fixture comparisons all exactly matched their
baseline actions. Two half-strength action outputs are now saved, but
full-strength counterparts and final gate completion are pending.

Original full evaluation: 13042 completed records, no error records, 16 live
evaluation processes. Plus related has 2906 successes on 3548 jobs versus
2899 baseline successes on the same jobs, 61 rescues and 54 regressions:
net +7, approximately +0.1973 percentage points. This small partial-sample
positive difference remains insufficient to establish an improvement.
Full Plus baseline remains 4075/4920.

## Completed CPU strength diagnostic

At 05:05:26 the real-checkpoint CPU engineering gate had completed with
exit code 0. All four zero-strength outputs exactly reproduced baseline and
adapter tensors were unchanged. Half strength reduced maximum action drift
on three fixtures but increased it on the fourth (0.12950 versus 0.07644).
Thus "halving adapter residual always reduces final action drift" is
contradicted by a controlled counterexample. Do not market half strength
as an established fix or discard the fourth fixture.

This adds experimental evidence of nonlinear propagation from shared-LoRA
changes to policy outputs. It still does not explain causally the one net
LIBERO failure, nor prove that action drift is harmful in deployment.
The registered closed-loop pilot, NPU equivalence, and eventual independent
validation remain required. Current Stage 1 performance benefits are
unproven.

## Action postprocessing check

The deployed `unnormalize_libero_action_chunk` threshold was verified by
parsing actual remote source: gripper_threshold=0.5. Analysis of saved CPU
gate action arrays found no gripper-threshold crossings for fixtures 0,25,50.
For fixture 75, both half and full strengths changed the binary gripper
decision at chunk offset 4 (the fifth action), relative to baseline.

This is a concrete mechanism by which shared-representation changes can
alter a discrete control decision. It is not proof of a failure mechanism:
the observations are training-video images with zero robot states, and
no environment was rolled out for these fixtures.

After clipping the six continuous normalized channels, their maximum deltas
at half/full strength were respectively:
[0.00767472/0.00659233, 0.00609279/0.00592840,
0.01045822/0.00955659, 0.00661756/0.00672519].
Half strength did not reduce this maximum in the first three fixtures.
Thus a metric dominated by the seventh continuous output can misleadingly
suggest better action preservation even when continuous-channel changes
increase or binary decisions remain changed.

Reproduction: `.ckx_command_effect.sh`. Next causal work should compare
actual rollout command/trace divergences, especially gripper transition
timing, on the fixed paired cohort and then use controlled interventions.
Do not select only failed episodes or infer causality from these four
synthetic-state observations.

## Real rollout trace audit, 06:09

Using the previously fixed, outcome-independent 275-job pilot cohort, 201
baseline/related pairs currently have completed original results; 74 are
not yet paired. Each compressed trace was verified against its recorded
SHA256 before reading. All 201 initial-observation hashes match across
conditions. The action traces store simulator commands, not subsequent
observations, so same-time comparisons after trajectories diverge are
descriptive, not same-state causal comparisons.

| Paired outcome | n | First continuous command differs | First gripper differs | Any later gripper mismatch in common prefix |
|---|---:|---:|---:|---:|
| Both succeed | 167 | 167 | 0 | 78 |
| Both fail | 28 | 28 | 0 | 28 |
| Related rescues baseline failure | 3 | 3 | 0 | 2 |
| Related loses baseline success | 3 | 3 | 0 | 2 |

The median first-command maximum difference across the six continuous
channels is 0.003662109375 (simulator command units, not meters).
Related and baseline therefore diverge before any observation feedback
can differ. This directly establishes a change in actual initial commands
on matched real evaluation observations.

However, command divergence is also present in 167 paired successes;
one regression has no gripper mismatch in the common prefix, as does one
rescue. Therefore neither "any action change" nor "any gripper mismatch"
is sufficient to explain outcome changes. No single gripper-failure
mechanism is identified by these traces.

The available fixed cohort has equal rescue/regression counts (3/3).
Avoid interpreting this incomplete cohort as the whole benchmark.
Reproduce with `.ckx_trace_analysis.sh`; no new rollouts or resource
allocation were used. Next controlled interventions must separate
continuous-action changes from gripper decisions on identical observation
sequences or via preregistered closed-loop comparisons.

## 07:05 live evaluation

At 07:05:55, original evaluation had 13882 completed records, no error
records, and 16 live processes. Plus related had 3255 successes on 3950
paired jobs, versus 3248 for baseline (69 rescues, 62 regressions,
net +7 / +0.1772 percentage points). Plus irrelated1 had 783/1012 versus
782/1012 paired baseline (21 rescues,20 regressions). These partial effects
remain small and do not verify an improved method.

The NPU engineering-gate option is implemented locally, but original worker
plans remain unfinished on every card. No new accelerator job was submitted.
Continue CPU-side analysis/preparation and check actual capacity before
launching the separate intervention.

## Task-family uncertainty sensitivity, 07:54

Every one of the 4920 Plus matrix names matched exactly one original
Object/Spatial task-name prefix with an underscore boundary: 20 families,
173-292 variants per family, zero unmatched or ambiguous names.
This is an audited name-prefix grouping, not an upstream-provided causal
independence guarantee or a verified BDDL-semantic mapping.

A stratified family bootstrap (resample 10 families within each suite;
10000 resamples; seed 20261007; episode-weighted ratio in each resample)
on 4086 paired results estimated related-minus-baseline +0.1713 percentage
points, with a percentile 95% sensitivity interval of [-0.1885,+0.5306]
percentage points. Both negative and positive small effects remain
compatible with this exploratory analysis.

Do not present the interval as final confirmatory evidence: there are only
20 named families, original evaluation is incomplete, and intermediate
outcomes have repeatedly been inspected. Reproduction:
`.ckx_task_family.sh`. The raw success counts and full final paired cohort
remain the primary reporting basis; this analysis addresses dependence
among many variants rather than proving a treatment effect.

## Candidate C2 preparation

Prepared a separate output-space anchor candidate following the failed
monotonicity assumption for LoRA strength. It couples baseline/full-related
predictions at the same observation, blends continuous normalized channels
at 0.5 after clipping, and retains baseline's gripper channel.
The pure output operation passed two tests through the actual action
postprocessing boundary. Actual policy integration, RNG coupling and
closed-loop effect are unverified. This is not a validated remedy.
See `docs/stage1_strength_ablation_20261007/ACTION_ANCHOR_CANDIDATE.md`
for risks, approximate doubled inference cost, fixed pilot scope and
prospective screening criteria. No additional accelerator job was started.

## 10:28 update and candidate deployment

Original full evaluation: 14957 completed, 16 live processes, no error
records. Plus related: 3700/4488, compared with 3692/4488 paired baseline
(80 rescues and 72 regressions, +0.1783 percentage points). Plus irrelated1:
1226/1549 versus 1229/1549 baseline. These are partial, exploratory results.

C2 is integrated into the separate runner; twelve local tests passed.
The candidate package and frozen 275-job manifest passed server-side
selection validation. This does not verify real model/NPU callback execution.
At 10:28 every card still had pending original worker plans; no extra NPU
gate or pilot was started. Next executable step when capacity is available:
run the deployed NPU gate in a new output directory, verify the paired
callback on the actual policy, then execute the fixed pilot with all
results, failures and resource costs recorded.

## 11:33 verified evaluation wait

Original evaluation had 15222 completed records, 16 live evaluation
processes and no error records. Plus related was 3787/4599 versus
3781/4599 for the matched baseline: 83 rescues,77 regressions, net +6
(+0.13046 percentage points). Plus irrelated1 was 1362/1703 versus
1365/1703 baseline. Original LIBERO results remain unchanged.

Each original worker was still processing an incomplete plan; no completed
card allocation for the extra gate was available. No candidate experiment
was restarted or added. The latest fluctuation from +8 to +6 as task
coverage grows reinforces the need for the full paired comparison, not
selection of a favorable intermediate snapshot.

## C2 CPU callback gate complete, 16:29

The actual-checkpoint action-anchor callback completed all four fixtures
with exact output-reference equality, preserved baseline gripper
decisions, unchanged adapter tensors and process exit 0.
This advances C2 from array-only correctness to controlled real-policy CPU
engineering validation. It remains explicitly unverified for NPU execution
and task-success benefit. The observation/state restrictions of the
fixtures are unchanged and all results are retained.

## Full Plus paired-record audit, 16:50

All 9840 baseline/related records exactly cover the frozen matrix's 4920
pairs: no missing or duplicate jobs, all completed with boolean success.
Every expected job field matches the matrix. Recorded protocol, matrix,
checkpoint, runtime-config, source-code, benchmark and renderer identities
are internally consistent and match across conditions, except the intended
adapter identity. All paired initial-observation hashes are equal.
This validates recorded comparison integrity; it is not a fresh independent
re-execution of the evaluator or a rehash of every live model parameter.

| Perturbation | n | Baseline successes | Related successes | Rescues | Regressions |
|---|---:|---:|---:|---:|---:|
| Background Textures | 506 | 505 | 504 | 1 | 2 |
| Camera Viewpoints | 772 | 531 | 539 | 31 | 23 |
| Language Instructions | 744 | 692 | 689 | 4 | 7 |
| Light Conditions | 589 | 587 | 587 | 2 | 2 |
| Objects Layout | 788 | 720 | 720 | 8 | 8 |
| Robot Initial States | 748 | 470 | 471 | 17 | 16 |
| Sensor Noise | 773 | 570 | 570 | 23 | 23 |

The net +5 consists of camera +8, language -3, background -1,
initial-state +1 and zero net change elsewhere. This is descriptive
heterogeneity, not a demonstrated camera-specific benefit. In particular
sensor noise has 23 rescues and 23 regressions: equal aggregate rates can
mask different trajectories. Difficulty-level net changes are +3,-7,+13,0,-4
for levels 1-5, with no simple monotonic difficulty explanation.

Reproduce with `.ckx_full_pair_audit.sh`. Keep all categories in final
reporting and do not tune a method on only the favorable camera subgroup.
