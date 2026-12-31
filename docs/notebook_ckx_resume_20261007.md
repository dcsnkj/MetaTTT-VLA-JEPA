# Evaluation Resume

Verified at 2026-10-07 00:31 Asia/Shanghai.

- User authorized continuing the existing experiment on the restored eight-card instance.
- Target: notebook-ckx, ID `9b6ac857-0247-48be-930e-e02a99378e2c`.
- Do not confuse it with the stopped single-card instance with the same name.
- Eight Ascend910B3 devices verified. NPU tensor operation passed.
- SFS: `a7e9c91c-bd38-11f1-a23f-fa16445a2e80`, mounted at `/home/ma-user/work`.
- Personal root: `/home/ma-user/work/<USER>`.
- Code: `/home/ma-user/work/<USER>/code/metattt_context_v6_20261005`.
- Results: `/home/ma-user/work/<USER>/outputs/ctx6_full`.
- Original `tools/eval_worker.sh` and `full/plan_00.tsv` through `plan_15.tsv` retained.
- All workers use the existing `--resume` identity checks and skip completed results.
- Old logs preserved under `ctx6_full/resume_notebook_ckx_20261007`.
- tmux binary: `/home/ma-user/work/<USER>/tools/tmux-env/bin/tmux`.
- Sessions: `ctx6w00` through `ctx6w15`, card index = worker index modulo 8.
- Workers 0 and 8 started at 00:13:57; other 14 started at 00:30:39.
- At 00:31:05, 16 evaluation processes were present; newly started workers were initializing.
- Two initial workers produced 11 new completed results; related shard 4 completed and worker 8 advanced to irrelated1 shard 0.
- Snapshot: 11,539 completed results; no error records in result scan.
- LIBERO: 1,000 completed per condition (4,000 total).
- LIBERO-Plus: no_ttt 4,833; related 2,703; irrelated1 3; irrelated2 0.
- Planned total: 23,680. Snapshot is partial, not a completed evaluation report.
- Connection credentials remain only in `E:\VS Code\link\ROBOTTT_MODELARTS_CONNECTION.md`.
- No recurring monitor configured. Recheck actual processes and outputs before any further launch.
