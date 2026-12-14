# Checkpoint-triggered evaluation

Use this design for new runs. The smoke branch implements environment preparation,
exact checkpoint staging, report checks, standalone submission receipts and
one reconciliation pass. The project campaign planner, site timer and
cross-backend operator command below are proposed interfaces, not deployed commands.

```text
train segment N --> durable numbered checkpoint --> segment N+1 resumes
                               |
                 selected milestone + verifier env ready
                               v
                 CPU verifies and stages exact bytes
                               |
                  staged SHA + panel env ready
                               v
                 panel tasks --> published reports
                                      |
        saved control + matched protocol + report bytes --> CPU verification
```

Each arrow describes an input. A segment may also require its predecessor to
release the writer lease before resuming. No training task takes an eval
output as input. A prepared environment may serve multiple runs. Preparing a
panel environment need not delay training. Check space and retention at plan
time: preserve numbered milestone files until staging succeeds, even if Slurm
delays the CPU verifier. Use one checkpoint writer per store.

Koochak main already owns publication retry and orphan quarantine in
[`storage/checkpoint.py`](../koochak/storage/checkpoint.py) (commit
`808094e2`). Kaveh draft PR #57 tests that pin. Neither the eval planner nor
a scheduler recovery task should write training manifests. The old Kaveh
launcher at `1276fd88:scripts/submit_hero_evals.py` instead ran a polling CPU
job per milestone. The standalone recovery at
`7f7b8111:scripts/recover_hero2_100k.py` is incident evidence only.

## Run plan

Start with the existing project's `PreparedRun` for each segment and panel.
Keep the backend and resources in the existing launch profile. Add one eval
spec to the resolved run plan. For example (proposed):

```yaml
milestones: [15000, 30000, 60000, 100000, 150000, 200000, 250000, 300000]
checkpoint_dir: /shared/runs/example/checkpoints
protocol: {file: matched-v1.json, sha256: <digest>}
saved_control: {file: control/report.json, sha256: <digest>}
panels: [frozen-holo, designability]
```

The protocol pins case IDs and hashes, seeds, sampling and scoring parameters,
model/tool releases, panel counts and the saved control. A panel registry in
the application supplies each worker, its resource request, locked script and
expected reports. The control is a checked input with no producer task. A
changed protocol, script lock or panel input produces a new plan identity.
Each attempt has a new output directory; never replace a successful output.

## Ownership and persisted records

| Owner | Durable record | Use |
|---|---|---|
| Koochak training | Numbered weights and ready sidecar; cursor inside the checkpoint | The writer retries publication. On resume Koochak verifies the cursor and bytes and handles an orphan through its existing checkpoint path. A monitor never writes a missing sidecar on the writer's behalf. |
| Environment preparation | Script, adjacent uv lock, host ABI/toolchain release, prepared interpreter and ready receipt | Pin Python, native wheel SHA and project source. Prepare on CPU. Require the stage's receipt before requesting its worker; run without dependency installation. |
| Campaign planner | Immutable plan and task IDs under the run root | Pin the expected milestones, panel graph, control, protocol, stage environments, outputs and backend once. |
| Scheduler adapter | Per-attempt manifest, request identity, intent, backend ID and terminal evidence | Submit or reattach the same attempt. A timeout means acceptance is unknown. Retain history across restarts. |
| CPU checkpoint verifier | Read-only staged file and ready receipt | Hash source while copying, check size and SHA against the numbered publication, then independently hash the staged file. Publish the receipt last. Use a trusted release directory. |
| Eval and CPU report verifier | Report plus Koochak declared-output manifest; separately recorded verified digest | Validate every expected report's actual bytes, checkpoint SHA and protocol SHA. Validate expected panels, counts and saved-control digest before declaring the milestone complete. |

## Backend choice

Prefer `PreparedWorkflow` and `submit_scruffy_workflow` inside a healthy
Scruffy allocation. Register the graph once. For a CPU verifier use
`needs=()` and `wait_for=[{"kind":"artifact","task_id":producer,"artifact_id":"checkpoint/step000100000.pt"}]`.
Bind the producing task to the segment responsible for that milestone. If a
replacement segment publishes it, reconcile the exact original plan edge;
an artifact from an unrelated run cannot release it. For fan-out, the CPU
verifier publishes a separate declared staging receipt after its checked
copy, so panels can use normal success edges or that exact artifact. Scruffy
does not reserve a blocked task's CPU or GPU. If a checkpoint notice is lost,
check the exact sidecar and producer identity before re-emitting the same
event ID. Never construct a publication from a bare weights file.

For standalone Slurm, keep one durable, restartable submit-side reconciler
for all active runs, outside compute allocations. A desktop process that
sleeps when the laptop closes is not a production scheduler. Use an approved
service host or existing site timer; do not install a daemon on a login node.
Call it on publication notifications where available and every five minutes
with jitter as a fallback. The timer bounds delay when a notice is lost.
Port the same plan, exact IDs and worker commands. Do not pre-submit a job
that waits for a future file. Do not move a queued Scruffy plan to Slurm.

The branch supplies `koochak.jobs.reconcile.reconcile_once(workflow, client=...,
ledger=..., resources=..., artifact_blocker=..., runtime_blocker=...)`.
Pass the existing `PreparedWorkflow`, one Slurm resource request per task,
and two async checks. For checkpoints the artifact check maps the exact
producer/task ID to the plan's source and uses `standalone.checkpoint_gate`.
The runtime check reads the task's environment receipt. Each check returns
the reason for waiting, returns None when ready, or raises on invalid inputs.
Use `admit=False` to query without submitting. Supply `metric_files` keyed
by task ID to include the latest complete JSONL record within an 8 KiB tail.
The JSON result includes each job ID, elapsed time, reason, log paths and
manifest SHA. The caller owns the durable timer and explicit retry policy;
this function cannot restart a terminal attempt. A scheduler success does
not certify matched results: run `storage.matched.audit_milestone` on the
declared reports before reporting completion. Each `MatchedReport` pins its
own protocol and saved control file. The JSON report's `saved_control_sha256`
identifies those saved report bytes, separately from any control checkpoint
digest. For an older report format, use its schema-aware verifier; do not
rename a checkpoint digest to satisfy this check.

On each pass:

1. Inspect unresolved *named* milestone and stage receipts, in bounded batches.
   Ignore rolling aliases. A later training cursor is a reason to alert on a
   missing receipt, never evidence for a digest. A path/step mismatch, changed
   SHA, malformed record or read error blocks that branch with a reason.
2. Reattach outstanding scheduler IDs; reconcile missing acknowledgements by
   exact deterministic job name in live jobs and accounting. An empty result
   during an accounting delay does not authorize another submission.
   Escalate an expired ambiguous intent for operator resolution. A confirmed
   terminal failure may get a *new* attempt after its retry policy allows it.
3. Admit each ready stage once from its exact inputs and prepared runtime.
   Failed panel A cannot replay healthy panel B or the saved control.
   Retry only transient causes, with backoff and an attempt cap; bad hashes or
   a changed protocol need review. On restart revalidate receipts before
   accepting them. End reconciliation once all required stages are terminal.

## Run view

Project one row per run, milestone, panel and attempt from receipts and backend
state. Store or return JSON with the training cursor, last publication, task
state, reason, next action, environment/manifest SHA, scheduler ID, queue
delay, runtime, verified output SHA, metrics tail and log URI. Use cursors or
byte offsets for logs/metrics and query only the run's known job IDs. Report
the observation time and last successful read if the backend is unavailable.
Scruffy already exposes job explanations; standalone can join exact receipts
to Slurm accounting. Neither needs to scrape a dashboard.

| Example | Operator state |
|---|---|
| 70k weights exist; no ready manifest | Waiting for publication; alert if training passed 70k. Zero eval jobs. |
| 100k published; training still running | Ready for CPU verification; no segment-exit edge. |
| Hash or protocol differs | Failed integrity check; panel blocked, training unaffected. |
| Verified checkpoint; Slurm has accepted eval | Queued for GPU; show actual pending reason, age and job ID. |
| One of several matched reports verifies | Partial, with verified/expected counts and the missing or failed panel. |
| Required report set and saved control verify | Complete, with independently computed report digests. |

## Release gates

Exercise a missing 70k receipt, a valid 100k publication with an unfinished
producer, a lost notification, a lost submission acknowledgement, delayed
accounting, duplicate reconcile processes, restart between copy and receipt,
and one failed panel among healthy siblings. Count submissions and assert no
edge back to training. Flip a checkpoint byte, report byte, protocol SHA and
control hash separately; none may release a dependent or report completion.

Qualify native stage environments before changing project defaults: build
wheels on CPU, pin hashes and ABI, sync into a clean environment, and test
the required kernels and train/resume/sample on the target GPU. Qualify each
distinct panel and CPU scorer, including a multi-node resume gate before
using the RDMA recipe. Keep old runs on their original pins. Promote reviewed
Koochak main first, then update the application submodule after the gates pass.
