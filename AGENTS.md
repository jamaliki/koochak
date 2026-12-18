# Koochak – Agent Notes and Design Updates

This doc tracks incremental design decisions and changes from the initial design_doc.md as we implement the stack. New contributors: please read README.md first to get oriented, then come back here for active notes and TODOs. Always update README.md and this TODO list whenever behavior, layout, or usage changes.

## Important things to keep in mind

- Prepare uv script environments on CPU before submission. Keep their release
  roots separate by platform and toolchain. The checkpoint verifier reads an
  exact publication and never waits for training to exit.
- Keep the source SHA in the eval plan after staging. Match each report to
  its own protocol and the saved control before marking it complete.

- Execution profile package defaults use a factory so Python 3.11 can import
  the dataclass. Keep this covered by the profile tests.
- Periodic and terminal DDP checkpoints gather every rank's RNG state. Gathering
  failures must stop publication. Restore Python, NumPy and Torch state on resume.
- `on_checkpoint_all_ranks` runs between barriers after synchronous publication.
  It keeps an EMA on every rank, rejects async publication and propagates errors.
- `intervals_use_completed_steps` aligns eval and checkpoint intervals with the
  completed-update cursor; it avoids a periodic/terminal filename conflict on resume.
  W&B must use the same cadence when committing training and validation metrics.
- Keep submission imports free of Torch. Evacuation imports the distributed
  runtime only when the controller reconciles a request.
- Keep local evacuation requests set until every rank agrees. A signal received
  during a reduction must survive for the next reduction; never stop one rank
  before that agreement. Test this race with a signal inside an NCCL reduction.
- Every evacuating rank crosses a final barrier after `on_train_end` and only
  then exits 75. Scruffy's `srun --kill-on-bad-exit=1` tears the step down at
  the first nonzero exit, which would otherwise cut rank 0's report short.
  That kill sends SIGTERM to the other nodes' runners, and srun reports a
  signalled task ahead of any exit code. After the workload evacuates, the
  runner's relay answers SIGTERM with exit 75.

- The philosophy is *functions first*
- Do not catch exceptions unless necessary, fail *fast and loud* if an unexpected error occurs. If we are expected to have some errors, those should be caught explicitly and not silently.

## Implemented so far

- All-rank update observation
  - `on_update_end(log, ctx)` runs after optimizer, EMA and scheduler updates,
    before the existing `on_log` then `on_step_end` sequence. Logging updates
    share their log dictionary, so added metrics reach the same update's log.
  - Step contexts expose current optimizer and EMA handles without copying
    state. EMA remains `None` on ranks that do not own a shadow. The event
    adds no collective, barrier, shadow allocation or implicit device sync.
  - Keep observation costs outside the existing `step_time_s` semantics;
    throughput gates must include their wall time. Hook failures retain the
    normal opt-in `_koochak_fail_closed` behavior.
  - CPU tests cover ordering, same-update additions, live fresh/resumed EMA,
    error handling, and all-rank Gloo invocation.

- Collector freeze after warm-up
  - After each process's second update, and after any later update in which
    Dynamo compiled, the loop collects and freezes the cyclic collector
    (`koochak/utils/collector.py`). Rank-local full collections of about 1 s
    otherwise stall every DDP rank. Nothing unfreezes; CPython 3.12 starts with
    objects already frozen, so the loop cannot tell which ones it froze.
  - CPU tests cover the freeze order, refreezing after a compile and the real
    collector.

- Background GPU health monitoring
  - The trainer elects one leader per node at startup and resolves physical GPU
    UUIDs on the main thread. One CPU-only thread queries all assigned GPUs
    every 30 seconds and preserves the existing health thresholds and logs.
  - Health-stop and evacuation flags share the existing per-update reduction.
    Healthy updates add no collective or synchronous GPU query. Query failures,
    dead or stale monitors and failed teardown stop training after an agreed
    completed update; all ranks gather RNG before the full emergency checkpoint.
  - Emergency health checkpoints skip all-rank sampling hooks. Cleanup kills
    and reaps an active query and joins the monitor before completion hooks.
  - CPU tests cover UUID mapping, malformed readings, query cancellation and
    Gloo hardware/query/stale faults with matching update cursors and RNG state.

- EMA device placement
  - `offload_to_cpu=False` keeps shadows on each parameter's device without CPU
    staging buffers. CPU offload retains its async CUDA snapshot path.
  - Restore waits for pending offload work and copies checkpoint tensors to each
    shadow's destination device. CPU and CUDA tests cover updates, resume, eval
    swaps, and frozen-parameter exclusion.

- Core loop
  - `koochak/loop.py` implements the function-first `training_loop(...)` with AMP, grad accumulation, grad clipping, auto DDP bootstrap/wrapping, eval hooks, EMA (single + dual) tracking, and deterministic checkpointing. The loop atomically saves its terminal in-memory state before completion hooks and returns the same resume-ready checkpoint dict.
  - Loop uses small, focused helpers for precision, config, device, RNG state (including per-rank gather/restore), sharding, and hooks dispatch, and emits a rank-0 parameter-count banner. Clipping and the optional nonfinite-gradient check reject invalid entries before the optimizer step.

- Hooks
  - `koochak/core/hooks.py` provides `merge`, `add`, and `emit` utilities.
  - Rank-0 gating: provided through helpers (see below) and applied to built-in hooks so logging is emitted once in DDP.

- Precision
  - `koochak/core/precision.py` exposes `autocast_context(mode, device)` and `Scaler(mode)` (no-op except for fp16).

- Distributed
  - `koochak/core/dist.py` adds `init_process_group`, `barrier`, `rank`, `world_size`, and `rank0` helpers.
- `koochak/data/sharding.py` provides `shard_dataset(..., mode=...)`, `shard_iterable_dataset`, and `shard_map_dataset` for explicit DDP sharding.
  - The loop shards the dataset when `config.ddp=True`, and places `barrier()` calls around checkpointing. Only rank 0 writes checkpoints.

- Storage
  - `koochak/storage/checkpoint.py` – checkpoints published through a `Store`
    (`checkpoint_store(location)` for a directory or `scheme://` URI,
    `publish`: create-only checkpoint, then its ready manifest; verify a quarantine
    copy before replacing weights with no manifest; prune only published pairs),
    optional `BackgroundPublisher` (one publication in
    flight), load, `resolve_auto_resume`, `latest`, `best`. Directory stores
    keep a `latest.pt` symlink; write-once stores get none. Resume raises I/O
    errors other than a missing file instead of rolling back.
    `KOOCHAK_CHECKPOINT_PERMISSION_SETTLE_SECONDS` sets a minimum retry window
    for local checkpoint locations in a job profile.
  - `train.checkpoint_dir` (default `out_dir`) separates checkpoints from logs;
    `train.checkpoint_async` publishes periodic checkpoints in the background
    and fires `on_checkpoint` after the manifest commits.
  - `koochak/storage/store.py` – write-once `Store` protocol (`get`/`open`/
    create-only `put`/`stat`/`list`/`delete`/`local_path`), `LocalStore`
    (`publish="link"|"exclusive"`, optional fsync and read-back settling;
    `read_settle_seconds` reads also wait out a mount's dropped connection;
    `permission_settle_seconds` opts a store into retrying `EACCES` on
    `open`/`get`/`stat`/`delete` and `put` setup before consuming input, off
    by default; do not replay writes or commits; `list` raises
    any error but a missing directory, after those windows), and
    `open_store`/`register_store` with `koochak.stores` entry points for
    private backends. Checkpoints are published through it (phase 5 of
    `specs/storage-abstraction.md`, without parts or replication yet).
  - `koochak/storage/stores_file.py` – named schemes from a private YAML
    stores file (`$KOOCHAK_STORES` or `~/.config/koochak/stores.yaml`): roots,
    publish modes, profiles. Replaces the need for private Python plugins;
    never commit a real stores file (only `examples/storage/stores.example.yaml`).
  - `StoreProfile` (in `store.py`) records measured store performance;
    `profile_of` and `min_object_bytes` feed defaults to layers above.
  - `koochak/storage/transfer.py` – `copy_objects`: the single path for moving
    bytes between stores (parallel items, range-parallel reads, in-flight
    SHA256 checks, resume by skipping complete targets, fail-fast).
  - `koochak/storage/probe.py` – `python -m koochak.storage.probe` reports
    POSIX semantics, recommended `LocalStore` settings and `StoreProfile`,
    latency, cold/cached/range-parallel throughput, and optional checkpoint
    and multi-process dataset phases.

- Datasets
  - `koochak/data/shards.py` – `ShardWriter` (commit-last index), strict shard
    indexes, deterministic WebDataset-layout `TAR` format, and pure
    `plan_shards`/`assign_shards` that deal whole shards to every data-loading
    worker before reading.

- Logging
  - `koochak/logging/stdout.py` – compact TSV stdout logger + `make_stdout_hooks()`.
  - `koochak/logging/wandb_logger.py` – lazy-import W&B hooks, logs metrics and artifacts, tracks `best/*` summaries.
  - `koochak/logging/events.py` – bounded, rank-0 lifecycle/progress events plus
    an optional Scruffy adapter that validates its client at hook construction.
    Numbered checkpoints publish strict,
    deterministic artifact evidence after their ready manifest exists; full
    config objects and checkpoint contents never enter coordination events.
    Scruffy checkpoint acknowledgement is opt-in and synchronous only for
    strict artifact events; configured rejection/conflict fails closed, while
    an unresolved timeout is reconciled without republishing and becomes a
    checkpoint-safe retryable result after the numbered checkpoint is durable.
    The default telemetry path remains asynchronous and non-fatal.
  - Stdout and W&B record resolved config at `on_train_start`; CSV/JSONL remain metric logs.

- Jobs
  - `koochak/jobs` compiles strict environment YAML and resolved training config into an immutable launch manifest.
  - One isolated runner verifies the environment and uses exact Python argv for both Pazuzu and Scruffy. Thin adapters retain each backend's native resource model.
  - Pazuzu staging reads `CommandResult.exit_code`; failed staging prevents Slurm submission. Tests use the client's result fields, not subprocess fields.
  - Agent-authored experiment submission must live in a committed Python script using `prepare_run`, then `submit_pazuzu` or `submit_scruffy`. Do not assemble SSH, `sbatch`, or scheduler CLI submissions in tool calls.
  - `submit_scruffy(..., wait_for=[...])` declares intermediate artifact gates.
    Use the numbered checkpoint artifact ID and never `latest.pt`.
  - `prepare_run(..., preemptible=True | Preemptible(...))` is the only way to
    make a run evacuable: it enables `train.evacuation_enabled` and
    `train.resume: auto`, records the Scruffy recovery policy in the manifest,
    and `submit_scruffy`/`PreparedTask` derive `recovery` from it. Do not
    hand-write a recovery policy that retries `evacuated`.
  - The runner never signals its workload. For a preemptible run it sets
    `$KOOCHAK_EVACUATION_DIR` to a private directory and turns SIGUSR1 into
    `<dir>/requested`, which every rank (`torchrun` ranks included) reads when
    it reconciles stop requests. Each rank creates `<dir>/evacuated` after the
    final barrier and exits 75. The runner reports 75 whenever that marker
    exists, because `torchrun` exits 1. It sends SIGTERM to a leader still
    running 10 s later and SIGKILL 30 s after that. A runner sent SIGTERM after
    its workload evacuated exits 75. Ranks that are restarted after the marker
    exists exit 75 before training. Other runs ignore the signal and never see
    the variable.
  - Profiles contain no secret values. They name required secrets, inherit only Koochak's fixed runtime identity, and cannot override it. All ordinary values, including compiler and NCCL settings, belong under `environment.set`.

- Optim
  - `koochak/optim/build.py` – tiny builders for optimizers (AdamW/Adam/SGD) and schedulers (cosine, step, plateau). Added cosine-with-warmup (`cosine_warmup`).
  - `koochak/optim/grad_clip.py` clips the joint L2 norm. It retains foreach operations for normal gradients, uses scaled reductions after norm overflow, and logs the norm, coefficient, and fallback use without making full-sized FP64 copies.

- Example
  - `examples/mnist/` – YAML-driven MNIST trainer (`config.yaml`, `main.py`). Minimal CLI (`--config` only). Uses stdout hooks by default; optional W&B via YAML.

## Deviations or clarifications

- Hook gating: The loop gates some events by rank 0; we also add rank-0 gating utilities and apply them inside built-in hooks so user code can safely emit hooks from any rank if desired.
- Storage helpers now live in `storage.atomic`, `storage.pruning`, `storage.fs`, and `storage.naming`; checkpoint orchestrates them for atomic writes and pruning.
- The loop auto-initializes a process group (when unset) and wraps models in DDP when `config.ddp=True`; set `config.find_unused_parameters` to forward the DDP flag.

## Next up

- Refine stdout formatting to surface optional smoothed stats and throughput.
- Extract remaining storage helpers (artifact naming, etc.) if further splitting proves useful.
- Ship the thin `cli/train.py` wrapper once schema/entry helpers stabilize.
- Broaden unit test coverage (resume determinism, scheduler-on-eval policy, grad-accum equivalence).

## TODO (keep this list up-to-date)

This list guides ongoing work. All contributors (agents and humans) should update it as tasks are added/completed.

- Add all-rank `on_update_end` metrics with current optimizer/EMA context [DONE]
- Split storage helpers into `storage.atomic`, `storage.pruning`, and `storage.fs` [DONE]
- Add `utils/timeit.py` scoped timers [DONE]
- Rank-0 gating helper and apply to built-in hooks [DONE]
- CSV and JSONL loggers [DONE]
- Wire CSV/JSONL logging via YAML and attach hooks in example [DONE]
- Stats utils: SmoothedMeter, Throughput, EMA [DONE]
  - Resident FP32/FP64 EMA groups updates by device and dtype, using separate foreach multiply and add operations. Reduced-precision shadows keep per-tensor rounding; checkpoint fields and asynchronous CPU offload stay unchanged.
- Config system overhaul (OmegaConf structured defaults + section-based loader) [DONE]
- Refine stdout formatting to optionally include smoothed stats [TODO]
- Extract remaining storage helpers (e.g., artifact naming) if needed [TODO]
- Add `data/take.py` helper or extend iterable utils with `take(n)` [DONE]
- DDP checkpoint compatibility [DONE]
  - Loop saves underlying module weights when present, gathers per-rank RNG, and `checkpoint.match_state_dict_to_model` adapts prefixes for resume across DDP/non-DDP. README documents the flow.
- DDP convenience: example torchrun entry that calls `dist.init_process_group` [DONE]
- DDP dataset sharding helpers + config toggles + warnings [DONE]
- Optional: cli/train.py thin wrapper around `training_loop` [TODO]
  - Purpose: Generic CLI to run training from YAML without custom scripts.
  - Inputs: YAML pointing to Python callables (module:function) for `model_fn`, `dataset_fn` or `dataloader_fn`, `step_fn`, optional `eval_fn`. Also uses `train`/`optim`/`logging`/`wandb` sections.
  - Behavior: Imports callables, builds model/optim/scheduler/datasets, attaches hooks (stdout/CSV/JSONL/W&B), handles resume via latest checkpoint, supports DDP (auto `init_process_group` + sharding), then calls `training_loop`.
  - Value: Consistent UX; reduces boilerplate; easier automation.
- Tests: unit tests for precision helpers, checkpoint round-trip, sharding helpers [TODO]
- Reproducible jobs API [DONE]
  - Strict, site-neutral environment profiles with no ambient inheritance or private cluster policy.
  - Content-addressed manifests and resolved configs are staged atomically and cannot be clobbered by another agent.
  - The runner checks interpreters, files, packages, CUDA, the C compiler, and Torch compilation before user code.
  - Python-only Pazuzu and Scruffy adapters replace the raw SSH backend.
  - Tests cover validation, digesting, tamper detection, environment ownership, preflight records, adapters, and private-string scanning.
- Phase 4 workflow foundations [DONE]
  - Immutable `PreparedTask`/`PreparedWorkflow` models and all-or-none `submit_scruffy_workflow` staging.
  - Immutable file/directory ready manifests with deterministic file ordering, byte size, SHA256, provenance, and counts.
  - Declared output validation/publication in a managed child process group; SIGUSR1 is never sent to the parent allocation, surviving descendants fail closed, and partial event retries use deterministic IDs.
  - Standalone declared outputs require valid ready manifests, but no Scruffy client or events. The runner validates all outputs twice; partial Scruffy identity fails, and complete identity retains required event publication.
  - Shared-storage race checks use no-follow descriptors and no-overwrite links but assume cooperative same-user writers; use isolation for hostile same-UID workloads.
  - Stable reads re-read only when a publisher releases its staging hard link mid-read (link count drops, ctime moves, size/mtime/mode unchanged); every other change fails closed.
  - Final-pin gate: after Scruffy stabilizes, update the optional dependency to its reviewed commit and rerun both repositories' full suites before release or deployment.
  - `storage.checkpoint.resolve_auto_resume()` returns the validated loaded payload alongside its path so callers can construct datasets from `next_step` before entering `training_loop`; preloaded selection retains `auto_resume_selected` and artifact republishing.

Note: Keep this TODO section synchronized with the codebase state and design decisions. Prefer the authoritative "Open TODOs" section at the end.

Updates:
- DDP checkpoint compatibility implemented: loop saves `model.module.state_dict()` when present; added helpers `match_state_dict_to_model`, `strip_module_prefix`, `add_module_prefix` and README instructions for resuming across DDP/non-DDP.
- RNG restore on resume implemented: loop restores RNG from checkpoint (`utils.seed.set_rng_state`), tests added.
- Dual power-EMA tracking restored: `train.ema.dual.enabled` now builds two power-profile EMA trackers, updates/restores them with the loop, and saves them under `checkpoint["ema_dual"]`. `ema_posthoc.reconstruct_power_ema_state_dict(...)` combines dual EMA states from multiple saved checkpoints for EDM2-style post-hoc tuning.
- Post-hoc power EMA fits enforce unit coefficient sum. Same-checkpoint fits reject targets outside the tracked pair, and snapshot banks reject tighter targets unless the caller opts in. Banks always reject steps after the latest EMA update.

New design TODOs

- Config system overhaul (OmegaConf structured defaults + section-based loader + schema-based unknown-key summary) [DONE]
  - New `koochak/config.py` with dataclasses, `load_config`, `summarize`, and `get_section`.
  - Legacy usage-tracking/unused-key detection retired in favor of schema-based unknown-key checks.


CLI enhancements (design TODOs)

- Expand CLI to accept simple kwargs [DESIGN TODO]
  - Goal: Allow passing positional/keyword args to entry callables via YAML without writing custom glue code.
  - YAML shape (examples):
    entry:
      model: your_pkg.model_defs:make_model
      model_args: [256, 10]                # optional positional args
      model_kwargs: {dropout: 0.1}         # optional keyword args
      dataset: your_pkg.data:train_dataset
      dataset_kwargs: {data_dir: ./data, batch_size: ${data.batch_size}}
      step: your_pkg.train:step_fn         # signature remains (model, batch, ctx)
      eval_dataset: your_pkg.data:val_dataset
      eval_dataset_kwargs: {data_dir: ./data, batch_size: ${data.batch_size}}
      eval_fn: your_pkg.train:eval_fn
  - Implementation notes:
    1) Use OmegaConf interpolation (already integrated) for `${section.key}` resolution.
    2) In koochak.cli.train, when constructing objects, retrieve *_args (list) and *_kwargs (dict) if present and pass them to the callable.
    3) Keep types as provided by YAML; OmegaConf preserves original types on resolve.
    4) Strict config still applies: extend schema to include entry.model_args, entry.model_kwargs, etc.

- Tiny helpers for safe importing [DESIGN TODO]
  - Purpose: Centralize import-from-string with robust errors and validation; reduce boilerplate and improve UX in CLI and examples.
  - Module: koochak/utils/imports.py (or entry.py)
  - API:
    - import_object(path: str, *, expect_callable: bool | None = None, expect_type: type | tuple[type, ...] | None = None) -> Any
      - Supports both "module:object" and "module.object" notations.
      - On ImportError/AttributeError, raise a ValueError with a friendly message showing the path, attempted module, and available attributes. Optionally suggest close matches via difflib.get_close_matches.
      - If expect_callable is True, verify callable(obj); if expect_type provided, isinstance check with a clear error.
    - call_with(obj, *args, **kwargs): wraps calling with a short context on exception (e.g., "error while calling entry.model(...)")
  - Optional niceties:
    - Signature introspection (inspect.signature) to warn when unexpected kwargs are provided.
    - A tiny dotted-path resolver util used by CLI to implement ${...} interpolation.
  - Tests: cover good/bad import strings, callable/type validation, and helpful error messages.

---

Status Update — 2025-08-31

Done recently
- Core loop tightened and modularized; DDP wrapping + sharding + checkpoint barriers.
- Storage split into `atomic`, `fs`, `pruning`; checkpoint uses atomic writes and pruning; latest/best helpers.
- Logging: stdout TSV + CSV + JSONL; W&B hooks; rank0 gating applied in hooks.
- Precision helpers (autocast + scaler), stats (SmoothedMeter/Throughput/EMA), and timeit utility.
- DDP-safe checkpoints: save underlying module weights; helpers to adapt state_dict keys; README guidance.
- RNG management: global seeding; rank-aware worker seeding; per‑rank RNG save/restore on resume.
- Data: `cycle`, `take`, and `shard_dataset`.
- Config system overhaul: structured defaults + section-based loader + schema-based unknown-key summary.
- Config: adopted OmegaConf for YAML loading and interpolation/resolution.
- Examples: MNIST (YAML-only); DDP launcher (`examples/mnist/ddp_main.py`).
- Generic CLI: `python -m koochak.cli.train --config ...` with strict validation and standard hooks.
- Generic CLI automatically attaches Scruffy workload-event hooks when both `SCRUFFY_ROOT` and `SCRUFFY_JOB_ID` identify a managed worker; hook construction validates the client before training starts.
- Safe evacuation is opt-in through `train.evacuation_enabled` or the `training_loop(..., evacuation=...)` API. `SIGUSR1` only sets an in-memory flag; after a completed optimizer update, DDP ranks reconcile the request, durably publish a numbered terminal checkpoint, cross the terminal barrier, publish its event, finish hooks, and exit with reserved code 75.
- `resume: auto` (the generic CLI default) selects only the highest numbered checkpoint with a valid ready manifest, exact path/size/SHA256, and valid resume cursor; `latest.pt` is never resume evidence.
- CUDA OOM recovery is opt-in through `train.oom_recovery` (`koochak/oom.py`). Only `torch.cuda.OutOfMemoryError` during micro-batch fetch, `step_fn`, or backward is handled, since no state has mutated yet. The step is skipped, never retried: it makes no update, drains its remaining micro-batches, and advances the scheduler. Every handled step is first recorded create-only as `oom/step<N>-rank<R>.json` in the checkpoint store; rank 0 broadcasts recorded steps at startup and all ranks skip them. A single process skips in place and, on the `max_consecutive`-th OOM in a row (or any fetch OOM), checkpoints and exits with reserved code 77. Under DDP, peers are blocked in collectives, so the failing rank records and exits 77 without a checkpoint and relies on resubmit plus `resume: auto`. One more consecutive OOM (counted across restarts) or exceeding `max_skipped_steps` re-raises the original error. Memory is released only after the `except` block exits, because the traceback pins the failed step's activations. Synchronous periodic checkpoints end with a barrier: on CUDA a peer's host runs ahead into the next step, and when it exits there the launcher kills rank 0 mid-publication (seen on H100s). `torchrun` exits 1, not 77, after a worker's OOM exit; `--max-restarts` restarts inside the allocation. `dist.init_process_group` prefixes torchrun's agent store with the restart attempt, because torchrun reuses one unprefixed store across restarts (torch 2.11 and 2.15), and a restarted rank otherwise reads the dead attempt's NCCL ID.
- When auto-resume selects a checkpoint, the typed checkpoint artifact event is retried once through the configured event hook so transient Scruffy journal loss can heal without making ordinary progress telemetry fatal. Restartable W&B jobs must provide a stable `name` or `id` and set `resume: allow`; this is enforced only on attempts that actually resume.
- Tests: sharding, precision, checkpoint prefix adapt, checkpoint prune/save, checkpoint round‑trip, config validation, RNG restore.
- Tests: opt-in SIGUSR1 evacuation, terminal checkpoint publication ordering, strict numbered-checkpoint validation, and first-run-safe auto-resume.
- Tests: OOM skip with data/scheduler alignment, consecutive escalation to checkpoint-and-exit across a restart, fetch-phase OOM, DDP record-and-exit, gloo two-rank replay of recorded skips, and a CUDA-only real-OOM memory release check (`tests/test_oom_recovery.py`). `tests/test_oom_recovery_gpu.py` drives `tests/oom_gpu_trainer.py` in fresh processes with real allocator OOMs that hold the GPU (a forward fill, and a native backward kernel after a fill kept on the graph as a `ctx` attribute, since autograd frees saved tensors as soon as their node runs), the exit-77 restart, and two-GPU NCCL runs under `torch.distributed.run` (teardown time, the launcher's reported exit codes, resume, `--max-restarts`). `KOOCHAK_OOM_TEST_DEVICE=cpu` runs the same flows with simulated OOMs and Gloo.
- Preemptible jobs: one `preemptible` flag on `prepare_run` keeps the training config, launch manifest, and Scruffy recovery policy consistent; the runner turns SIGUSR1 into a request file, so the request never kills a process, and single-process, `torchrun`, and multi-node runs all evacuate the same way.

Open TODOs (authoritative)
- Launch planning [DONE]: share one runner snapshot per fixed-source plan,
  check Scruffy JSON before staging and batch each Pazuzu run's immutable files.
- Storage abstraction (`specs/storage-abstraction.md`)
  - Phase 1: write-once `Store`, `LocalStore`, pluggable schemes, shard index/writer/plan, storage probe [DONE]
  - Phase 2: `StoreProfile`, `copy_objects` transfer engine, probe cold/cached/range-parallel measurements [DONE]
  - Phase 3: manifested collections and `python -m koochak.data` — `archive` (grouped packs via `--groups`, `--layout objects`, resumable), `pull` (subsets, verified, mode/mtime restored), `verify`, `ls` [DONE]; `--files-from` and `--delete-source` (move after deep verification) [DONE]; `warm`, `stage` [TODO]
  - Phase 4: readers — `koochak/data/packed.py`: `PackedGroups.plan` (whole packs of a grouped collection per worker, balanced by group count), `GroupStream` (bounded whole-pack prefetch, SHA256 checks, windowed shuffle, endless passes, `start` resume, retries), `PackCache`, `read_files` (scattered single files as range reads, one open per pack, packs in parallel; `collection.pack_ranges`/`read_pack_range(s)`, shared with `pull`) [DONE]; `ShardedStream` over `ShardWriter` datasets, node-local staging and caches [TODO]
  - Phase 5: checkpoints via `Store` — `train.checkpoint_dir` URIs, create-only publish with manifest last, manifest-first pruning, background publication (`train.checkpoint_async`), settling reads on resume, no `latest.pt` on write-once stores [DONE]; parallel parts, per-rank sharded state, replication between tiers, dropping `latest.pt` everywhere [TODO]
  - Phase 6: artifact ready manifests via `Store.put` instead of hard links; coordinate URI paths with the artifact-gate consumer [TODO]
  - Keep mutable run state (JSONL/CSV logs, compiler caches) off write-once object-storage mounts; they append [NOTE]
- CLI: support entry kwargs [TODO]
  - Extend schema to include `entry.model_args`, `entry.model_kwargs`, `entry.dataset_args/kwargs`, `entry.eval_dataset_args/kwargs`.
  - Use OmegaConf-resolved values; pass args/kwargs to entry callables in `koochak.cli.train`.
  - Add tests for args/kwargs plumbing.
- Safe imports helper [TODO]
  - `koochak/utils/imports.py` with `import_object` and `call_with` + friendly errors; tests.
- Refine stdout logging [TODO]
  - Optionally include smoothed stats (e.g., loss EMA/avg) and throughput in periodic prints.
- Storage niceties [DONE]
  - Added storage naming helpers (`koochak/storage/naming.py`) and improved W&B artifact integration: stable per-run artifact name with `latest`, `step-<n>`, and `best` aliases.
- More tests [TODO]
  - Resume determinism across partial runs (single/DDR), scheduler-on-eval policy, grad-accum equivalence.
- Preemption follow-ups [TODO]
  - Scruffy: `preempt --job A --for B` that reserves A's GPUs for B, skips the allocation-wide drain, keeps A's queue position for its next attempt, and does not count preemptions against `max_attempts`.
  - Bump the optional `scruffy` pin (currently `cb633a6`, which predates evacuation and `submit_job(recovery=...)`) through the final-pin gate.
  - Evacuate `torchrun` and multi-node runs on a real Scruffy Slurm allocation. So far only local `torchrun` with Gloo and two-rank Gloo tests cover them. They rely on cgroup.conf's default `SignalChildrenProcesses=no`, so `scancel --signal=USR1` reaches only the runner.
- Documentation [TODO]
  - Add a short README for `examples/mnist` and a troubleshooting section for DDP (env vars, CUDA device binding).
