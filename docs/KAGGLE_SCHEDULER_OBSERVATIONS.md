# Kaggle Platform & Scheduler Observations (Living Log)

**Purpose:** Cloud accelerator platforms (especially Kaggle) change quota caps, queue-priority heuristics, billing multipliers, and container-mount behavior without notice. This document records **verified empirical observations** from live multi-account runs so `accelpack` stays calibrated against reality rather than stale assumptions.

**Maintenance Protocol (Update Whenever Platform Behavior Shifts):**
1. Whenever a live sweep observes a new quota cap, queue-wait asymmetry, API quirk, or billing change, **append a dated row** to the **Platform Change Log** below.
2. Never store private account usernames, emails, API tokens, or private dataset slugs here; use anonymized roles (`primary_account`, `secondary_account_1..N`).
3. Calibrate `accelpack` defaults (`remaining_quota_h`, `setup_overhead_h`, `expected_queue_wait_h`, `account_priority_tier`) from observed telemetry (`submitted_utc -> running_utc`, actual elapsed hours, and `get_accelerator_quota_statistics`).

---

## Verified Empirical Observations (`2026-12-06`)

### Obs-1: Dynamic Weekly GPU Quota (`30h -> 6h`) & Malformed Duration Strings
- **Observed:** `get_accelerator_quota_statistics` returned `totalTimeAllowed: "21600s"` (`6.00h/week`) and `minimumTimeAllowed: "21600s"` across all 6 accounts, rather than the previously assumed `30.0h/week`. It also emitted malformed double-decimal `timeUsed` strings such as `"16105.650712.0s"`.
- **Implication for `accelpack`:** Preflight must always parse live `totalTimeAllowed` instead of hardcoding `30h`, and duration parsers must sanitize malformed float/time strings before falling back to safe defaults.

### Obs-2: Account-Tier / Priority Queue Asymmetry (`< 20s` vs `9h+` on Both `T4 x2` and `P100`)
- **Observed (`2026-12-06` controlled probes):**
  - `primary_account` (established multi-year account, `4.47h/6.00h` used) started a `NvidiaTeslaT4` (`GPU T4 x2`) job with `20` `kernel_sources` in **`< 20 seconds`**.
  - Simultaneously, `secondary_account_1..4` (newer accounts, `~2 months` old, Contributor tier, `0.00h/6.00h` used) sat `QUEUED` for **`9+ hours`** before cancellation and continued queuing after re-submission.
  - Controlled **zero-dataset, zero-kernel** probes on idle `secondary_account_5` remained `QUEUED` through all `50s` checks on **both** `NvidiaTeslaT4` (`GPU T4 x2`) and `NvidiaTeslaP100` (`GPU P100`), ruling out `T4 x2` bin-packing scarcity or `> 60 GB` dataset mounts as the primary cause.
- **Implication for `accelpack`:** `PackingStrategy.BALANCE` assumes uniform zero queue latency across instances, which can trap critical-path jobs on deprioritized secondary accounts. Future `accelpack` releases should track `expected_queue_wait_h` / `account_priority_tier` from `submitted_utc -> running_utc` telemetry, routing critical-path jobs to proven low-wait instances first (`CONCENTRATE` within the high-priority tier) and spilling non-urgent sweeps to secondary accounts.

### Obs-3: Data-Prep Scaling & `0 GPU Quota` CPU Pre-Extraction (`84.25%` I/O Wall)
- **Observed:** Random HDF5/disk seeks caused `84.25%` DataLoader wait (`14.55%` GPU utilization) at `n=32`, and serial `warm_cache` scaled linearly as `0.431 + 0.0892*n` hours (`14.53h` projected at `n=158`, exceeding Kaggle's `12h` session limit and timing out at `18,000s` on `n=64`). Offloading preprocessing to `10` free-CPU (`0 GPU quota`) `float16` memmap shards (`~7 GB` mean, safely below Kaggle's `18 GB` output cap) unblocked full `n=158` GPU training.
- **Implication for `accelpack`:** `setup_overhead_h` cannot be modeled as a small constant when dataset preparation scales with cohort size. `accelpack` should support `0 GPU-quota` CPU pre-extraction jobs as explicit `depends_on` prerequisite stages in the workload DAG.

### Obs-4: Operational Platform Quirks (Subject to Change)
- **Terminating stuck `QUEUED` kernels:** `ApiDeleteKernelRequest` (`delete_kernel`) terminates stuck `QUEUED` sessions and immediately frees the account's concurrency slot via API.
- **CLI push strips Secrets:** `kaggle kernels push` strips manually attached Kaggle Secrets (such as `KAGGLE_API_TOKEN`) on publisher notebooks, causing `401/403` errors until re-attached.
- **Cross-account `kernel_sources`:** Private kernels return `Permission 'kernels.get' was denied` across accounts (no share-without-rerun API); cross-account data sharing requires Datasets (factoring in large `> 60 GB` volume mount overhead).
- **Concurrent local monitors:** Multiple monitor daemons polling in parallel must write PID-scoped temp files (`STATUS.<pid>.tmp`) before atomic rename.

---

## Platform Change Log (Append-Only)

| Date | Platform Signal | Observed Behavior | Previous Assumption | AccelPack Action / Status |
| --- | --- | --- | --- | --- |
| `2026-12-06` | `gpuQuota.totalTimeAllowed` | Returned `21600s` (`6.00h/week`) + malformed `timeUsed` (`"16105.650712.0s"`) | Assumed `30.0h/week` fixed quota | Read live `totalTimeAllowed`; harden duration parsing (`P7`) |
| `2026-12-06` | Queue wait (`T4 x2` & `P100`) | `primary_account` `< 20s`; newer `secondary_account_1..5` `9h+ QUEUED` even with 0 datasets | Uniform zero queue wait across accounts | Add `expected_queue_wait_h` / `account_priority_tier` (`P7`) |
| `2026-12-06` | `warm_cache` I/O scaling | `84.25%` DataLoader wait; serial cache `> 12h` at `n=158` | Constant `setup_overhead_h` (`~0.1h`) | Support `0 GPU-quota` CPU pre-extract `depends_on` stage (`P7`) |
| `2026-12-06` | API cancel & secrets | `delete_kernel` frees `QUEUED` slots; `kernels push` wipes attached Secrets | Manual UI cancel only; persistent Secrets | Documented in preflight/fleet integration (`Obs-4`) |

## Implemented Engine & Provider Support

- Core scheduler & models (`accelpack/models.py`, `accelpack/scheduler.py`, `accelpack/preflight.py`, `accelpack/reconciliation.py`): `expected_queue_wait_h`, `account_priority_tier`, `max_output_gb`, per-instance `setup_overhead_h`, per-job `extra_setup_h` / `output_gb`, `debit_rate=0.0` free CPU prerequisite pools, and EMA queue-wait calibration from `submitted_utc`/`started_utc`.
- Optional zero-dependency Kaggle provider helpers (`accelpack/providers/kaggle.py`): dynamic `totalTimeAllowed` parsing, malformed double-decimal duration sanitization, env-token discovery, `ApiDeleteKernelRequest` cancel helper, retry/backoff that never duplicates on HTTP `429`, PID-scoped atomic status writes, ZIP verification, and thin artifact cache pruning.
- Anonymized production benchmarks (`benchmarks/production_workloads.py`): RL 4-vCPU-bound T4x2 concurrency sweep and 6h/week asymmetric-queue + CPU-DAG suite.
