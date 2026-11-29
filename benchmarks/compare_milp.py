"""Empirical optimality-gap benchmark: AccelPack heuristics vs. exact MILP (SciPy HiGHS).

Evaluates two constrained multi-node accelerator scheduling formulations:
1. COMPLETE_ALL (makespan minimization under per-session caps and quota buffers).
2. MAXIMIZE_WORK (priority-weighted work maximization under tight quotas, allow_partial=True).

Usage:
    python benchmarks/compare_milp.py --trials 25 --jobs 16 --instances 3 --seed 42
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from accelpack.models import Instance, Job, ObjectiveMode, PackingStrategy
from accelpack.scheduler import AccelPackScheduler, QuotaExceededException


@dataclass
class TrialMetrics:
    milp_obj: float
    heur_obj: float
    gap_pct: float
    milp_ms: float
    heur_ms: float


def _build_device_map(instances: List[Instance]) -> List[Tuple[int, int]]:
    return [(m, d) for m, inst in enumerate(instances) for d in range(inst.device_count)]


def solve_milp_complete_all(
    jobs: List[Job],
    instances: List[Instance],
    setup_overhead_h: float,
    quota_buffer_h: float,
    time_limit_s: float = 10.0,
) -> Optional[Tuple[float, float]]:
    """Solves exact makespan-minimization MILP via HiGHS.

    Returns:
        (optimal_global_makespan_h, solve_time_ms) or None if infeasible / unsolved.
    """
    n_jobs = len(jobs)
    n_inst = len(instances)
    devices = _build_device_map(instances)
    n_dev = len(devices)

    off_y = n_jobs * n_dev
    off_t = off_y + n_inst
    idx_tmax = off_t + n_inst
    n_vars = idx_tmax + 1

    c = np.zeros(n_vars, dtype=float)
    c[idx_tmax] = 1.0
    for m, inst in enumerate(instances):
        c[off_t + m] = 1e-4 * inst.debit_rate

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:off_t] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    max_s = max(inst.max_session_h for inst in instances)
    for m, inst in enumerate(instances):
        ub[off_t + m] = inst.max_session_h
    ub[idx_tmax] = max_s

    rows: List[np.ndarray] = []
    con_lb: List[float] = []
    con_ub: List[float] = []

    # 1. Each job assigned to exactly one device slot
    for j in range(n_jobs):
        row = np.zeros(n_vars, dtype=float)
        row[j * n_dev : (j + 1) * n_dev] = 1.0
        rows.append(row)
        con_lb.append(1.0)
        con_ub.append(1.0)

    # 2. Activation coupling: sum_{j, d in m} x[j, (m, d)] <= n_jobs * y[m]
    for m in range(n_inst):
        row = np.zeros(n_vars, dtype=float)
        dev_indices = [k for k, (dm, _) in enumerate(devices) if dm == m]
        for j in range(n_jobs):
            for k in dev_indices:
                row[j * n_dev + k] = 1.0
        row[off_y + m] = -float(n_jobs)
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 3. Per-device makespan: sum_j d_j * x[j, k] + setup * y[m] - T[m] <= 0
    for k, (m, _) in enumerate(devices):
        row = np.zeros(n_vars, dtype=float)
        for j, job in enumerate(jobs):
            row[j * n_dev + k] = job.duration_h
        row[off_y + m] = setup_overhead_h
        row[off_t + m] = -1.0
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 4. Session cap & zero makespan when inactive: T[m] - S_m * y[m] <= 0
    for m, inst in enumerate(instances):
        row = np.zeros(n_vars, dtype=float)
        row[off_t + m] = 1.0
        row[off_y + m] = -inst.max_session_h
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 5. Quota buffer constraint: debit_rate * T[m] <= max(0, Q_m - buffer)
    for m, inst in enumerate(instances):
        row = np.zeros(n_vars, dtype=float)
        row[off_t + m] = inst.debit_rate
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(max(0.0, inst.remaining_quota_h - quota_buffer_h))

    # 6. Global makespan coupling: T[m] - T_max <= 0
    for m in range(n_inst):
        row = np.zeros(n_vars, dtype=float)
        row[off_t + m] = 1.0
        row[idx_tmax] = -1.0
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    A = np.vstack(rows)
    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, con_lb, con_ub),
        options={"time_limit": time_limit_s},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success or res.x is None:
        return None
    return float(res.x[idx_tmax]), elapsed_ms


def solve_milp_maximize_work(
    jobs: List[Job],
    instances: List[Instance],
    setup_overhead_h: float,
    quota_buffer_h: float,
    time_limit_s: float = 10.0,
) -> Optional[Tuple[float, float]]:
    """Solves exact priority-weighted work maximization MILP via HiGHS.

    Returns:
        (optimal_priority_weighted_work, solve_time_ms) or None if unsolved.
    """
    n_jobs = len(jobs)
    n_inst = len(instances)
    devices = _build_device_map(instances)
    n_dev = len(devices)

    off_y = n_jobs * n_dev
    off_t = off_y + n_inst
    n_vars = off_t + n_inst

    c = np.zeros(n_vars, dtype=float)
    for j, job in enumerate(jobs):
        c[j * n_dev : (j + 1) * n_dev] = -(job.priority * job.duration_h)

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:off_t] = 1

    lb = np.zeros(n_vars, dtype=float)
    ub = np.ones(n_vars, dtype=float)
    for m, inst in enumerate(instances):
        ub[off_t + m] = inst.max_session_h

    rows: List[np.ndarray] = []
    con_lb: List[float] = []
    con_ub: List[float] = []

    # 1. Each job assigned at most once
    for j in range(n_jobs):
        row = np.zeros(n_vars, dtype=float)
        row[j * n_dev : (j + 1) * n_dev] = 1.0
        rows.append(row)
        con_lb.append(0.0)
        con_ub.append(1.0)

    # 2. Activation coupling
    for m in range(n_inst):
        row = np.zeros(n_vars, dtype=float)
        dev_indices = [k for k, (dm, _) in enumerate(devices) if dm == m]
        for j in range(n_jobs):
            for k in dev_indices:
                row[j * n_dev + k] = 1.0
        row[off_y + m] = -float(n_jobs)
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 3. Per-device makespan
    for k, (m, _) in enumerate(devices):
        row = np.zeros(n_vars, dtype=float)
        for j, job in enumerate(jobs):
            row[j * n_dev + k] = job.duration_h
        row[off_y + m] = setup_overhead_h
        row[off_t + m] = -1.0
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 4. Session cap coupling
    for m, inst in enumerate(instances):
        row = np.zeros(n_vars, dtype=float)
        row[off_t + m] = 1.0
        row[off_y + m] = -inst.max_session_h
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(0.0)

    # 5. Quota buffer constraint
    for m, inst in enumerate(instances):
        row = np.zeros(n_vars, dtype=float)
        row[off_t + m] = inst.debit_rate
        rows.append(row)
        con_lb.append(-np.inf)
        con_ub.append(max(0.0, inst.remaining_quota_h - quota_buffer_h))

    A = np.vstack(rows)
    t0 = time.perf_counter()
    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, con_lb, con_ub),
        options={"time_limit": time_limit_s},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if not res.success or res.x is None:
        return None
    opt_work = float(-res.fun)
    return opt_work, elapsed_ms


def generate_instance_set(
    rng: np.random.Generator,
    n_jobs: int,
    n_instances: int,
    tight_quota: bool,
) -> Tuple[List[Job], List[Instance]]:
    durations = rng.uniform(0.5, 3.5, size=n_jobs)
    priorities = rng.choice([0.5, 1.0, 1.5, 2.0, 3.0], size=n_jobs)
    jobs = [
        Job(
            job_id=f"job_{j:02d}",
            duration_h=round(float(durations[j]), 2),
            priority=float(priorities[j]),
            vram_gb=1.0,
            ram_gb=1.5,
            cpu_cores=1.0,
        )
        for j in range(n_jobs)
    ]

    total_work = sum(j.duration_h for j in jobs)
    quota_scale = 0.35 if tight_quota else 1.25
    per_inst_quota = max(6.0, round((total_work * quota_scale) / max(1, n_instances), 2))
    instances = [
        Instance(
            instance_id=f"node_{m:02d}",
            account_id=f"acc_{m:02d}",
            device_count=2,
            slots_per_device=1,
            remaining_quota_h=round(per_inst_quota + float(rng.uniform(0.0, 3.0)), 2),
            max_session_h=11.0,
            vram_per_device_gb=16.0,
            host_ram_gb=30.0,
            host_cpu_cores=4.0,
            debit_rate=1.0,
        )
        for m in range(n_instances)
    ]
    return jobs, instances


def summarize(label: str, records: List[TrialMetrics]) -> None:
    if not records:
        print(f"{label}: no feasible trials")
        return
    gaps = [r.gap_pct for r in records]
    milp_t = [r.milp_ms for r in records]
    heur_t = [r.heur_ms for r in records]
    speedup = statistics.mean(milp_t) / max(1e-6, statistics.mean(heur_t))
    print(
        f"{label:28s} | n={len(records):2d} | "
        f"mean gap={statistics.mean(gaps):6.2f}% | "
        f"median={statistics.median(gaps):5.2f}% | "
        f"max={max(gaps):6.2f}% | "
        f"MILP={statistics.mean(milp_t):6.1f}ms | "
        f"Heur={statistics.mean(heur_t):5.2f}ms ({speedup:6.1f}x faster)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark AccelPack heuristics against exact MILP (HiGHS).")
    parser.add_argument("--trials", type=int, default=25, help="Number of random trials per regime.")
    parser.add_argument("--jobs", type=int, default=16, help="Number of jobs per trial.")
    parser.add_argument("--instances", type=int, default=3, help="Number of dual-device instances per trial.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--setup-overhead", type=float, default=0.10, help="Cold-start overhead in hours.")
    parser.add_argument("--quota-buffer", type=float, default=1.0, help="Safety quota reserve in hours.")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    complete_bal: List[TrialMetrics] = []
    complete_con: List[TrialMetrics] = []
    max_work_bal: List[TrialMetrics] = []

    # Regime 1: COMPLETE_ALL (makespan minimization)
    for _ in range(args.trials):
        jobs, instances = generate_instance_set(rng, args.jobs, args.instances, tight_quota=False)
        milp_res = solve_milp_complete_all(jobs, instances, args.setup_overhead, args.quota_buffer)
        if milp_res is None:
            continue
        opt_makespan, milp_ms = milp_res

        for strat, bucket in [
            (PackingStrategy.BALANCE, complete_bal),
            (PackingStrategy.CONCENTRATE, complete_con),
        ]:
            sched = AccelPackScheduler(
                strategy=strat,
                objective=ObjectiveMode.COMPLETE_ALL,
                setup_overhead_h=args.setup_overhead,
                quota_buffer_h=args.quota_buffer,
            )
            t0 = time.perf_counter()
            try:
                plan = sched.schedule(jobs, instances, allow_partial=False)
            except QuotaExceededException:
                continue
            heur_ms = (time.perf_counter() - t0) * 1000.0
            gap_pct = ((plan.global_makespan_h - opt_makespan) / max(1e-9, opt_makespan)) * 100.0
            bucket.append(TrialMetrics(opt_makespan, plan.global_makespan_h, gap_pct, milp_ms, heur_ms))

    # Regime 2: MAXIMIZE_WORK (tight quota, partial scheduling)
    for _ in range(args.trials):
        jobs, instances = generate_instance_set(rng, args.jobs, args.instances, tight_quota=True)
        milp_res = solve_milp_maximize_work(jobs, instances, args.setup_overhead, args.quota_buffer)
        if milp_res is None:
            continue
        opt_work, milp_ms = milp_res

        sched = AccelPackScheduler(
            strategy=PackingStrategy.BALANCE,
            objective=ObjectiveMode.MAXIMIZE_WORK,
            setup_overhead_h=args.setup_overhead,
            quota_buffer_h=args.quota_buffer,
        )
        t0 = time.perf_counter()
        plan = sched.schedule(jobs, instances, allow_partial=True)
        heur_ms = (time.perf_counter() - t0) * 1000.0

        heur_work = sum(
            j.priority * j.duration_h
            for ip in plan.active_instances
            for s in ip.slots
            for j in s.jobs
        )
        gap_pct = ((opt_work - heur_work) / max(1e-9, opt_work)) * 100.0
        max_work_bal.append(TrialMetrics(opt_work, heur_work, gap_pct, milp_ms, heur_ms))

    print("=" * 105)
    print(f"ACCELPACK VS. EXACT MILP (HiGHS) | jobs={args.jobs}, instances={args.instances}x2GPUs, seed={args.seed}")
    print("=" * 105)
    summarize("COMPLETE_ALL (BALANCE)", complete_bal)
    summarize("COMPLETE_ALL (CONCENTRATE)", complete_con)
    summarize("MAXIMIZE_WORK (BALANCE)", max_work_bal)
    print("=" * 105)


if __name__ == "__main__":
    main()
