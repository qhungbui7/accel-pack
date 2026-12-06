"""Anonymized production workload benchmarks for AccelPack.

Suite 1: 4-vCPU-bound RL sweep on T4x2 comparing slots_per_device = 1 vs 2 vs 3.
Suite 2: Tightened 6h/week quota + asymmetric queue tiers + free CPU pre-extraction DAG.

Run directly with:
    python benchmarks/production_workloads.py
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from accelpack import (
    AccelPackScheduler,
    Instance,
    Job,
    ObjectiveMode,
    PackingStrategy,
    QuotaExceededException,
)
from accelpack.providers.kaggle import recommend_packing_granularity


def run_rl_cpu_bound_suite() -> None:
    print("=" * 78)
    print("SUITE 1: 4-vCPU-Bound RL Sweep on T4x2 (16 jobs x 0.22h, 1.5 CPU each)")
    print("=" * 78)
    print(f"Packing granularity recommendation (16 jobs): {recommend_packing_granularity(16)}")
    print(f"Packing granularity recommendation (4 jobs):  {recommend_packing_granularity(4)}")
    print("-" * 78)
    print(f"{'Slots/Dev':<12} {'Makespan(h)':<14} {'Billed(h)':<12} {'CPU Ratio':<12} {'Productivity':<12}")
    print("-" * 78)

    slowdowns: Dict[int, float] = {1: 1.0, 2: 1.08, 3: 1.65, 4: 2.15}
    for slots_per_dev in (1, 2, 3):
        instances = [
            Instance(
                instance_id=f"rl_acct_{i}_t4x2",
                account_id=f"rl_acct_{i}",
                device_count=2,
                remaining_quota_h=30.0,
                max_session_h=12.0,
                vram_per_device_gb=15.0,
                host_ram_gb=29.0,
                host_cpu_cores=4.0,
                slots_per_device=slots_per_dev,
                concurrency_slowdown_factors=slowdowns,
            )
            for i in range(2)
        ]
        jobs = [
            Job(
                job_id=f"rl_seed_{j:02d}",
                duration_h=0.22,
                vram_gb=2.5,
                ram_gb=3.0,
                cpu_cores=1.5,
                hardware_class="nvidia_t4",
            )
            for j in range(16)
        ]
        scheduler = AccelPackScheduler(
            strategy=PackingStrategy.BALANCE,
            objective=ObjectiveMode.COMPLETE_ALL,
            setup_overhead_h=0.08,
            quota_buffer_h=1.0,
        )
        plan = scheduler.schedule(jobs, instances)
        max_cpu_ratio = max((ip.cpu_oversubscription_ratio for ip in plan.active_instances), default=0.0)
        print(
            f"{slots_per_dev:<12} {plan.global_makespan_h:<14.2f} "
            f"{plan.total_billed_resource_h:<12.2f} {max_cpu_ratio:<12.2f} "
            f"{plan.quota_productivity_ratio:<12.2f}"
        )


def _build_asymmetric_queue_fleet() -> List[Instance]:
    instances: List[Instance] = [
        Instance(
            instance_id="primary_acct_t4x2",
            account_id="primary_acct",
            device_count=2,
            remaining_quota_h=5.5,
            max_session_h=12.0,
            vram_per_device_gb=15.0,
            host_ram_gb=29.0,
            host_cpu_cores=4.0,
            slots_per_device=2,
            debit_rate=1.0,
            hardware_class="nvidia_t4",
            expected_queue_wait_h=0.005,
            account_priority_tier=0,
            max_output_gb=19.5,
        ),
        Instance(
            instance_id="free_cpu_pool",
            account_id="free_cpu_pool",
            device_count=1,
            remaining_quota_h=0.0,
            max_session_h=12.0,
            vram_per_device_gb=0.0,
            host_ram_gb=29.0,
            host_cpu_cores=4.0,
            slots_per_device=1,
            debit_rate=0.0,
            hardware_class="cpu",
            expected_queue_wait_h=0.0,
            account_priority_tier=0,
            max_output_gb=19.5,
        ),
    ]
    for idx in range(5):
        instances.append(
            Instance(
                instance_id=f"secondary_acct_{idx}_t4x2",
                account_id=f"secondary_acct_{idx}",
                device_count=2,
                remaining_quota_h=6.0,
                max_session_h=12.0,
                vram_per_device_gb=15.0,
                host_ram_gb=29.0,
                host_cpu_cores=4.0,
                slots_per_device=2,
                debit_rate=1.0,
                hardware_class="nvidia_t4",
                expected_queue_wait_h=9.0,
                account_priority_tier=1,
                max_output_gb=19.5,
            )
        )
    return instances


def _build_dag_workload() -> List[Job]:
    jobs = [
        Job(
            job_id="cpu_preextract_shard_0",
            duration_h=1.0,
            vram_gb=0.0,
            ram_gb=8.0,
            cpu_cores=4.0,
            hardware_class="cpu",
            output_gb=4.0,
        ),
        Job(
            job_id="cpu_preextract_shard_1",
            duration_h=1.0,
            vram_gb=0.0,
            ram_gb=8.0,
            cpu_cores=4.0,
            hardware_class="cpu",
            output_gb=4.0,
        ),
    ]
    durations = [1.5, 1.5, 1.8, 1.8, 2.2, 2.2]
    for idx, dur in enumerate(durations):
        jobs.append(
            Job(
                job_id=f"gpu_train_fold_{idx}",
                duration_h=dur,
                vram_gb=6.0,
                ram_gb=6.0,
                cpu_cores=1.5,
                hardware_class="nvidia_t4",
                depends_on=f"cpu_preextract_shard_{idx % 2}",
                output_gb=1.2,
                extra_setup_h=0.05,
            )
        )
    return jobs


def run_asymmetric_queue_and_cpu_dag_suite() -> None:
    print("\n" + "=" * 78)
    print("SUITE 2: 6h/Week Quota + Asymmetric Queue Tiers + Free CPU Pre-Extraction DAG")
    print("=" * 78)
    print(f"{'Policy':<28} {'Makespan(h)':<13} {'GPU Billed(h)':<15} {'Primary Jobs':<14}")
    print("-" * 78)

    base_instances = _build_asymmetric_queue_fleet()
    base_jobs = _build_dag_workload()

    # Naive baseline ignores priority tiers & queue wait (all tiers=0, wait=0 in placement,
    # then evaluated under true wait times).
    naive_instances = copy.deepcopy(base_instances)
    for inst in naive_instances:
        inst.expected_queue_wait_h = 0.0
        inst.account_priority_tier = 0
    naive_scheduler = AccelPackScheduler(
        strategy=PackingStrategy.BALANCE,
        quota_buffer_h=1.0,
        queue_wait_penalty_weight=0.0,
    )
    naive_plan = naive_scheduler.schedule(copy.deepcopy(base_jobs), naive_instances)
    wait_lookup = {inst.instance_id: inst.expected_queue_wait_h for inst in base_instances}
    for ip in naive_plan.instance_plans:
        ip.instance.expected_queue_wait_h = wait_lookup[ip.instance.instance_id]
    naive_primary = sum(
        len(s.jobs)
        for ip in naive_plan.active_instances
        if ip.instance.account_id == "primary_acct"
        for s in ip.slots
    )
    print(
        f"{'Naive BALANCE (wait=0)':<28} {naive_plan.global_makespan_h:<13.2f} "
        f"{naive_plan.total_billed_resource_h:<15.2f} {naive_primary:<14}"
    )

    for label, strategy in [
        ("Queue-Aware BALANCE", PackingStrategy.BALANCE),
        ("Queue-Aware CONCENTRATE", PackingStrategy.CONCENTRATE),
    ]:
        sched = AccelPackScheduler(
            strategy=strategy,
            quota_buffer_h=1.0,
            queue_wait_penalty_weight=1.0,
        )
        try:
            plan = sched.schedule(copy.deepcopy(base_jobs), copy.deepcopy(base_instances))
        except QuotaExceededException as exc:
            print(f"{label:<28} FAILED: {exc}")
            continue
        primary_jobs = sum(
            len(s.jobs)
            for ip in plan.active_instances
            if ip.instance.account_id == "primary_acct"
            for s in ip.slots
        )
        print(
            f"{label:<28} {plan.global_makespan_h:<13.2f} "
            f"{plan.total_billed_resource_h:<15.2f} {primary_jobs:<14}"
        )


def main() -> None:
    run_rl_cpu_bound_suite()
    run_asymmetric_queue_and_cpu_dag_suite()


if __name__ == "__main__":
    main()
