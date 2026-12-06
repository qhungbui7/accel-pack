"""Algorithmic multi-accelerator bin-packing and quota-preserving scheduler."""

from __future__ import annotations

import collections
import copy
import math
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Set, Tuple

from accelpack.models import (
    DeviceSlot,
    ExecutionPlan,
    Instance,
    InstancePlan,
    Job,
    ObjectiveMode,
    PackingStrategy,
)


class QuotaExceededException(Exception):
    """Raised when workload cannot fit within available instance session limits or quotas."""
    pass


class AccelPackScheduler:
    """Multi-device workload packing and quota-preserving scheduler supporting concurrent device streams."""

    def __init__(
        self,
        strategy: PackingStrategy = PackingStrategy.BALANCE,
        objective: ObjectiveMode = ObjectiveMode.COMPLETE_ALL,
        setup_overhead_h: float = 0.10,
        quota_buffer_h: float = 2.0,
        max_session_h: Optional[float] = None,
        slots_per_device: Optional[int] = None,
        safety_vram_margin_gb: float = 0.5,
        safety_ram_margin_gb: float = 1.0,
        cpu_penalty_weight: float = 0.5,
        max_cpu_oversubscription_ratio: Optional[float] = None,
        enforce_reset_deadline: bool = False,
        reject_conflicting_account_quotas: bool = False,
        expand_segments: bool = True,
        allow_tail_overdraft: bool = False,
        schedule_across_reset: bool = False,
        reset_replenished_quota_h: float = 30.0,
        auto_expand_sessions: bool = False,
        queue_wait_penalty_weight: float = 1.0,
    ):
        """
        Args:
            strategy: PackingStrategy.BALANCE (water-filling across instances, default)
                      or PackingStrategy.CONCENTRATE (pack onto minimal instances).
            objective: ObjectiveMode.COMPLETE_ALL, MAXIMIZE_WORK, or MAXIMIZE_EFFICIENCY.
            setup_overhead_h: Fixed container cold-start overhead in hours (~6 min).
            quota_buffer_h: Minimum safety quota reserve that must remain untouched on each account.
            max_session_h: Optional global override for instance session timeout.
            slots_per_device: Optional override for concurrent execution streams per device (e.g. 2 workers per GPU).
            safety_vram_margin_gb: VRAM headroom buffer per physical device.
            safety_ram_margin_gb: Host RAM headroom buffer.
            cpu_penalty_weight: Weight applied to CPU oversubscription penalty in scheduling choices.
            max_cpu_oversubscription_ratio: Optional hard ceiling on CPU overcommit. None allows soft preference.
            enforce_reset_deadline: If True, reject placing jobs if makespan crosses instance reset_at timestamp.
            reject_conflicting_account_quotas: If True, raise exception when instances sharing an account_id
                                              declare conflicting remaining quotas. If False, normalize to min().
            expand_segments: If True, split jobs declaring valid checkpoint segments into schedulable sub-jobs.
            allow_tail_overdraft: If True, permit the final account session to overdraft up to max_session_h
                                  as long as remaining quota was positive at container launch time.
            schedule_across_reset: If True, model two-epoch execution across reset_at boundary, debiting pre-reset
                                   and post-reset duration against pre-quota and replenished quota pools.
            reset_replenished_quota_h: Authoritative quota replenished at reset_at boundary (default: 30.0h).
            auto_expand_sessions: If True, automatically expand accounts whose usable quota exceeds max_session_h
                                  into sequential chained sessions.
            queue_wait_penalty_weight: Weight applied to expected_queue_wait_h during placement scoring.
        """
        self.strategy = strategy
        self.objective = objective
        self.setup_overhead_h = setup_overhead_h
        self.quota_buffer_h = quota_buffer_h
        self.max_session_h = max_session_h
        self.slots_per_device_override = slots_per_device
        self.safety_vram_margin_gb = safety_vram_margin_gb
        self.safety_ram_margin_gb = safety_ram_margin_gb
        self.cpu_penalty_weight = cpu_penalty_weight
        self.max_cpu_oversubscription_ratio = max_cpu_oversubscription_ratio
        self.enforce_reset_deadline = enforce_reset_deadline
        self.reject_conflicting_account_quotas = reject_conflicting_account_quotas
        self.expand_segments = expand_segments
        self.allow_tail_overdraft = allow_tail_overdraft
        self.schedule_across_reset = schedule_across_reset
        self.reset_replenished_quota_h = reset_replenished_quota_h
        self.auto_expand_sessions = auto_expand_sessions
        if not isinstance(queue_wait_penalty_weight, (int, float)) or not math.isfinite(queue_wait_penalty_weight) or queue_wait_penalty_weight < 0:
            raise ValueError(f"queue_wait_penalty_weight must be a finite non-negative number, got {queue_wait_penalty_weight}")
        self.queue_wait_penalty_weight = float(queue_wait_penalty_weight)

    def _normalize_account_quotas(self, instances: List[Instance]) -> List[Instance]:
        """Ensures every account pool has exactly one authoritative quota balance."""
        account_groups: Dict[str, List[Instance]] = {}
        for inst in instances:
            acc_id = inst.account_id or inst.instance_id
            account_groups.setdefault(acc_id, []).append(inst)

        normalized: List[Instance] = []
        for acc_id, inst_list in account_groups.items():
            quotas = [i.remaining_quota_h for i in inst_list]
            if max(quotas) - min(quotas) > 1e-4:
                if self.reject_conflicting_account_quotas:
                    raise QuotaExceededException(
                        f"Conflicting quota declarations for account '{acc_id}': {quotas}. "
                        f"Cannot safely schedule without authoritative quota balance."
                    )
                auth_quota = min(quotas)
            else:
                auth_quota = quotas[0]

            for inst in inst_list:
                inst_copy = copy.copy(inst)
                inst_copy.remaining_quota_h = auth_quota
                normalized.append(inst_copy)

        return normalized

    def _expand_account_sessions(self, instances: List[Instance]) -> List[Instance]:
        """Expands instances belonging to accounts whose usable quota exceeds max_session_h
        into sequential sessions with explicit inter-session dependencies."""
        account_groups: Dict[str, List[Instance]] = {}
        for inst in instances:
            acc_id = inst.account_id or inst.instance_id
            account_groups.setdefault(acc_id, []).append(inst)

        expanded_instances: List[Instance] = []
        for acc_id, inst_list in account_groups.items():
            if len(inst_list) > 1:
                # Account already contains multiple declared instances/sessions
                expanded_instances.extend(inst_list)
                continue

            inst = inst_list[0]
            if inst.debit_rate == 0.0:
                expanded_instances.append(inst)
                continue
            session_limit = self.max_session_h if self.max_session_h is not None else inst.max_session_h

            # Calculate total usable quota for sizing sessions
            total_cap = inst.remaining_quota_h
            if self.allow_tail_overdraft:
                total_cap += session_limit * inst.debit_rate
            if self.schedule_across_reset:
                total_cap += self.reset_replenished_quota_h

            if total_cap <= session_limit:
                expanded_instances.append(inst)
                continue

            num_sessions = math.ceil(total_cap / max(0.1, session_limit))
            # Bound expansion reasonably (e.g. at most 16 sessions)
            num_sessions = min(num_sessions, 16)

            for s in range(num_sessions):
                session_inst = copy.deepcopy(inst)
                session_inst.instance_id = f"{inst.instance_id}_s{s}"
                session_inst.account_id = acc_id
                session_inst.metadata = {
                    **session_inst.metadata,
                    "session_index": s,
                    "parent_instance_id": inst.instance_id,
                }
                if s > 0:
                    session_inst.metadata["prereq_instance_id"] = f"{inst.instance_id}_s{s - 1}"
                expanded_instances.append(session_inst)

        return expanded_instances

    def _expand_segmented_jobs(self, jobs: List[Job]) -> List[Job]:
        """Expands jobs with checkpoint segments into schedulable discrete segment units with explicit dependencies,
        remapping any downstream child dependencies pointing to segmented parents to the parent's final segment unit.
        """
        if not self.expand_segments:
            return jobs

        parent_to_final_seg: Dict[str, str] = {
            j.job_id: f"{j.job_id}_seg{len(j.segments) - 1}"
            for j in jobs
            if j.segments and len(j.segments) > 0
        }

        expanded: List[Job] = []
        for j in jobs:
            initial_dep = parent_to_final_seg.get(j.depends_on, j.depends_on)
            if j.segments and len(j.segments) > 0:
                for idx, seg_dur in enumerate(j.segments):
                    prev_id = f"{j.job_id}_seg{idx - 1}" if idx > 0 else initial_dep
                    seg_job = Job(
                        job_id=f"{j.job_id}_seg{idx}",
                        duration_h=seg_dur,
                        vram_gb=j.vram_gb,
                        ram_gb=j.ram_gb,
                        cpu_cores=j.cpu_cores,
                        priority=j.priority,
                        hardware_class=j.hardware_class,
                        resumable=j.resumable,
                        depends_on=prev_id,
                        parent_job_id=j.job_id,
                        segment_index=idx,
                        output_gb=j.output_gb,
                        extra_setup_h=j.extra_setup_h,
                        metadata={
                            **j.metadata,
                            "parent_job_id": j.job_id,
                            "segment_index": idx,
                            "total_segments": len(j.segments),
                            "depends_on": prev_id,
                        },
                    )
                    expanded.append(seg_job)
            else:
                if j.depends_on != initial_dep:
                    j_copy = copy.copy(j)
                    j_copy.depends_on = initial_dep
                    expanded.append(j_copy)
                else:
                    expanded.append(j)
        return expanded

    def _validate_dependency_graph(self, jobs: List[Job]) -> None:
        """Validates that job dependencies form a valid DAG with known prerequisite IDs."""
        job_ids = {j.job_id for j in jobs}
        for j in jobs:
            if j.depends_on is not None:
                if j.depends_on == j.job_id:
                    raise ValueError(f"Job '{j.job_id}' cannot depend on itself (self-dependency detected).")
                if j.depends_on not in job_ids:
                    raise ValueError(
                        f"Job '{j.job_id}' depends on unknown prerequisite '{j.depends_on}' "
                        f"which is not present in the workload."
                    )

    def _order_jobs(self, jobs: List[Job]) -> List[Job]:
        """Orders jobs preserving prerequisite dependencies (depends_on) while applying
        objective-specific sorting among ready jobs."""
        if self.objective == ObjectiveMode.MAXIMIZE_WORK:
            key_fn = lambda j: (j.priority * j.duration_h, j.priority, -j.duration_h, j.job_id)
        else:
            key_fn = lambda j: (j.duration_h, j.priority, j.job_id)

        job_map = {j.job_id: j for j in jobs}
        in_degree: Dict[str, int] = {j.job_id: 0 for j in jobs}
        dependents: Dict[str, List[Job]] = {j.job_id: [] for j in jobs}

        for j in jobs:
            if j.depends_on and j.depends_on in job_map:
                in_degree[j.job_id] += 1
                dependents[j.depends_on].append(j)

        ready = [j for j in jobs if in_degree[j.job_id] == 0]
        ordered: List[Job] = []

        while ready:
            ready.sort(key=key_fn, reverse=True)
            chosen = ready.pop(0)
            ordered.append(chosen)

            for dep in dependents[chosen.job_id]:
                in_degree[dep.job_id] -= 1
                if in_degree[dep.job_id] == 0:
                    ready.append(dep)

        if len(ordered) < len(jobs):
            remaining_ids = [j.job_id for j in jobs if j not in ordered]
            raise ValueError(
                f"Circular dependency cycle detected among jobs: {remaining_ids}. "
                f"Workload dependency graph must be a directed acyclic graph (DAG)."
            )

        return ordered

    def _check_dependency_satisfaction(
        self,
        job: Job,
        candidate_ip: InstancePlan,
        candidate_slot: DeviceSlot,
        all_plans: List[InstancePlan],
    ) -> bool:
        """Ensures checkpoint dependencies are satisfied:
        1. If job has depends_on, that prerequisite job must already be assigned in the plan.
        2. If prerequisite is on the same instance, it MUST be in the same slot (running sequentially before this job).
           (Different slots on the same node execute concurrently from container boot, violating checkpoint causality).
        3. If prerequisite is on a different instance, the cross-instance/session dependency is preserved.
        """
        if not job.depends_on:
            return True

        prereq_ip: Optional[InstancePlan] = None
        prereq_slot: Optional[DeviceSlot] = None
        for ip in all_plans:
            for s in ip.slots:
                if any(j.job_id == job.depends_on for j in s.jobs):
                    prereq_ip = ip
                    prereq_slot = s
                    break
            if prereq_ip is not None:
                break

        if prereq_ip is None or prereq_slot is None:
            return False

        if prereq_ip.instance.instance_id == candidate_ip.instance.instance_id:
            return prereq_slot is candidate_slot

        # Reject placement if cross-instance dependency would induce an instance-level cycle/deadlock
        if self._would_create_instance_cycle(candidate_ip.instance.instance_id, prereq_ip.instance.instance_id, all_plans):
            return False

        return True

    def _would_create_instance_cycle(
        self,
        candidate_inst_id: str,
        prereq_inst_id: str,
        all_plans: List[InstancePlan],
    ) -> bool:
        """Returns True if adding dependency (candidate_inst_id depends on prereq_inst_id)
        would introduce a cycle/deadlock across compute instances."""
        if candidate_inst_id == prereq_inst_id:
            return False

        # Map each job to its host instance_id
        job_to_inst: Dict[str, str] = {}
        for ip in all_plans:
            for s in ip.slots:
                for j in s.jobs:
                    job_to_inst[j.job_id] = ip.instance.instance_id

        # Directed graph: inst_id -> set of prerequisite inst_ids that it depends on
        graph: Dict[str, Set[str]] = {}
        for ip in all_plans:
            i_id = ip.instance.instance_id
            graph.setdefault(i_id, set())
            for s in ip.slots:
                for j in s.jobs:
                    if j.depends_on and j.depends_on in job_to_inst:
                        p_id = job_to_inst[j.depends_on]
                        if p_id != i_id:
                            graph[i_id].add(p_id)
            prereq_iid = ip.instance.metadata.get("prereq_instance_id")
            if prereq_iid:
                graph[i_id].add(prereq_iid)

        # A cycle would occur if candidate_inst_id is already reachable from prereq_inst_id
        visited: Set[str] = set()
        queue = [prereq_inst_id]
        while queue:
            curr = queue.pop(0)
            if curr == candidate_inst_id:
                return True
            if curr not in visited:
                visited.add(curr)
                queue.extend(graph.get(curr, set()))
        return False

    def _get_candidate_instance_start_offset(
        self,
        candidate_ip: InstancePlan,
        candidate_job: Job,
        all_plans: List[InstancePlan],
    ) -> float:
        """Returns the elapsed wall-clock start offset (in hours) of candidate_ip,
        accounting for all cross-instance prerequisite dependencies of jobs already on candidate_ip
        as well as candidate_job."""
        candidate_id = candidate_ip.instance.instance_id

        # Collect all prerequisite job IDs that candidate_ip depends on
        prereq_job_ids: Set[str] = set()
        for s in candidate_ip.slots:
            for j in s.jobs:
                if j.depends_on:
                    prereq_job_ids.add(j.depends_on)
        if candidate_job.depends_on:
            prereq_job_ids.add(candidate_job.depends_on)

        # Map each job to its host instance_id in all_plans
        job_to_inst: Dict[str, str] = {}
        for ip in all_plans:
            for s in ip.slots:
                for j in s.jobs:
                    job_to_inst[j.job_id] = ip.instance.instance_id

        # Find all external instances that candidate_ip must wait for
        external_prereq_inst_ids: Set[str] = set()
        for p_jid in prereq_job_ids:
            if p_jid in job_to_inst:
                p_inst = job_to_inst[p_jid]
                if p_inst != candidate_id:
                    external_prereq_inst_ids.add(p_inst)

        prereq_iid = candidate_ip.instance.metadata.get("prereq_instance_id")
        if prereq_iid and prereq_iid != candidate_id:
            external_prereq_inst_ids.add(prereq_iid)

        if not external_prereq_inst_ids:
            return candidate_ip.instance.expected_queue_wait_h

        # Calculate finish times of those external prerequisite instances
        _, finish_times = ExecutionPlan(instance_plans=all_plans).instance_schedule_timings()
        return max((finish_times.get(p_id, 0.0) for p_id in external_prereq_inst_ids), default=0.0) + candidate_ip.instance.expected_queue_wait_h

    def schedule(
        self,
        jobs: List[Job],
        instances: List[Instance],
        allow_partial: bool = False,
    ) -> ExecutionPlan:
        """
        Schedules jobs across instances minimizing opened instances and load imbalance while respecting hardware limits.
        """
        if not jobs:
            return ExecutionPlan(
                instance_plans=[self._create_instance_plan(inst) for inst in instances],
                unassigned_jobs=[],
            )

        if not instances:
            if allow_partial:
                return ExecutionPlan(instance_plans=[], unassigned_jobs=list(jobs))
            raise QuotaExceededException("No compute instances provided to schedule workload.")

        # 1. Authoritative account quota normalization
        normalized_instances = self._normalize_account_quotas(instances)
        if self.auto_expand_sessions:
            normalized_instances = self._expand_account_sessions(normalized_instances)

        # 2. Validate instance ID uniqueness
        inst_id_counts = collections.Counter(inst.instance_id for inst in instances)
        dup_insts = [iid for iid, count in inst_id_counts.items() if count > 1]
        if dup_insts:
            raise ValueError(
                f"Duplicate instance ID detected in instances: {dup_insts}. "
                f"Every compute instance must have a unique identifier."
            )

        # 3. Validate job ID uniqueness
        job_id_counts = collections.Counter(j.job_id for j in jobs)
        duplicates = [jid for jid, count in job_id_counts.items() if count > 1]
        if duplicates:
            raise ValueError(
                f"Duplicate job ID detected in workload: {duplicates}. "
                f"Every job in the workload must have a unique identifier."
            )

        # Check for collision between generated segment IDs and user-supplied job IDs
        if self.expand_segments:
            user_ids = set(job_id_counts.keys())
            for j in jobs:
                if j.segments and len(j.segments) > 0:
                    for idx in range(len(j.segments)):
                        seg_id = f"{j.job_id}_seg{idx}"
                        if seg_id in user_ids:
                            raise ValueError(
                                f"Generated segment ID '{seg_id}' collides with an existing job ID in the workload. "
                                f"Rename the conflicting job or adjust the segmented job identifier."
                            )

        # 3. Expand segmented jobs if enabled
        schedulable_jobs = self._expand_segmented_jobs(jobs)

        # 4. Validate dependency graph (reject unknown prerequisite IDs, self-dependencies, and cycles)
        self._validate_dependency_graph(schedulable_jobs)

        # 4. Sort jobs topologically respecting dependencies and objective mode
        sorted_jobs = self._order_jobs(schedulable_jobs)
        total_work_h = sum(j.duration_h for j in sorted_jobs)

        # 4. Sort candidate instances by priority tier ascending, queue wait ascending, then remaining quota descending
        candidate_instances = sorted(
            normalized_instances,
            key=lambda inst: (inst.account_priority_tier, inst.expected_queue_wait_h, -inst.remaining_quota_h),
        )

        if self.strategy == PackingStrategy.BALANCE:
            plan = self._pack_balance_waterfill(sorted_jobs, candidate_instances, allow_partial=allow_partial)
            if plan is not None and (allow_partial or not plan.unassigned_jobs):
                self._validate_final_plan_deadlines(plan)
                return plan
            if not allow_partial:
                raise QuotaExceededException(
                    f"Heuristic scheduler could not find a placement balancing {len(jobs)} jobs "
                    f"({total_work_h:.2f} worker-hours) within session timeouts and quota safety buffers "
                    f"across {len(instances)} available instances."
                )

        # PackingStrategy.CONCENTRATE:
        # Search minimal active instance count k
        for k in range(1, len(candidate_instances) + 1):
            subset = candidate_instances[:k]
            plan = self._pack_greedy(sorted_jobs, subset, candidate_instances, allow_partial=False)
            if plan is not None and not plan.unassigned_jobs:
                self._validate_final_plan_deadlines(plan)
                return plan

        if allow_partial:
            plan = self._pack_greedy(sorted_jobs, candidate_instances, candidate_instances, allow_partial=True)
            if plan is not None:
                self._validate_final_plan_deadlines(plan)
                return plan

        raise QuotaExceededException(
            f"Heuristic scheduler could not find a placement packing {len(jobs)} jobs "
            f"({total_work_h:.2f} worker-hours) within session timeouts and quota safety buffers."
        )

    def _create_instance_plan(self, inst: Instance) -> InstancePlan:
        num_slots = self.slots_per_device_override or inst.slots_per_device
        slots = [
            DeviceSlot(instance_id=inst.instance_id, device_index=d, slot_index=s)
            for d in range(inst.device_count)
            for s in range(num_slots)
        ]
        eff_setup_h = inst.setup_overhead_h if inst.setup_overhead_h is not None else self.setup_overhead_h
        return InstancePlan(instance=inst, slots=slots, setup_overhead_h=eff_setup_h)

    def _get_account_id(self, inst: Instance) -> str:
        return inst.account_id or inst.instance_id

    def _check_standalone_fit(self, inst: Instance, job: Job) -> bool:
        """Verifies if job can fit on this instance standalone (hardware class, standalone VRAM/RAM)."""
        # Hardware class compatibility
        if job.hardware_class is not None:
            if job.hardware_class.strip().lower() != inst.hardware_class.strip().lower():
                return False

        # Standalone VRAM ceiling (only applies when job requires VRAM)
        if job.vram_gb > 0 and (job.vram_gb + self.safety_vram_margin_gb) > inst.vram_per_device_gb:
            return False

        # Standalone RAM ceiling
        if (job.ram_gb + self.safety_ram_margin_gb) > inst.host_ram_gb:
            return False

        # Standalone output disk ceiling
        if inst.max_output_gb is not None and job.output_gb > inst.max_output_gb:
            return False

        return True

    def _compute_hypothetical_state(
        self,
        ip: InstancePlan,
        candidate_slot: DeviceSlot,
        job: Job,
    ) -> Tuple[Dict[int, float], float, float, float, float]:
        """Calculates hypothetical device loads, makespan, billed quota, CPU ratio, and CPU penalty
        accounting for concurrency slowdown when adding job to candidate_slot.
        """
        inst = ip.instance
        dev_loads: Dict[int, float] = {}

        for d in range(inst.device_count):
            workers = 0
            for s in ip.slots:
                if s.device_index == d:
                    has_jobs = len(s.jobs) > 0 or (s is candidate_slot)
                    if has_jobs:
                        workers += 1

            slowdown = inst.get_concurrency_slowdown(workers)

            d_load = 0.0
            for s in ip.slots:
                if s.device_index == d:
                    s_load = (s.load_h + job.duration_h) if s is candidate_slot else s.load_h
                    d_load = max(d_load, s_load * slowdown)
            dev_loads[d] = d_load

        max_load = max(dev_loads.values(), default=0.0)
        eff_setup_h = ip.setup_overhead_h + max(ip.extra_setup_h, job.extra_setup_h)
        makespan = max_load + (eff_setup_h if max_load > 0 else 0.0)
        billed = inst.debit_rate * makespan

        # Aggregate CPU oversubscription estimate
        peak_cpu = 0.0
        for s in ip.slots:
            slot_cpu = max(s.peak_cpu_cores, job.cpu_cores) if s is candidate_slot else s.peak_cpu_cores
            if len(s.jobs) > 0 or (s is candidate_slot):
                peak_cpu += slot_cpu

        cpu_ratio = peak_cpu / inst.host_cpu_cores if inst.host_cpu_cores > 0 else 1.0
        cpu_penalty = max(0.0, cpu_ratio - 1.0) ** 2

        return dev_loads, makespan, billed, cpu_ratio, cpu_penalty

    def _check_reset_deadline(self, inst: Instance, finish_offset_h: float) -> bool:
        """Returns True if schedule respects quota reset deadline. Fails safe (False) on invalid/stale timestamps."""
        if not (self.enforce_reset_deadline or inst.must_finish_before_reset):
            return True

        if not inst.reset_at:
            # Enforcement requested but reset_at is missing -> Fail safe
            return False

        try:
            reset_dt = datetime.fromisoformat(inst.reset_at.replace("Z", "+00:00"))
            now_dt = datetime.now(timezone.utc)
            hours_to_reset = (reset_dt - now_dt).total_seconds() / 3600.0

            # If reset timestamp has already passed, quota is stale -> Fail safe (unless schedule_across_reset and not must_finish_before_reset)
            if hours_to_reset <= 0:
                if self.schedule_across_reset and not inst.must_finish_before_reset:
                    return True
                return False

            if self.schedule_across_reset and not inst.must_finish_before_reset:
                return True

            # Planned finish offset must not cross the deadline
            if finish_offset_h > hours_to_reset:
                return False

            return True
        except Exception:
            # Malformed timestamp with deadline enforcement requested -> Fail safe
            return False

    def _check_hypothetical_placement_deadlines(
        self,
        candidate_ip: InstancePlan,
        candidate_slot: DeviceSlot,
        job: Job,
        all_plans: List[InstancePlan],
    ) -> bool:
        """Verifies that placing job into candidate_slot does not cause any active instance in the fleet
        (including candidate_ip and already-scheduled downstream dependent instances) to violate its reset deadline.
        Fails safe (returns False) if the placement introduces an instance-level timing cycle or invalid graph.
        """
        # If no instances require deadline enforcement, skip expensive timing calculation
        needs_deadline_check = any(
            self.enforce_reset_deadline or ip.instance.must_finish_before_reset
            for ip in all_plans
            if ip.is_active or ip is candidate_ip
        )
        if not needs_deadline_check:
            return True

        candidate_slot.jobs.append(job)
        candidate_slot.load_h += job.duration_h
        try:
            active = [p for p in all_plans if p.is_active]
            if not active:
                return True
            try:
                _, finish_times = ExecutionPlan(instance_plans=active).instance_schedule_timings()
            except ValueError:
                # Cycle or invalid dependency graph induced by hypothetical placement -> reject placement
                return False

            for p in active:
                finish_offset = finish_times.get(p.instance.instance_id, 0.0)
                if not self._check_reset_deadline(p.instance, finish_offset):
                    return False
            return True
        finally:
            candidate_slot.jobs.pop()
            candidate_slot.load_h -= job.duration_h

    def _validate_final_plan_deadlines(self, plan: ExecutionPlan) -> None:
        """Validates that all active instances in the finalized plan satisfy their quota reset deadlines."""
        if not plan.active_instances:
            return
        _, finish_times = plan.instance_schedule_timings()
        for ip in plan.active_instances:
            inst = ip.instance
            finish_offset = finish_times.get(inst.instance_id, 0.0)
            if not self._check_reset_deadline(inst, finish_offset):
                raise QuotaExceededException(
                    f"Instance '{inst.instance_id}' planned finish offset ({finish_offset:.2f}h) "
                    f"violates quota reset deadline. Reset timestamp is '{inst.reset_at}'."
                )

    def _check_quota_feasibility(
        self,
        candidate_ip: InstancePlan,
        hyp_billed: float,
        hyp_makespan: float,
        all_plans: List[InstancePlan],
        candidate_job: Job,
    ) -> Tuple[bool, float]:
        """Evaluates quota feasibility for placing candidate_job on candidate_ip,
        supporting tail-session overdraft and reset-boundary straddling."""
        inst = candidate_ip.instance
        if inst.debit_rate == 0.0:
            return True, inst.remaining_quota_h
        acc_id = self._get_account_id(inst)
        session_limit = self.max_session_h if self.max_session_h is not None else inst.max_session_h

        if self.schedule_across_reset and inst.reset_at:
            try:
                reset_dt = datetime.fromisoformat(inst.reset_at.replace("Z", "+00:00"))
                now_dt = datetime.now(timezone.utc)
                hours_to_reset = max(0.0, (reset_dt - now_dt).total_seconds() / 3600.0)
            except Exception:
                hours_to_reset = None

            if hours_to_reset is not None:
                active_instances = [p for p in all_plans if p.is_active]
                start_times = {}
                if active_instances:
                    try:
                        start_times, _ = ExecutionPlan(instance_plans=active_instances).instance_schedule_timings()
                    except ValueError:
                        start_times = {}

                cand_start = self._get_candidate_instance_start_offset(candidate_ip, candidate_job, all_plans)
                cand_finish = cand_start + hyp_makespan
                cand_pre_dur = max(0.0, min(cand_finish, hours_to_reset) - min(cand_start, hours_to_reset))
                cand_post_dur = max(0.0, max(cand_finish, hours_to_reset) - max(cand_start, hours_to_reset))
                cand_pre_billed = cand_pre_dur * inst.debit_rate
                cand_post_billed = cand_post_dur * inst.debit_rate

                other_pre_billed = 0.0
                other_post_billed = 0.0
                for other_ip in all_plans:
                    if other_ip is not candidate_ip and self._get_account_id(other_ip.instance) == acc_id and other_ip.is_active:
                        other_start = start_times.get(other_ip.instance.instance_id, 0.0)
                        other_finish = other_start + other_ip.makespan_h
                        o_pre = max(0.0, min(other_finish, hours_to_reset) - min(other_start, hours_to_reset))
                        o_post = max(0.0, max(other_finish, hours_to_reset) - max(other_start, hours_to_reset))
                        other_pre_billed += o_pre * other_ip.instance.debit_rate
                        other_post_billed += o_post * other_ip.instance.debit_rate

                total_pre = other_pre_billed + cand_pre_billed
                total_post = other_post_billed + cand_post_billed

                pre_quota = inst.remaining_quota_h
                post_quota = self.reset_replenished_quota_h

                pre_ok = False
                if cand_pre_dur <= 1e-6:
                    pre_ok = True
                elif (pre_quota - total_pre) >= (self.quota_buffer_h - 1e-6):
                    pre_ok = True
                elif self.allow_tail_overdraft:
                    if (
                        pre_quota > 1e-4
                        and other_pre_billed < (pre_quota - 1e-4)
                        and hyp_makespan <= (session_limit + 1e-6)
                        and total_pre <= (pre_quota + (session_limit * inst.debit_rate) + 1e-6)
                    ):
                        pre_ok = True

                post_ok = False
                if cand_post_dur <= 1e-6:
                    post_ok = True
                elif (post_quota - total_post) >= (self.quota_buffer_h - 1e-6):
                    post_ok = True
                elif self.allow_tail_overdraft:
                    if (
                        post_quota > 1e-4
                        and other_post_billed < (post_quota - 1e-4)
                        and hyp_makespan <= (session_limit + 1e-6)
                        and total_post <= (post_quota + (session_limit * inst.debit_rate) + 1e-6)
                    ):
                        post_ok = True

                if pre_ok and post_ok:
                    combined_rem = (pre_quota - total_pre) + (post_quota - total_post)
                    return True, combined_rem
                return False, 0.0

        # Standard single-epoch accounting
        other_inst_billed = sum(
            other_ip.billed_resource_h
            for other_ip in all_plans
            if other_ip is not candidate_ip and self._get_account_id(other_ip.instance) == acc_id
        )
        total_acc_billed = other_inst_billed + hyp_billed
        post_quota_rem = inst.remaining_quota_h - total_acc_billed

        if post_quota_rem >= (self.quota_buffer_h - 1e-6):
            return True, post_quota_rem

        if self.allow_tail_overdraft:
            if (
                inst.remaining_quota_h > 1e-4
                and other_inst_billed < (inst.remaining_quota_h - 1e-4)
                and hyp_makespan <= (session_limit + 1e-6)
                and total_acc_billed <= (inst.remaining_quota_h + (session_limit * inst.debit_rate) + 1e-6)
            ):
                return True, post_quota_rem

        return False, post_quota_rem

    def _pack_balance_waterfill(
        self,
        sorted_jobs: List[Job],
        instances: List[Instance],
        allow_partial: bool,
    ) -> Optional[ExecutionPlan]:
        instance_plans = [self._create_instance_plan(inst) for inst in instances]
        unassigned_jobs: List[Job] = []

        for job in sorted_jobs:
            candidate_choices: List[Tuple[Any, ...]] = []

            for ip in instance_plans:
                inst = ip.instance
                session_limit = self.max_session_h if self.max_session_h is not None else inst.max_session_h

                # 1. Standalone feasibility check (Hardware class, standalone VRAM/RAM)
                # Does NOT reject jobs that fit sequentially in existing slots!
                if not self._check_standalone_fit(inst, job):
                    continue

                for slot in ip.slots:
                    # 2. Per-slot actual aggregate placement feasibility check
                    if not self._check_hardware_fit(ip, slot, job):
                        continue

                    # Check checkpoint dependency satisfaction
                    if not self._check_dependency_satisfaction(job, ip, slot, instance_plans):
                        continue

                    (
                        hyp_dev_loads,
                        hyp_makespan,
                        hyp_billed,
                        cpu_ratio,
                        cpu_penalty,
                    ) = self._compute_hypothetical_state(ip, slot, job)

                    # Check session cap including setup overhead
                    if hyp_makespan > session_limit:
                        continue

                    # Check reset deadline safely across all active instances (candidate and downstream)
                    if not self._check_hypothetical_placement_deadlines(ip, slot, job, instance_plans):
                        continue

                    # Check account-level shared quota buffer against authoritative pool
                    is_feasible, post_quota_rem = self._check_quota_feasibility(
                        ip, hyp_billed, hyp_makespan, instance_plans, job
                    )
                    if not is_feasible:
                        continue

                    # Scoring based on ObjectiveMode
                    if self.objective == ObjectiveMode.MAXIMIZE_EFFICIENCY:
                        # Prioritize packing into already-active instances & devices to maximize useful work per billed hour
                        current_work = ip.total_work_h
                        new_work = current_work + job.duration_h
                        new_efficiency = (new_work / hyp_billed) if hyp_billed > 0 else (new_work * 1e6)

                        partner_rank = 0 if ip.is_active else 1
                        is_active_device = any(s.load_h > 0 for s in ip.slots if s.device_index == slot.device_index)
                        device_pref = 0 if is_active_device else 1

                        # Sort by: partner_rank, account_priority_tier, -new_efficiency, weighted queue wait, device_pref, cpu_penalty
                        candidate_choices.append((
                            partner_rank,
                            inst.account_priority_tier,
                            -round(new_efficiency, 4),
                            round(self.queue_wait_penalty_weight * inst.expected_queue_wait_h, 3),
                            device_pref,
                            round(self.cpu_penalty_weight * cpu_penalty, 3),
                            ip,
                            slot,
                        ))
                    else:
                        # COMPLETE_ALL & MAXIMIZE_WORK:
                        # Priority 1: Fill an idle partner device or empty concurrent slot on an already-active instance
                        currently_active = ip.is_active
                        is_filling_idle = currently_active and slot.load_h == 0 and any(s.load_h > 0 for s in ip.slots)
                        partner_rank = 0 if is_filling_idle else 1

                        # Priority 2: Direct work to lower priority tier and higher effective remaining quota (penalized by queue wait)
                        effective_quota_bin = -round(
                            post_quota_rem - (self.queue_wait_penalty_weight * inst.expected_queue_wait_h),
                            2,
                        )

                        # Priority 3: Normalized device imbalance + dimensionless CPU contention penalty
                        dev_loads = list(hyp_dev_loads.values())
                        hyp_imbalance = max(dev_loads) - min(dev_loads)
                        max_l = max(dev_loads) if dev_loads else 1.0
                        norm_imbalance = hyp_imbalance / max(1.0, max_l)
                        score = norm_imbalance + self.cpu_penalty_weight * cpu_penalty

                        candidate_choices.append((
                            partner_rank,
                            inst.account_priority_tier,
                            effective_quota_bin,
                            round(score, 4),
                            ip,
                            slot,
                        ))

            if candidate_choices:
                candidate_choices.sort(key=lambda item: item[:-2])
                *_, chosen_ip, chosen_slot = candidate_choices[0]
                chosen_slot.assign(job)
            else:
                if not allow_partial:
                    return None
                job.metadata["unassigned_reason"] = (
                    "Exceeds session max, reset window, hardware compatibility, or quota safety buffer"
                )
                unassigned_jobs.append(job)

        return ExecutionPlan(instance_plans=instance_plans, unassigned_jobs=unassigned_jobs)

    def _pack_greedy(
        self,
        sorted_jobs: List[Job],
        active_instances: List[Instance],
        all_instances: List[Instance],
        allow_partial: bool,
    ) -> Optional[ExecutionPlan]:
        active_plans = [self._create_instance_plan(inst) for inst in active_instances]
        unassigned_jobs: List[Job] = []

        for job in sorted_jobs:
            best_slot: Optional[Tuple[Tuple[int, float], InstancePlan, DeviceSlot]] = None

            for ip in active_plans:
                inst = ip.instance
                session_limit = self.max_session_h if self.max_session_h is not None else inst.max_session_h

                if not self._check_standalone_fit(inst, job):
                    continue

                for slot in ip.slots:
                    if not self._check_hardware_fit(ip, slot, job):
                        continue

                    # Check checkpoint dependency satisfaction
                    if not self._check_dependency_satisfaction(job, ip, slot, active_plans):
                        continue

                    (
                        hyp_dev_loads,
                        hyp_makespan,
                        hyp_billed,
                        cpu_ratio,
                        cpu_penalty,
                    ) = self._compute_hypothetical_state(ip, slot, job)

                    # Check session cap including setup overhead
                    if hyp_makespan > session_limit:
                        continue

                    # Check reset deadline safely across all active instances (candidate and downstream)
                    if not self._check_hypothetical_placement_deadlines(ip, slot, job, active_plans):
                        continue

                    is_feasible, post_quota_rem = self._check_quota_feasibility(
                        ip, hyp_billed, hyp_makespan, active_plans, job
                    )
                    if not is_feasible:
                        continue

                    norm_slot_load = slot.load_h / max(1.0, session_limit)
                    queue_norm = self.queue_wait_penalty_weight * (inst.expected_queue_wait_h / max(1.0, session_limit))
                    slot_score = (
                        inst.account_priority_tier,
                        norm_slot_load + self.cpu_penalty_weight * cpu_penalty + queue_norm,
                    )
                    if best_slot is None or slot_score < best_slot[0]:
                        best_slot = (slot_score, ip, slot)

            if best_slot is not None:
                _, chosen_ip, chosen_slot = best_slot
                chosen_slot.assign(job)
            else:
                if not allow_partial:
                    return None
                job.metadata["unassigned_reason"] = "Cannot fit into active instance budget"
                unassigned_jobs.append(job)

        all_plans = list(active_plans)
        active_ids = {inst.instance_id for inst in active_instances}
        for inst in all_instances:
            if inst.instance_id not in active_ids:
                all_plans.append(self._create_instance_plan(inst))

        return ExecutionPlan(instance_plans=all_plans, unassigned_jobs=unassigned_jobs)

    def _check_hardware_fit(self, ip: InstancePlan, candidate_slot: DeviceSlot, job: Job) -> bool:
        """
        Verifies actual hardware feasibility for placing job into candidate_slot:
        1. Hardware class: Must match instance hardware_class if job specifies one.
        2. VRAM: Per-device peak VRAM across concurrent slots on candidate device + safety margin <= capacity.
        3. Host RAM: Sum of peak RAM across slots (accounting for sequential execution within candidate slot).
        4. Host CPU: Sum of peak CPU demand across active slots, with optional emergency ratio check.
        """
        inst = ip.instance

        # 1. Hardware class compatibility
        if job.hardware_class is not None:
            if job.hardware_class.strip().lower() != inst.hardware_class.strip().lower():
                return False

        # 2. Device-specific VRAM constraint (only applies when job or device has VRAM demand)
        if job.vram_gb > 0:
            current_dev_vram = 0.0
            for s in ip.slots:
                if s.device_index == candidate_slot.device_index:
                    slot_vram = max(s.peak_vram_gb, job.vram_gb) if s is candidate_slot else s.peak_vram_gb
                    current_dev_vram += slot_vram

            if (current_dev_vram + self.safety_vram_margin_gb) > inst.vram_per_device_gb:
                return False

        # 3. Host-level RAM constraint (Within candidate_slot, jobs run sequentially: max(peak, job))
        current_host_ram = 0.0
        for s in ip.slots:
            slot_ram = max(s.peak_ram_gb, job.ram_gb) if s is candidate_slot else s.peak_ram_gb
            current_host_ram += slot_ram

        if (current_host_ram + self.safety_ram_margin_gb) > inst.host_ram_gb:
            return False

        # 4. Output disk ceiling
        if inst.max_output_gb is not None and (ip.total_output_gb + job.output_gb) > inst.max_output_gb:
            return False

        # 5. Host-level CPU constraint
        current_host_cpu = 0.0
        for s in ip.slots:
            slot_cpu = max(s.peak_cpu_cores, job.cpu_cores) if s is candidate_slot else s.peak_cpu_cores
            if len(s.jobs) > 0 or (s is candidate_slot):
                current_host_cpu += slot_cpu

        emergency_ratio = inst.max_cpu_oversubscription_ratio or self.max_cpu_oversubscription_ratio
        if emergency_ratio is not None and emergency_ratio > 0:
            if current_host_cpu > (inst.host_cpu_cores * emergency_ratio):
                return False

        return True
