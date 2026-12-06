"""Unit tests for queue-latency awareness, priority tiers, free CPU pools, and output disk caps."""

from datetime import datetime, timedelta, timezone

import pytest

from accelpack.models import Instance, Job, ObjectiveMode, PackingStrategy
from accelpack.preflight import PreflightValidator
from accelpack.reconciliation import ExecutionReconciler
from accelpack.scheduler import AccelPackScheduler, QuotaExceededException


def test_free_cpu_pool_prerequisite_dag_and_zero_gpu_billing():
    cpu_pool = Instance(
        instance_id="cpu_preextract",
        account_id="cpu_preextract",
        device_count=1,
        remaining_quota_h=0.0,
        max_session_h=12.0,
        vram_per_device_gb=0.0,
        host_ram_gb=29.0,
        host_cpu_cores=4.0,
        slots_per_device=1,
        debit_rate=0.0,
        hardware_class="cpu",
    )
    gpu_node = Instance(
        instance_id="gpu_worker",
        account_id="gpu_acct",
        device_count=2,
        remaining_quota_h=10.0,
        max_session_h=12.0,
        vram_per_device_gb=15.0,
        host_ram_gb=29.0,
        host_cpu_cores=4.0,
        slots_per_device=1,
        debit_rate=1.0,
        hardware_class="nvidia_t4",
    )
    jobs = [
        Job(
            job_id="preextract",
            duration_h=1.0,
            vram_gb=0.0,
            ram_gb=6.0,
            cpu_cores=4.0,
            hardware_class="cpu",
        ),
        Job(
            job_id="train_after_cpu",
            duration_h=2.0,
            vram_gb=6.0,
            ram_gb=6.0,
            cpu_cores=2.0,
            hardware_class="nvidia_t4",
            depends_on="preextract",
            extra_setup_h=0.05,
        ),
    ]

    report = PreflightValidator(min_quota_buffer_h=2.0).validate(jobs, [cpu_pool, gpu_node])
    assert report.passed
    assert all(issue.code != "QUOTA_BUFFER_EXHAUSTED" for issue in report.issues)

    plan = AccelPackScheduler(quota_buffer_h=2.0, setup_overhead_h=0.10).schedule(
        jobs, [cpu_pool, gpu_node]
    )
    cpu_ip = next(ip for ip in plan.active_instances if ip.instance.instance_id == "cpu_preextract")
    gpu_ip = next(ip for ip in plan.active_instances if ip.instance.instance_id == "gpu_worker")

    assert cpu_ip.billed_resource_h == pytest.approx(0.0)
    assert gpu_ip.makespan_h == pytest.approx(2.15)
    assert gpu_ip.billed_resource_h == pytest.approx(2.15)
    assert plan.total_billed_resource_h == pytest.approx(2.15)

    starts, finishes = plan.instance_schedule_timings()
    assert starts["cpu_preextract"] == pytest.approx(0.0)
    assert finishes["cpu_preextract"] == pytest.approx(1.10)
    assert starts["gpu_worker"] == pytest.approx(1.10)
    assert finishes["gpu_worker"] == pytest.approx(3.25)


def test_output_disk_limit_in_preflight_and_scheduler():
    node = Instance(
        instance_id="disk_capped",
        remaining_quota_h=20.0,
        max_output_gb=19.5,
        slots_per_device=1,
    )
    oversize_job = Job(job_id="too_big", duration_h=1.0, output_gb=25.0)
    report = PreflightValidator().validate([oversize_job], [node])
    assert not report.passed
    assert any(i.code == "JOB_EXCEEDS_OUTPUT_DISK" for i in report.blockers)

    with pytest.raises(QuotaExceededException):
        AccelPackScheduler().schedule([oversize_job], [node])

    # Cumulative output across two jobs on one instance should spill to second instance
    node2 = Instance(
        instance_id="disk_capped_2",
        remaining_quota_h=20.0,
        max_output_gb=19.5,
        slots_per_device=1,
    )
    j1 = Job(job_id="out_a", duration_h=1.0, output_gb=12.0)
    j2 = Job(job_id="out_b", duration_h=1.0, output_gb=12.0)
    plan = AccelPackScheduler(strategy=PackingStrategy.CONCENTRATE).schedule([j1, j2], [node, node2])
    assert len(plan.active_instances) == 2
    assert all(ip.total_output_gb <= 19.5 for ip in plan.active_instances)


def test_instance_setup_overhead_override_and_extra_setup():
    inst = Instance(
        instance_id="slow_boot",
        remaining_quota_h=20.0,
        setup_overhead_h=0.25,
    )
    job = Job(job_id="j1", duration_h=1.0, extra_setup_h=0.15)
    plan = AccelPackScheduler(setup_overhead_h=0.10).schedule([job], [inst])
    ip = plan.active_instances[0]
    assert ip.setup_overhead_h == pytest.approx(0.25)
    assert ip.extra_setup_h == pytest.approx(0.15)
    assert ip.makespan_h == pytest.approx(1.40)


def test_queue_wait_and_priority_tier_routing_and_timings():
    fast_primary = Instance(
        instance_id="primary_fast",
        account_id="primary_fast",
        remaining_quota_h=6.0,
        expected_queue_wait_h=0.005,
        account_priority_tier=0,
    )
    slow_secondary = Instance(
        instance_id="secondary_slow",
        account_id="secondary_slow",
        remaining_quota_h=6.0,
        expected_queue_wait_h=9.0,
        account_priority_tier=1,
    )
    job = Job(job_id="critical_train", duration_h=2.0)

    for strategy in (PackingStrategy.BALANCE, PackingStrategy.CONCENTRATE):
        plan = AccelPackScheduler(strategy=strategy, quota_buffer_h=1.0).schedule(
            [job], [slow_secondary, fast_primary]
        )
        assert len(plan.active_instances) == 1
        assert plan.active_instances[0].instance.instance_id == "primary_fast"
        assert plan.global_makespan_h == pytest.approx(2.105)
        # Queue wait does not consume billed GPU quota
        assert plan.total_billed_resource_h == pytest.approx(2.10)

    # Also test MAXIMIZE_EFFICIENCY prefers fast tier-0 account
    eff_plan = AccelPackScheduler(
        strategy=PackingStrategy.BALANCE,
        objective=ObjectiveMode.MAXIMIZE_EFFICIENCY,
        quota_buffer_h=1.0,
    ).schedule([job], [slow_secondary, fast_primary])
    assert eff_plan.active_instances[0].instance.instance_id == "primary_fast"


def test_queue_wait_enforced_against_reset_deadline():
    soon_reset = (datetime.now(timezone.utc) + timedelta(hours=3.0)).isoformat()
    slow_node = Instance(
        instance_id="slow_node",
        remaining_quota_h=10.0,
        expected_queue_wait_h=2.5,
        reset_at=soon_reset,
        must_finish_before_reset=True,
    )
    job = Job(job_id="misses_reset_due_to_queue", duration_h=1.0)
    with pytest.raises(QuotaExceededException):
        AccelPackScheduler(enforce_reset_deadline=True).schedule([job], [slow_node])


def test_reconciler_queue_wait_ema_and_instance_calibration(tmp_path):
    hist_path = tmp_path / "history.json"
    reconciler = ExecutionReconciler(history_file=hist_path, learning_rate=0.5)

    reconciler.record_job(
        job_id="run_a",
        env_id="emg2pose",
        model="tds",
        steps=1000,
        predicted_duration_h=1.0,
        actual_duration_h=1.0,
        success=True,
        instance_id="acct_slow_t4x2",
        account_id="acct_slow",
        submitted_utc="2026-12-06T00:00:00Z",
        started_utc="2026-12-06T08:00:00Z",
    )
    reconciler.record_job(
        job_id="run_b",
        env_id="emg2pose",
        model="tds",
        steps=1000,
        predicted_duration_h=1.0,
        actual_duration_h=1.0,
        success=True,
        instance_id="acct_slow_t4x2",
        account_id="acct_slow",
        queue_wait_h=10.0,
    )
    reconciler.record_job(
        job_id="run_c",
        env_id="emg2pose",
        model="tds",
        steps=1000,
        predicted_duration_h=1.0,
        actual_duration_h=1.0,
        success=True,
        instance_id="acct_fast_t4x2",
        account_id="acct_fast",
        queue_wait_h=0.01,
    )

    reloaded = ExecutionReconciler(history_file=hist_path, learning_rate=0.5)
    assert reloaded.get_account_queue_wait_h("acct_slow") == pytest.approx(9.0)
    assert reloaded.get_account_queue_wait_h("acct_fast") == pytest.approx(0.01)
    assert reloaded.get_account_queue_wait_h("unseen") is None

    raw_instances = [
        Instance(instance_id="acct_slow_t4x2", account_id="acct_slow"),
        Instance(instance_id="acct_fast_t4x2", account_id="acct_fast"),
    ]
    calibrated = reloaded.calibrate_instances_queue_wait(raw_instances, tier_threshold_h=1.0)
    assert calibrated[0].expected_queue_wait_h == pytest.approx(9.0)
    assert calibrated[0].account_priority_tier == 1
    assert calibrated[1].expected_queue_wait_h == pytest.approx(0.01)
    assert calibrated[1].account_priority_tier == 0
