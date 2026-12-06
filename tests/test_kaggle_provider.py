"""Offline unit tests for optional Kaggle provider helpers (zero network calls)."""

import datetime as dt
import json
import zipfile
from types import SimpleNamespace

import pytest

from accelpack.providers.kaggle import (
    DEFAULT_T4X2_WORKER_ENV,
    atomic_write_text,
    build_kaggle_instances,
    cancel_queued_kernel,
    discover_env_tokens,
    fetch_quota_statistics,
    parse_duration_seconds,
    parse_quota_statistics,
    prune_thin_artifacts,
    recommend_packing_granularity,
    retry_with_backoff,
    verify_archive_members,
)


def test_parse_duration_seconds_handles_malformed_kaggle_strings():
    assert parse_duration_seconds(21600) == pytest.approx(21600.0)
    assert parse_duration_seconds(dt.timedelta(hours=6)) == pytest.approx(21600.0)
    assert parse_duration_seconds("21600s") == pytest.approx(21600.0)
    assert parse_duration_seconds("16105.650712s") == pytest.approx(16105.650712)
    assert parse_duration_seconds("16105.650712.0s") == pytest.approx(16105.650712)

    with pytest.raises(ValueError):
        parse_duration_seconds(-5)
    with pytest.raises(ValueError):
        parse_duration_seconds("bad_value")


def test_parse_quota_statistics_dynamic_weekly_caps():
    stats_6h = {
        "totalTimeAllowed": "21600s",
        "timeUsed": "16105.650712.0s",
        "nextRefreshTime": "2026-12-12T00:00:00Z",
    }
    snap_6h = parse_quota_statistics(stats_6h, account_id="acct_a")
    assert snap_6h.total_h == pytest.approx(6.0)
    assert snap_6h.used_h == pytest.approx(16105.650712 / 3600.0)
    assert snap_6h.remaining_h == pytest.approx(6.0 - (16105.650712 / 3600.0))
    assert snap_6h.reset_at == "2026-12-12T00:00:00Z"

    stats_30h = {
        "total_time_allowed": "108000s",
        "time_used": "36000s",
    }
    snap_30h = parse_quota_statistics(stats_30h, account_id="acct_b")
    assert snap_30h.total_h == pytest.approx(30.0)
    assert snap_30h.remaining_h == pytest.approx(20.0)


def test_discover_env_tokens_and_build_instances():
    env = {
        "KAGGLE_TOKEN_ALPHA": "tok_a",
        "KAGGLE_TOKEN_BETA": "tok_b",
        "KAGGLE_TOKEN_EMPTY": "  ",
        "OTHER_VAR": "ignored",
    }
    tokens = discover_env_tokens(environ=env)
    assert tokens == {"alpha": "tok_a", "beta": "tok_b"}

    snaps = [
        parse_quota_statistics({"totalTimeAllowed": "21600s", "timeUsed": "0s"}, account_id="alpha"),
        parse_quota_statistics({"totalTimeAllowed": "21600s", "timeUsed": "3600s"}, account_id="beta"),
    ]
    instances = build_kaggle_instances(
        snaps,
        expected_queue_wait_by_account={"alpha": 0.01, "beta": 9.0},
        tier_threshold_h=1.0,
        include_cpu_pool=True,
    )
    assert len(instances) == 3
    alpha, beta, cpu = instances
    assert alpha.account_priority_tier == 0
    assert beta.account_priority_tier == 1
    assert beta.remaining_quota_h == pytest.approx(5.0)
    assert cpu.debit_rate == 0.0
    assert cpu.hardware_class == "cpu"
    assert DEFAULT_T4X2_WORKER_ENV["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"


def test_recommend_packing_granularity():
    assert recommend_packing_granularity(4) == "arm"
    assert recommend_packing_granularity(6) == "arm"
    assert recommend_packing_granularity(7) == "task"


def test_retry_with_backoff_retries_transient_and_stops_on_429():
    delays = []
    attempts = {"count": 0}

    def flaky_call():
        attempts["count"] += 1
        if attempts["count"] < 3:
            err = RuntimeError("HTTP 503 Service Unavailable")
            err.status_code = 503  # type: ignore[attr-defined]
            raise err
        return "ok"

    assert retry_with_backoff(flaky_call, sleep_fn=delays.append) == "ok"
    assert delays == [1.0, 2.0]

    rate_limit_attempts = {"count": 0}

    def rate_limited_call():
        rate_limit_attempts["count"] += 1
        err = RuntimeError("429 Too Many Requests")
        err.status_code = 429  # type: ignore[attr-defined]
        raise err

    with pytest.raises(RuntimeError):
        retry_with_backoff(rate_limited_call, sleep_fn=delays.append)
    assert rate_limit_attempts["count"] == 1


def test_atomic_write_verify_archive_and_prune_thin_artifacts(tmp_path):
    status_path = tmp_path / "STATUS.md"
    atomic_write_text(status_path, "# Status\nOK\n")
    assert status_path.read_text(encoding="utf-8") == "# Status\nOK\n"
    assert [p.name for p in tmp_path.iterdir()] == ["STATUS.md"]

    zip_path = tmp_path / "outputs.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("run/metrics.json", '{"loss": 0.1}')
        zf.writestr("run/empty.csv", "")

    ok, missing = verify_archive_members(zip_path, ["metrics.json"])
    assert ok is True
    assert missing == []

    ok2, missing2 = verify_archive_members(zip_path, ["metrics.json", "empty.csv", "missing.txt"])
    assert ok2 is False
    assert missing2 == ["empty.csv", "missing.txt"]

    run_dir = tmp_path / "run_cache"
    run_dir.mkdir()
    (run_dir / "metrics.json").write_text('{"ok": true}', encoding="utf-8")
    (run_dir / "model.pt").write_bytes(b"0" * 1024)
    (run_dir / "weights.h5").write_bytes(b"1" * 2048)

    dry_summary = prune_thin_artifacts(run_dir, dry_run=True)
    assert dry_summary["pruned_count"] == 2
    assert (run_dir / "model.pt").exists()

    summary = prune_thin_artifacts(run_dir, dry_run=False)
    assert summary["kept_count"] == 1
    assert summary["pruned_count"] == 2
    assert summary["pruned_bytes"] == 3072
    assert not (run_dir / "model.pt").exists()
    assert not (run_dir / "weights.h5").exists()
    assert (run_dir / "metrics.json").exists()
    index_data = json.loads((run_dir / "artifact_index.json").read_text(encoding="utf-8"))
    assert index_data["pruned_count"] == 2


def test_mocked_kagglesdk_wrappers():
    captured = {}

    class FakeKernelApiClient:
        def get_accelerator_quota_statistics(self, accelerator="GPU"):
            captured["quota_acc"] = accelerator
            return {
                "totalTimeAllowed": "21600s",
                "timeUsed": "3600s",
                "nextRefreshTime": "2026-12-12T00:00:00Z",
            }

        def delete_kernel(self, req):
            captured["delete_req"] = req
            return {"status": "deleted"}

    fake_client = SimpleNamespace(
        kernels=SimpleNamespace(kernel_api_client=FakeKernelApiClient())
    )
    snap = fetch_quota_statistics("fake_tok", account_id="acct_x", client=fake_client)
    assert captured["quota_acc"] == "GPU"
    assert snap.total_h == pytest.approx(6.0)
    assert snap.remaining_h == pytest.approx(5.0)

    res = cancel_queued_kernel("fake_tok", "acct_x", "slug-1", client=fake_client)
    assert res == {"status": "deleted"}
    assert captured["delete_req"] is not None
