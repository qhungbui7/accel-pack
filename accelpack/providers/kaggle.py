"""Optional Kaggle provider helpers for AccelPack.

Designed with zero required third-party dependencies: parsing, token discovery,
instance construction, atomic status I/O, archive verification, thin-cache pruning,
and backoff logic use only Python stdlib. Optional ``kagglesdk`` calls are
lazily imported only when interacting with live Kaggle APIs.
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import json
import math
import os
import re
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar

from accelpack.models import Instance

T = TypeVar("T")

# Standard worker environment defaults for Kaggle T4 x2 (4 host vCPUs).
# Prevents PyTorch/OpenBLAS/JAX from spawning competing thread pools or
# preallocating full GPU VRAM across concurrent device workers.
DEFAULT_T4X2_WORKER_ENV: Dict[str, str] = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
}


@dataclass
class KaggleQuotaSnapshot:
    """Normalized quota balance parsed from Kaggle quota statistics."""

    account_id: str
    accelerator: str
    total_h: float
    used_h: float
    remaining_h: float
    reset_at: Optional[str] = None
    raw_payload: Dict[str, Any] = field(default_factory=dict)


def parse_duration_seconds(raw: Any) -> float:
    """Parses Kaggle duration payloads into finite non-negative seconds.

    Handles ints, floats, ``datetime.timedelta``, standard protobuf strings like
    ``"21600s"`` or ``"16105.650712s"``, and malformed double-decimal strings
    observed from Kaggle's quota API such as ``"16105.650712.0s"``.
    """
    if raw is None or isinstance(raw, bool):
        raise ValueError(f"Unsupported duration value: {raw!r}")

    if isinstance(raw, dt.timedelta):
        secs = raw.total_seconds()
    elif isinstance(raw, (int, float)):
        secs = float(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            raise ValueError("Duration string cannot be empty.")
        if text[-1].lower() == "s":
            text = text[:-1].strip()
        if not re.fullmatch(r"[+-]?\d+(?:\.\d+)*", text):
            raise ValueError(f"Unparseable duration string: {raw!r}")
        if text.count(".") > 1:
            parts = text.split(".")
            text = f"{parts[0]}.{parts[1]}"
        secs = float(text)
    else:
        raise ValueError(f"Unsupported duration type: {type(raw).__name__}")

    if not math.isfinite(secs) or secs < 0:
        raise ValueError(f"Duration seconds must be finite and >= 0, got {secs}")
    return secs


def _first_present(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def parse_quota_statistics(
    stats: Mapping[str, Any],
    account_id: str,
    accelerator: str = "GPU",
) -> KaggleQuotaSnapshot:
    """Parses live Kaggle accelerator quota statistics without hardcoding 30h."""
    total_raw = _first_present(stats, ("totalTimeAllowed", "total_time_allowed"))
    used_raw = _first_present(stats, ("timeUsed", "time_used"), 0.0)
    reset_raw = _first_present(stats, ("nextRefreshTime", "next_refresh_time"))

    if total_raw is None:
        raise ValueError("Quota statistics missing 'totalTimeAllowed' / 'total_time_allowed'.")

    total_h = parse_duration_seconds(total_raw) / 3600.0
    used_h = parse_duration_seconds(used_raw) / 3600.0
    remaining_h = max(0.0, total_h - used_h)
    reset_at = str(reset_raw) if reset_raw is not None else None

    return KaggleQuotaSnapshot(
        account_id=account_id,
        accelerator=accelerator,
        total_h=total_h,
        used_h=used_h,
        remaining_h=remaining_h,
        reset_at=reset_at,
        raw_payload=dict(stats),
    )


def discover_env_tokens(
    environ: Optional[Mapping[str, str]] = None,
    prefix: str = "KAGGLE_TOKEN_",
) -> Dict[str, str]:
    """Discovers Kaggle API tokens from environment variables without writing tokens to disk."""
    env = os.environ if environ is None else environ
    discovered: Dict[str, str] = {}
    for key in sorted(env.keys()):
        if key.startswith(prefix):
            suffix = key[len(prefix):].strip().lower()
            val = str(env[key]).strip()
            if suffix and val:
                discovered[suffix] = val
    return discovered


def build_kaggle_instances(
    snapshots: Sequence[KaggleQuotaSnapshot],
    *,
    hardware_class: str = "nvidia_t4",
    device_count: int = 2,
    vram_per_device_gb: float = 15.0,
    host_ram_gb: float = 29.0,
    host_cpu_cores: float = 4.0,
    slots_per_device: int = 2,
    max_session_h: float = 12.0,
    max_output_gb: float = 19.5,
    expected_queue_wait_by_account: Optional[Mapping[str, float]] = None,
    tier_threshold_h: Optional[float] = None,
    include_cpu_pool: bool = False,
    cpu_pool_account_id: str = "kaggle_cpu_pool",
    cpu_pool_max_session_h: float = 12.0,
) -> List[Instance]:
    """Converts KaggleQuotaSnapshot entries into AccelPack Instance objects."""
    wait_map = expected_queue_wait_by_account or {}
    instances: List[Instance] = []

    for snap in snapshots:
        wait_h = float(wait_map.get(snap.account_id, 0.0))
        tier = 1 if (tier_threshold_h is not None and wait_h > tier_threshold_h) else 0
        instances.append(
            Instance(
                instance_id=f"{snap.account_id}_{hardware_class}",
                account_id=snap.account_id,
                device_count=device_count,
                remaining_quota_h=snap.remaining_h,
                max_session_h=max_session_h,
                vram_per_device_gb=vram_per_device_gb,
                host_ram_gb=host_ram_gb,
                host_cpu_cores=host_cpu_cores,
                slots_per_device=slots_per_device,
                debit_rate=1.0,
                reset_at=snap.reset_at,
                hardware_class=hardware_class,
                expected_queue_wait_h=wait_h,
                account_priority_tier=tier,
                max_output_gb=max_output_gb,
                metadata={
                    "provider": "kaggle",
                    "accelerator": snap.accelerator,
                    "weekly_quota_cap_h": round(snap.total_h, 4),
                    "used_quota_h": round(snap.used_h, 4),
                },
            )
        )

    if include_cpu_pool:
        instances.append(
            Instance(
                instance_id=cpu_pool_account_id,
                account_id=cpu_pool_account_id,
                device_count=1,
                remaining_quota_h=0.0,
                max_session_h=cpu_pool_max_session_h,
                vram_per_device_gb=0.0,
                host_ram_gb=host_ram_gb,
                host_cpu_cores=host_cpu_cores,
                slots_per_device=1,
                debit_rate=0.0,
                hardware_class="cpu",
                max_output_gb=max_output_gb,
                metadata={
                    "provider": "kaggle",
                    "accelerator": "CPU",
                    "free_tier": True,
                },
            )
        )

    return instances


def recommend_packing_granularity(num_jobs: int, threshold: int = 6) -> str:
    """Recommends container packing granularity ('arm' vs 'task') for small vs large sweeps."""
    return "arm" if num_jobs <= threshold else "task"


def _extract_http_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "status", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        for attr in ("status_code", "status"):
            val = getattr(resp, attr, None)
            if isinstance(val, int):
                return val
    match = re.search(r"\b(429|403|5\d\d)\b", str(exc))
    if match:
        return int(match.group(1))
    return None


def retry_with_backoff(
    fn: Callable[[], T],
    *,
    max_attempts: int = 4,
    base_delay_s: float = 1.0,
    max_delay_s: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    non_retryable_status_codes: Sequence[int] = (429,),
) -> T:
    """Executes ``fn`` with exponential backoff on transient failures.

    Never retries HTTP 429 (or other configured ``non_retryable_status_codes``) so
    already-accepted kernel launches are never duplicated.
    """
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be >= 1, got {max_attempts}")

    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            status = _extract_http_status_code(exc)
            if status in non_retryable_status_codes or attempt >= max_attempts:
                raise
            delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            sleep_fn(delay)


def atomic_write_text(target_path: Path | str, text: str) -> None:
    """Atomically writes text to ``target_path`` using a PID-scoped temporary file."""
    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def verify_archive_members(
    archive_path: Path | str,
    required_members: Sequence[str],
    min_bytes: int = 1,
) -> Tuple[bool, List[str]]:
    """Verifies that a downloaded ZIP archive contains all required non-empty members."""
    path = Path(archive_path)
    if not path.exists():
        return False, list(required_members)

    try:
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
    except (zipfile.BadZipFile, OSError):
        return False, list(required_members)

    missing: List[str] = []
    for req in required_members:
        norm_req = req.lstrip("./")
        matched = False
        for info in infos:
            name = info.filename.lstrip("./")
            if name == norm_req or ("/" not in norm_req and Path(name).name == norm_req):
                if info.file_size >= min_bytes:
                    matched = True
                    break
        if not matched:
            missing.append(req)

    return len(missing) == 0, missing


def _matches_any(rel_path: str, patterns: Iterable[str]) -> bool:
    name = Path(rel_path).name
    return any(fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(name, pat) for pat in patterns)


def prune_thin_artifacts(
    run_dir: Path | str,
    *,
    keep_globs: Sequence[str] = ("*.json", "*.csv", "*.md", "*.log", "*.txt"),
    drop_globs: Sequence[str] = ("*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.h5", "*.hdf5", "*.npz", "*.npy"),
    index_filename: str = "artifact_index.json",
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Prunes heavy binary checkpoints in ``run_dir`` while keeping metrics and writing an index."""
    root = Path(run_dir)
    if not root.exists():
        raise FileNotFoundError(f"Run directory does not exist: {root}")

    entries: List[Dict[str, Any]] = []
    kept_bytes = 0
    pruned_bytes = 0
    kept_count = 0
    pruned_count = 0

    for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = file_path.relative_to(root).as_posix()
        if rel == index_filename:
            continue
        size = file_path.stat().st_size
        should_keep = _matches_any(rel, keep_globs)
        should_drop = (not should_keep) and _matches_any(rel, drop_globs)

        if should_drop:
            status = "would_prune" if dry_run else "pruned"
            if not dry_run:
                file_path.unlink()
            pruned_bytes += size
            pruned_count += 1
        else:
            status = "kept"
            kept_bytes += size
            kept_count += 1

        entries.append({"path": rel, "bytes": size, "status": status})

    summary: Dict[str, Any] = {
        "run_dir": str(root),
        "dry_run": dry_run,
        "kept_count": kept_count,
        "pruned_count": pruned_count,
        "kept_bytes": kept_bytes,
        "pruned_bytes": pruned_bytes,
        "files": entries,
    }
    atomic_write_text(root / index_filename, json.dumps(summary, indent=2))
    return summary


def _build_kaggle_client(api_token: str) -> Any:
    try:
        import kagglesdk  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "kagglesdk is required only for live Kaggle API calls. "
            "Install kagglesdk or pass a mock client for offline usage."
        ) from exc
    return kagglesdk.KaggleClient(api_token=api_token)


def fetch_quota_statistics(
    api_token: str,
    account_id: str,
    accelerator: str = "GPU",
    client: Any = None,
) -> KaggleQuotaSnapshot:
    """Fetches and parses live Kaggle accelerator quota statistics."""
    active_client = client if client is not None else _build_kaggle_client(api_token)
    raw = active_client.kernels.kernel_api_client.get_accelerator_quota_statistics(accelerator=accelerator)
    if hasattr(raw, "to_dict"):
        payload = raw.to_dict()
    elif isinstance(raw, Mapping):
        payload = dict(raw)
    else:
        payload = {
            "totalTimeAllowed": getattr(raw, "total_time_allowed", getattr(raw, "totalTimeAllowed", None)),
            "timeUsed": getattr(raw, "time_used", getattr(raw, "timeUsed", 0.0)),
            "nextRefreshTime": getattr(raw, "next_refresh_time", getattr(raw, "nextRefreshTime", None)),
        }
    return parse_quota_statistics(payload, account_id=account_id, accelerator=accelerator)


def cancel_queued_kernel(
    api_token: str,
    user_name: str,
    kernel_slug: str,
    client: Any = None,
) -> Dict[str, Any]:
    """Cancels/deletes a queued or stuck Kaggle kernel session via ApiDeleteKernelRequest."""
    active_client = client if client is not None else _build_kaggle_client(api_token)
    req: Any
    try:
        from kagglesdk.kernels.types.kernels_api_service import ApiDeleteKernelRequest  # type: ignore

        req = ApiDeleteKernelRequest(user_name=user_name, kernel_slug=kernel_slug)
    except ImportError:
        req = {"user_name": user_name, "kernel_slug": kernel_slug}

    resp = active_client.kernels.kernel_api_client.delete_kernel(req)
    if hasattr(resp, "to_dict"):
        return dict(resp.to_dict())
    if isinstance(resp, Mapping):
        return dict(resp)
    return {"cancelled": True, "user_name": user_name, "kernel_slug": kernel_slug}
