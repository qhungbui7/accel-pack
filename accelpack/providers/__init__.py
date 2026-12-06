"""Optional cloud/compute provider adapters for AccelPack.

All provider adapters keep core AccelPack zero-dependency: optional SDK imports
are deferred to live API call sites so offline scheduling and parsing remain pure stdlib.
"""

from accelpack.providers.kaggle import (
    DEFAULT_T4X2_WORKER_ENV,
    KaggleQuotaSnapshot,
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

__all__ = [
    "DEFAULT_T4X2_WORKER_ENV",
    "KaggleQuotaSnapshot",
    "atomic_write_text",
    "build_kaggle_instances",
    "cancel_queued_kernel",
    "discover_env_tokens",
    "fetch_quota_statistics",
    "parse_duration_seconds",
    "parse_quota_statistics",
    "prune_thin_artifacts",
    "recommend_packing_granularity",
    "retry_with_backoff",
    "verify_archive_members",
]
