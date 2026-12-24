"""MIT Critical Data Harness (mcharness).

Deep benchmark isolation, fail-closed DUA egress enforcement, host-side
interception, token-level prompt-injection separation, and ControlArena-style
referee protocols tailored for ``criticaldata/judgemaxxing`` and DOJO.
"""

from __future__ import annotations

from mcharness.config import (
    DatasetTier,
    IsolationProfile,
    MountSpec,
    NetworkPolicy,
    SandboxBackend,
    settings_fingerprint,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DatasetTier",
    "IsolationProfile",
    "MountSpec",
    "NetworkPolicy",
    "SandboxBackend",
    "settings_fingerprint",
]
