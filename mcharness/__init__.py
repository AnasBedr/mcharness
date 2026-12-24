"""MIT Critical Data Harness (mcharness).

Deep benchmark isolation, fail-closed DUA egress enforcement, host-side
interception, token-level prompt-injection separation, verified lab hardware
routing, and ControlArena-style referee protocols tailored for
``criticaldata/judgemaxxing`` and DOJO.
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
from mcharness.hardware import (
    HARDWARE_FLEET,
    HardwareProfile,
    get_hardware_profile,
    select_hardware_for_arm,
    validate_hardware_for_run,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DatasetTier",
    "HARDWARE_FLEET",
    "HardwareProfile",
    "IsolationProfile",
    "MountSpec",
    "NetworkPolicy",
    "SandboxBackend",
    "get_hardware_profile",
    "select_hardware_for_arm",
    "settings_fingerprint",
    "validate_hardware_for_run",
]
