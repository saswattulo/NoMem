"""Shared pytest setup: Hypothesis profiles and the ``stress`` marker.

Hypothesis runs a small, fixed-seed profile by default so the normal suite
stays fast and repeatable. ``HYPOTHESIS_PROFILE=stress`` (the nightly stress
job) runs many more random examples.
"""

import os

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # property tests skip themselves without hypothesis
    settings = None

if settings is not None:
    _slow_ok = [HealthCheck.too_slow, HealthCheck.data_too_large]
    settings.register_profile("default", max_examples=40, deadline=None,
                              derandomize=True, suppress_health_check=_slow_ok)
    settings.register_profile("stress", max_examples=600, deadline=None,
                              suppress_health_check=_slow_ok)
    settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))
