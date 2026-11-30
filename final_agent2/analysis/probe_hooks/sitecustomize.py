"""Loaded only when a probe puts this directory on PYTHONPATH.

The shipped agent has no hook for a worker that sleeps or raises on purpose.
Spawned experiment processes re-import site startup, so a wrapper installed
here runs inside the worker without editing the agent.
"""
import os
import sys
import time
from pathlib import Path

_SPEC = os.environ.get("PROBE_ADAPTER_BEHAVIOR", "").strip()
if _SPEC:
    _PROJECT = Path(__file__).resolve().parents[2]
    if str(_PROJECT) not in sys.path:
        sys.path.insert(0, str(_PROJECT))

    _kind, _rest = _SPEC.split(":", 1)
    _seconds = None
    if _kind == "slow":
        _adapter_name, _seconds_text = _rest.rsplit(":", 1)
        _seconds = float(_seconds_text)
    else:
        _adapter_name = _rest

    _MODULES = {
        "tabular_one_hot_logistic": "adapters.tabular_baseline",
        "tabular_extra_trees": "adapters.tabular_extra_trees",
        "tabular_random_forest": "adapters.tabular_random_forest",
        "tabular_hist_gradient_boosting": "adapters.tabular_hgb",
    }
    _module = __import__(_MODULES[_adapter_name], fromlist=["_probe"])
    for _cls in vars(_module).values():
        if getattr(_cls, "adapter_name", None) != _adapter_name:
            continue
        if getattr(_cls, "_probe_wrapped", False):
            break
        _original = _cls.run

        def _wrapped(
            self,
            *args,
            __original=_original,
            __kind=_kind,
            __seconds=_seconds,
            **kwargs,
        ):
            if __kind == "hang":
                time.sleep(3600)
            elif __kind == "slow":
                time.sleep(__seconds)
            elif __kind == "fail":
                raise RuntimeError("probe injected training failure")
            return __original(self, *args, **kwargs)

        _cls.run = _wrapped
        _cls._probe_wrapped = True
        break
