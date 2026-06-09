#!/usr/bin/env python3
"""
Wrapper that monkey-patches a SMAC 2.4.0 / mlos-core 0.6.2 state-tracking
bug before launching mlos_bench.

Bug: RunHistory._running counter goes out of sync with _running_trials list
after tell(), causing an AssertionError in save().  Patching save() to
reconcile the two before writing fixes it without side effects.
"""
import sys

from smac.runhistory.runhistory import RunHistory

_orig_save = RunHistory.save


def _patched_save(self, filename):
    self._running = len(self._running_trials)
    return _orig_save(self, filename)


RunHistory.save = _patched_save

from mlos_bench.run import _shell_main  # noqa: E402 (import after patch)

sys.exit(_shell_main())
